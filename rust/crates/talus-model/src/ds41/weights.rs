//! DeepSeek V4.1 Flash weights map: every tensor of the 6-part a4096 layout located (shard, absolute file offset,
//! bytes, ggml type, dims) and checked against the shapes the hyper-parameters imply, from the GGUF headers alone.
//!
//! Layout: shards 1-4 = the published quant re-emitted at
//! `general.alignment` 4096 and stamped `split.count` 6; shard 1 metadata only; shard 5 header-only (no tensors)
//! for UD-IQ1_M (its backbone fits shards 2-4), a 4th backbone shard for IQ2_XS; shard 6 = the shared Engram (`per_layer_token_embd.weight`, IQ4_NL, 256 x 768,022,850, alignment 32).
//!
//! Type-agnostic: the map takes any ggml type the shape allows (UD-IQ1_M: IQ1_S/IQ2_XXS/IQ2_S/IQ2_XS experts, Q6_K
//! attention, Q8_0/Q5_K shared, F32 router; IQ2_XS: + IQ3_XXS, Q5_K/Q8_0 attention, BF16 router). Allowed types per
//! role are listed in [`Role::allowed`] so an unexpected type fails at open, not in a kernel dispatch.
//! The device loader (pread -> pinned stage -> device; Mode 0 CPU offload of the top expert layers) is M2/M3 work on
//! top of this map; it reuses `glm::weights::Uploader`'s scheme.

use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use talus_core_api::{CoreError, QuantType, Result};
use talus_gguf::{gguf_split_paths, GgufFile, GgufValue, TensorEntry};

use super::hparams::{AttnKind, Ds41Hparams, ARCH_NAME};

/// Tensor count of the phase-1/phase-2 sets: 1,042 backbone tensors + the Engram table.
pub const DS41_TENSOR_COUNT: usize = 1043;
pub const DS41_SHARDS: usize = 6;
/// `general.alignment` of the realigned backbone shards (O_DIRECT expert reads need it).
pub const DS41_ALIGN: u64 = 4096;
pub const ENGRAM_TENSOR: &str = "per_layer_token_embd.weight";

/// What a tensor is, which fixes its expected shape and allowed types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Role {
    TokEmbd,
    Output,
    OutputNorm,
    Engram,
    // per layer
    AttnNorm,
    FfnNorm,
    HcFn,
    HcBase,
    HcScale,
    QA,
    QANorm,
    QB,
    Kv,
    KvNorm,
    OutA,
    OutB,
    Sinks,
    CompKv,
    CompGate,
    CompNorm,
    IdxK,
    IdxKNorm,
    IdxQB,
    IdxProj,
    EngramKv,
    EngramGate,
    Router,
    RouterBias,
    RouterBiasVl,
    ExpGate,
    ExpUp,
    ExpDown,
    ShGate,
    ShUp,
    ShDown,
}

impl Role {
    /// ggml types this role may have in a supported set. Weight matrices of the dense path take any GEMV type
    /// Talus has (Q8_0/Q5_K/Q6_K/BF16/F32 + Q4_K for headroom); experts any i-quant/k-quant Talus has an ids
    /// kernel for or is adding (IQ1_S, M3a).
    pub fn allowed(self) -> &'static [QuantType] {
        use QuantType::*;
        const F32_ONLY: &[QuantType] = &[F32];
        const DENSE: &[QuantType] = &[Q8_0, Q4_K, Q5_K, Q6_K, BF16, F16, F32];
        const SMALL: &[QuantType] = &[BF16, F16, F32, Q8_0];
        const EXPERT: &[QuantType] = &[
            IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL, Q2_K, Q3_K, Q4_K,
            Q5_K, Q6_K, Q8_0, MXFP4,
        ];
        match self {
            Role::AttnNorm
            | Role::FfnNorm
            | Role::OutputNorm
            | Role::QANorm
            | Role::KvNorm
            | Role::CompNorm
            | Role::IdxKNorm
            | Role::Sinks
            | Role::HcFn
            | Role::HcBase
            | Role::HcScale
            | Role::RouterBias
            | Role::RouterBiasVl
            | Role::EngramGate => F32_ONLY,
            Role::Router => &[F32, BF16, F16],
            Role::CompKv | Role::CompGate | Role::IdxK | Role::IdxQB | Role::IdxProj => SMALL,
            Role::Engram => &[IQ4_NL, Q4_0, Q8_0, BF16, F16, F32],
            Role::ExpGate | Role::ExpUp | Role::ExpDown => EXPERT,
            Role::TokEmbd
            | Role::Output
            | Role::QA
            | Role::QB
            | Role::Kv
            | Role::OutA
            | Role::OutB
            | Role::EngramKv
            | Role::ShGate
            | Role::ShUp
            | Role::ShDown => DENSE,
        }
    }

    pub fn is_expert(self) -> bool {
        matches!(self, Role::ExpGate | Role::ExpUp | Role::ExpDown)
    }
}

/// One tensor of the set, located in its shard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorLoc {
    pub name: String,
    pub role: Role,
    /// Layer index for per-layer tensors.
    pub layer: Option<usize>,
    /// Zero-based shard index (0 = file `-00001-of-00006`).
    pub shard: usize,
    /// Absolute byte offset of the payload in the shard file (data_start + tensor offset).
    pub file_off: u64,
    pub bytes: u64,
    pub ty: QuantType,
    /// GGUF dims, ne[0] first (the row length), padded with 1.
    pub ne: [u64; 4],
}

impl TensorLoc {
    pub fn ggml_type(&self) -> u32 {
        self.ty.ggml_type_id()
    }
    /// Bytes of one expert's slice (dim 2), for `*_exps`.
    pub fn expert_bytes(&self) -> u64 {
        if self.ne[2] > 1 {
            self.bytes / self.ne[2]
        } else {
            self.bytes
        }
    }
    /// Bytes of one row (dim 0 elements).
    pub fn row_bytes(&self) -> u64 {
        let (be, bb) = self.ty.block_geometry();
        self.ne[0] / be as u64 * bb as u64
    }
}

/// Per-layer tensors. Optional members exist on some layers only (compressor/indexer on source layers, Engram on
/// layers 1 and 14).
#[derive(Debug, Clone, Default)]
pub struct LayerMap {
    pub attn_norm: Option<TensorLoc>,
    pub ffn_norm: Option<TensorLoc>,
    pub hc_attn: [Option<TensorLoc>; 3],
    pub hc_ffn: [Option<TensorLoc>; 3],
    pub q_a: Option<TensorLoc>,
    pub q_a_norm: Option<TensorLoc>,
    pub q_b: Option<TensorLoc>,
    pub kv: Option<TensorLoc>,
    pub kv_norm: Option<TensorLoc>,
    pub out_a: Option<TensorLoc>,
    pub out_b: Option<TensorLoc>,
    pub sinks: Option<TensorLoc>,
    pub comp_kv: Option<TensorLoc>,
    pub comp_gate: Option<TensorLoc>,
    pub comp_norm: Option<TensorLoc>,
    pub idx_k: Option<TensorLoc>,
    pub idx_k_norm: Option<TensorLoc>,
    pub idx_q_b: Option<TensorLoc>,
    pub idx_proj: Option<TensorLoc>,
    pub engram_kv: Option<TensorLoc>,
    pub engram_gate: Option<TensorLoc>,
    pub router: Option<TensorLoc>,
    pub router_bias: Option<TensorLoc>,
    pub router_bias_vl: Option<TensorLoc>,
    pub exp_gate: Option<TensorLoc>,
    pub exp_up: Option<TensorLoc>,
    pub exp_down: Option<TensorLoc>,
    pub sh_gate: Option<TensorLoc>,
    pub sh_up: Option<TensorLoc>,
    pub sh_down: Option<TensorLoc>,
}

impl LayerMap {
    fn slot(&mut self, role: Role) -> &mut Option<TensorLoc> {
        match role {
            Role::AttnNorm => &mut self.attn_norm,
            Role::FfnNorm => &mut self.ffn_norm,
            Role::QA => &mut self.q_a,
            Role::QANorm => &mut self.q_a_norm,
            Role::QB => &mut self.q_b,
            Role::Kv => &mut self.kv,
            Role::KvNorm => &mut self.kv_norm,
            Role::OutA => &mut self.out_a,
            Role::OutB => &mut self.out_b,
            Role::Sinks => &mut self.sinks,
            Role::CompKv => &mut self.comp_kv,
            Role::CompGate => &mut self.comp_gate,
            Role::CompNorm => &mut self.comp_norm,
            Role::IdxK => &mut self.idx_k,
            Role::IdxKNorm => &mut self.idx_k_norm,
            Role::IdxQB => &mut self.idx_q_b,
            Role::IdxProj => &mut self.idx_proj,
            Role::EngramKv => &mut self.engram_kv,
            Role::EngramGate => &mut self.engram_gate,
            Role::Router => &mut self.router,
            Role::RouterBias => &mut self.router_bias,
            Role::RouterBiasVl => &mut self.router_bias_vl,
            Role::ExpGate => &mut self.exp_gate,
            Role::ExpUp => &mut self.exp_up,
            Role::ExpDown => &mut self.exp_down,
            Role::ShGate => &mut self.sh_gate,
            Role::ShUp => &mut self.sh_up,
            Role::ShDown => &mut self.sh_down,
            Role::HcFn | Role::HcBase | Role::HcScale => unreachable!("hc tensors use hc_slot"),
            Role::TokEmbd | Role::Output | Role::OutputNorm | Role::Engram => {
                unreachable!("global tensor")
            }
        }
    }

    /// The routed expert tensors (gate, up, down).
    pub fn experts(&self) -> [Option<&TensorLoc>; 3] {
        [
            self.exp_gate.as_ref(),
            self.exp_up.as_ref(),
            self.exp_down.as_ref(),
        ]
    }

    /// Bytes of one routed expert (gate + up + down slices).
    pub fn expert_slot_bytes(&self) -> u64 {
        self.experts()
            .iter()
            .flatten()
            .map(|t| t.expert_bytes())
            .sum()
    }
}

/// Map a GGUF tensor name to (layer, role, hc index for hc_* tensors).
pub fn classify(name: &str) -> Option<(Option<usize>, Role, Option<(bool, usize)>)> {
    match name {
        "token_embd.weight" => return Some((None, Role::TokEmbd, None)),
        "output.weight" => return Some((None, Role::Output, None)),
        "output_norm.weight" => return Some((None, Role::OutputNorm, None)),
        ENGRAM_TENSOR => return Some((None, Role::Engram, None)),
        _ => {}
    }
    let rest = name.strip_prefix("blk.")?;
    let (l, t) = rest.split_once('.')?;
    let il: usize = l.parse().ok()?;
    let hc = |ffn: bool, k: usize, r: Role| Some((Some(il), r, Some((ffn, k))));
    let r = match t {
        "attn_norm.weight" => Role::AttnNorm,
        "ffn_norm.weight" => Role::FfnNorm,
        "hc_attn_fn.weight" => return hc(false, 0, Role::HcFn),
        "hc_attn_base.weight" => return hc(false, 1, Role::HcBase),
        "hc_attn_scale.weight" => return hc(false, 2, Role::HcScale),
        "hc_ffn_fn.weight" => return hc(true, 0, Role::HcFn),
        "hc_ffn_base.weight" => return hc(true, 1, Role::HcBase),
        "hc_ffn_scale.weight" => return hc(true, 2, Role::HcScale),
        "attn_q_a.weight" => Role::QA,
        "attn_q_a_norm.weight" => Role::QANorm,
        "attn_q_b.weight" => Role::QB,
        "attn_kv.weight" => Role::Kv,
        "attn_kv_a_norm.weight" => Role::KvNorm,
        "attn_output_a.weight" => Role::OutA,
        "attn_output_b.weight" => Role::OutB,
        "attn_sinks.weight" => Role::Sinks,
        "attn_compressor_kv.weight" => Role::CompKv,
        "attn_compressor_gate.weight" => Role::CompGate,
        "attn_compressor_norm.weight" => Role::CompNorm,
        "indexer.attn_k.weight" => Role::IdxK,
        "indexer.k_norm.weight" => Role::IdxKNorm,
        "indexer.attn_q_b.weight" => Role::IdxQB,
        "indexer.proj.weight" => Role::IdxProj,
        "engram_kv.weight" => Role::EngramKv,
        "engram_gate.weight" => Role::EngramGate,
        "ffn_gate_inp.weight" => Role::Router,
        "exp_probs_b.bias" => Role::RouterBias,
        "exp_probs_b_vl.bias" => Role::RouterBiasVl,
        "ffn_gate_exps.weight" => Role::ExpGate,
        "ffn_up_exps.weight" => Role::ExpUp,
        "ffn_down_exps.weight" => Role::ExpDown,
        "ffn_gate_shexp.weight" => Role::ShGate,
        "ffn_up_shexp.weight" => Role::ShUp,
        "ffn_down_shexp.weight" => Role::ShDown,
        _ => return None,
    };
    Some((Some(il), r, None))
}

/// Expected dims (ne[0] first) of a tensor of `role` on layer `il`.
pub fn expected_dims(hp: &Ds41Hparams, role: Role) -> Vec<u64> {
    let d = hp.n_embd as u64;
    let hc = hp.hc_mult as u64;
    let lat = hp.head_dim as u64;
    let nh = hp.n_head as u64;
    let ff = hp.n_ff_exp as u64;
    let ne = hp.n_expert as u64;
    let ql = hp.q_lora as u64;
    let id = hp.idx_dim as u64;
    let ih = hp.idx_heads as u64;
    let g = hp.o_groups as u64;
    let ol = hp.o_lora as u64;
    let mix = hp.hc_mix() as u64;
    let rows = hp.engram.rows_per_token() as u64 * hp.engram.head_dim as u64;
    let v = hp.n_vocab as u64;
    match role {
        Role::TokEmbd | Role::Output => vec![d, v],
        Role::OutputNorm | Role::AttnNorm | Role::FfnNorm => vec![d],
        Role::Engram => vec![hp.engram.head_dim as u64, hp.engram_rows()],
        Role::HcFn => vec![hc * d, mix],
        Role::HcBase => vec![mix],
        Role::HcScale => vec![3],
        Role::QA => vec![d, ql],
        Role::QANorm => vec![ql],
        Role::QB => vec![ql, nh * lat],
        Role::Kv => vec![d, lat],
        Role::KvNorm | Role::CompNorm => vec![lat],
        // grouped output LoRA: each of the g groups maps nh*lat/g inputs to ol
        Role::OutA => vec![nh * lat / g, g * ol],
        Role::OutB => vec![g * ol, d],
        Role::Sinks => vec![nh],
        Role::CompKv | Role::CompGate => vec![d, lat],
        Role::IdxK => vec![lat, id],
        Role::IdxKNorm => vec![id],
        Role::IdxQB => vec![ql, ih * id],
        Role::IdxProj => vec![d, ih],
        // Engram: rows_per_token heads x head_dim -> (hc + 1) * d (one key per hc copy + one shared value)
        Role::EngramKv => vec![rows, (hc + 1) * d],
        Role::EngramGate => vec![d, hc],
        Role::Router => vec![d, ne],
        Role::RouterBias | Role::RouterBiasVl => vec![ne],
        Role::ExpGate | Role::ExpUp => vec![d, ff, ne],
        Role::ExpDown => vec![ff, d, ne],
        Role::ShGate | Role::ShUp => vec![d, ff * hp.n_expert_shared as u64],
        Role::ShDown => vec![ff * hp.n_expert_shared as u64, d],
    }
}

/// Which optional per-layer roles layer `il` must have (and must not have).
pub fn layer_roles(hp: &Ds41Hparams, il: usize) -> Vec<Role> {
    let mut r = vec![
        Role::AttnNorm,
        Role::FfnNorm,
        Role::QA,
        Role::QANorm,
        Role::QB,
        Role::Kv,
        Role::KvNorm,
        Role::OutA,
        Role::OutB,
        Role::Sinks,
        Role::Router,
        Role::RouterBias,
        Role::RouterBiasVl,
        Role::ExpGate,
        Role::ExpUp,
        Role::ExpDown,
        Role::ShGate,
        Role::ShUp,
        Role::ShDown,
    ];
    let kv_src = hp.kv_source_layers.contains(&il);
    if kv_src {
        r.extend([Role::CompKv, Role::CompNorm, Role::IdxK, Role::IdxKNorm]);
        // ratio-2 pooling is softmax-gated; ratio 1 is a plain RMSNorm(wkv) row per token (no gate)
        if hp.attn_kind(il) != (AttnKind::Compressed { ratio: 1 }) {
            r.push(Role::CompGate);
        }
    }
    if hp.idx_source_layers.contains(&il) {
        r.extend([Role::IdxQB, Role::IdxProj]);
    }
    if hp.is_engram_layer(il) {
        r.extend([Role::EngramKv, Role::EngramGate]);
    }
    r
}

/// The located, validated weights map of one DS41 GGUF set.
#[derive(Debug, Clone)]
pub struct Ds41Catalog {
    pub hp: Ds41Hparams,
    pub paths: Vec<PathBuf>,
    pub alignment: Vec<u64>,
    pub tok_embd: TensorLoc,
    pub output: TensorLoc,
    pub output_norm: TensorLoc,
    /// The Engram table (always present in the 6-part set; absent in a single-file mini model).
    pub engram: Option<TensorLoc>,
    pub layers: Vec<LayerMap>,
    /// Every tensor by name.
    pub all: BTreeMap<String, TensorLoc>,
}

fn invalid(reason: String) -> CoreError {
    CoreError::InvalidModelDesc {
        field: "deepseek41 GGUF set",
        reason,
    }
}

fn locate(name: &str, shard: usize, f: &GgufFile, e: &TensorEntry) -> Option<TensorLoc> {
    let (layer, role, _) = classify(name)?;
    let mut ne = [1u64; 4];
    ne[..e.n_dims as usize].copy_from_slice(e.shape());
    Some(TensorLoc {
        name: name.to_string(),
        role,
        layer,
        shard,
        file_off: f.data_start() + e.offset,
        bytes: e.byte_size,
        ty: e.qtype,
        ne,
    })
}

struct L38Overlay {
    tensor: String,
    file: PathBuf,
    file_offset: u64,
    ggml_type: u64,
    sha256: String,
    base_sha256: String,
}

impl L38Overlay {
    fn read(path: &Path) -> Result<Self> {
        let file = File::open(path)
            .map_err(|e| invalid(format!("cannot open L38 overlay manifest: {e}")))?;
        let mut data = Vec::new();
        file.take(16385)
            .read_to_end(&mut data)
            .map_err(|e| invalid(format!("cannot read L38 overlay manifest: {e}")))?;
        if data.len() > 16384 {
            return Err(invalid("L38 overlay manifest exceeds 16 KiB".into()));
        }
        let record: serde_json::Value = serde_json::from_slice(&data)
            .map_err(|e| invalid(format!("invalid L38 overlay manifest: {e}")))?;
        let required_text = |key: &str| {
            record[key]
                .as_str()
                .filter(|v| !v.is_empty())
                .map(str::to_owned)
                .ok_or_else(|| invalid(format!("L38 overlay manifest needs {key}")))
        };
        let required_u64 = |key: &str| {
            record[key]
                .as_u64()
                .ok_or_else(|| invalid(format!("L38 overlay manifest needs {key}")))
        };
        Ok(Self {
            tensor: required_text("tensor")?,
            file: path
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .join(required_text("file")?),
            file_offset: required_u64("file_offset")?,
            ggml_type: required_u64("ggml_type")?,
            sha256: required_text("sha256")?,
            base_sha256: required_text("base_sha256")?,
        })
    }
}

fn check_overlay_extent(file: &File, offset: u64, bytes: u64, expected: &str) -> Result<()> {
    let metadata = file
        .metadata()
        .map_err(|e| invalid(format!("cannot stat overlay extent: {e}")))?;
    if !metadata.is_file()
        || offset
            .checked_add(bytes)
            .is_none_or(|end| end > metadata.len())
    {
        return Err(invalid("L38 overlay has an invalid extent".into()));
    }
    if expected.len() != 64 || !expected.bytes().all(|c| c.is_ascii_hexdigit()) {
        return Err(invalid("L38 overlay SHA-256 has invalid syntax".into()));
    }
    let mut digest = Sha256::new();
    let mut buffer = vec![0u8; 1 << 20];
    let mut found = 0;
    while found < bytes {
        let count = (bytes - found).min(buffer.len() as u64) as usize;
        file.read_exact_at(&mut buffer[..count], offset + found)
            .map_err(|e| invalid(format!("cannot read overlay extent: {e}")))?;
        digest.update(&buffer[..count]);
        found += count as u64;
    }
    if format!("{:x}", digest.finalize()) != expected.to_ascii_lowercase() {
        return Err(invalid("L38 overlay extent SHA-256 mismatch".into()));
    }
    Ok(())
}

impl Ds41Catalog {
    /// Route one sealed L38 projection directly from a regular file without a synthetic GGUF shard.
    pub(super) fn attach_l38_overlay(&mut self, manifest: &Path) -> Result<File> {
        let overlay = L38Overlay::read(manifest)?;
        if !matches!(
            overlay.tensor.as_str(),
            "blk.38.ffn_gate_exps.weight" | "blk.38.ffn_up_exps.weight"
        ) {
            return Err(invalid(
                "L38 overlay targets only the gate or up projection".into(),
            ));
        }
        let original = self
            .tensor(&overlay.tensor)
            .cloned()
            .ok_or_else(|| invalid(format!("missing overlay tensor {}", overlay.tensor)))?;
        if original.ne != [5120, 2304, 384, 1]
            || original.ty != QuantType::IQ2_XS
            || overlay.file_offset % DS41_ALIGN != 0
        {
            return Err(invalid(
                "L38 overlay needs the original aligned IQ2_XS projection".into(),
            ));
        }
        let quant = match overlay.ggml_type {
            16 => QuantType::IQ2_XXS,
            17 => QuantType::IQ2_XS,
            _ => return Err(invalid("L38 overlay needs IQ2_XXS or IQ2_XS".into())),
        };
        let original_file = File::open(self.shard_path(&original))
            .map_err(|e| invalid(format!("cannot open L38 base tensor: {e}")))?;
        check_overlay_extent(
            &original_file,
            original.file_off,
            original.bytes,
            &overlay.base_sha256,
        )?;
        let donor = File::open(&overlay.file)
            .map_err(|e| invalid(format!("cannot open L38 overlay payload: {e}")))?;
        let (elements, block_bytes) = quant.block_geometry();
        let bytes = original.ne.iter().product::<u64>() / elements as u64 * block_bytes as u64;
        check_overlay_extent(&donor, overlay.file_offset, bytes, &overlay.sha256)?;
        let replacement = TensorLoc {
            shard: self.paths.len(),
            file_off: overlay.file_offset,
            bytes,
            ty: quant,
            ..original
        };
        // The engine retains donor, so its regular-file descriptor also pins any XStore reopen.
        self.paths.push(PathBuf::from(format!(
            "/proc/self/fd/{}",
            donor.as_raw_fd()
        )));
        self.alignment.push(DS41_ALIGN);
        *self.layers[38].slot(replacement.role) = Some(replacement.clone());
        self.all.insert(overlay.tensor.clone(), replacement);
        eprintln!(
            "ds41: sealed direct L38 overlay {} GGML type {} ({bytes} bytes)",
            overlay.tensor, overlay.ggml_type
        );
        Ok(donor)
    }

    /// Open the set from any one shard path (`*-0000N-of-00006.gguf`, or the `.gguf.hdr` + `.size` header dumps the
    /// tests use). Reads headers only (mmap of the first pages); no tensor data is touched.
    pub fn open(any_shard: impl AsRef<Path>) -> Result<Self> {
        let paths = gguf_split_paths(any_shard.as_ref()).map_err(|e| CoreError::IoError {
            message: format!("{}: {e}", any_shard.as_ref().display()),
        })?;
        let mut files = Vec::with_capacity(paths.len());
        for p in &paths {
            let f = if p.to_string_lossy().ends_with(".hdr") {
                GgufFile::open_header(p, None)
            } else {
                GgufFile::open(p)
            };
            files.push(f.map_err(|e| CoreError::IoError {
                message: format!("{}: {e}", p.display()),
            })?);
        }
        Self::from_files(paths, files)
    }

    /// Build from parsed shard headers (in file order).
    pub fn from_files(paths: Vec<PathBuf>, files: Vec<GgufFile>) -> Result<Self> {
        // one unsplit file (the M2/M3 mini test models): no shard layout, no Engram required, any alignment
        let single = files.len() == 1 && files[0].get_u64("split.count").is_none();
        if !single && files.len() != DS41_SHARDS {
            return Err(invalid(format!(
                "{} shard(s); the deepseek41 layout has {DS41_SHARDS} (metadata 1, backbone 2-5, Engram 6)",
                files.len()
            )));
        }
        // Split checks as llama.cpp does them: every shard declares split.no = its index, split.count = 6 and the
        // same split.tensors.count; names are unique; the total matches. Metadata comes from shard 1 only (the
        // shared Engram shard carries its own general.name / description, which llama.cpp ignores too).
        let declared = files[0].get_u64("split.tensors.count");
        let mut total = 0u64;
        let mut seen = std::collections::BTreeSet::new();
        for (i, f) in files.iter().enumerate().filter(|_| !single) {
            let (no, cnt, tc) = (
                f.get_u64("split.no"),
                f.get_u64("split.count"),
                f.get_u64("split.tensors.count"),
            );
            if no != Some(i as u64) || cnt != Some(DS41_SHARDS as u64) || tc != declared {
                return Err(invalid(format!(
                    "{} does not declare itself shard {} of {DS41_SHARDS} (split.no {no:?}, split.count {cnt:?}, split.tensors.count {tc:?} vs {declared:?})",
                    paths[i].display(),
                    i + 1
                )));
            }
            for t in f.tensors() {
                if !seen.insert(t.name.clone()) {
                    return Err(invalid(format!("tensor {} appears twice", t.name)));
                }
            }
            total += f.tensors().len() as u64;
        }
        if !single && (declared != Some(total) || total != DS41_TENSOR_COUNT as u64) {
            return Err(invalid(format!(
                "the {DS41_SHARDS} shards hold {total} tensors; split.tensors.count {declared:?}, expected {DS41_TENSOR_COUNT}"
            )));
        }
        let mut hp = Ds41Hparams::from_meta(&files[0])?;
        let names6: Vec<&str> = match single {
            true => vec![ENGRAM_TENSOR],
            false => files[5].tensors().iter().map(|t| t.name.as_str()).collect(),
        };
        if names6 != [ENGRAM_TENSOR] {
            return Err(invalid(format!(
                "shard 6 must hold only {ENGRAM_TENSOR}, has {names6:?}"
            )));
        }
        if !single && !files[0].tensors().is_empty() {
            return Err(invalid("shard 1 must be metadata-only".into()));
        }
        let alignment: Vec<u64> = files.iter().map(|f| f.alignment()).collect();
        // backbone shards 2-5 (UD-IQ1_M: 2-4 + header-only 5; IQ2_XS: 2-5)
        for (i, f) in files.iter().enumerate().take(5).skip(1).filter(|_| !single) {
            if !f.tensors().is_empty() && f.alignment() != DS41_ALIGN {
                return Err(invalid(format!(
                    "shard {} has general.alignment {}; the Talus layout needs {DS41_ALIGN} (realign with gguf_realign.py)",
                    i + 1,
                    f.alignment()
                )));
            }
        }
        let mut all = BTreeMap::new();
        let mut layers = vec![LayerMap::default(); hp.n_layer];
        let mut globals: BTreeMap<Role, TensorLoc> = BTreeMap::new();
        for (si, f) in files.iter().enumerate() {
            for e in f.tensors() {
                let t = locate(&e.name, si, f, e)
                    .ok_or_else(|| invalid(format!("unknown tensor {}", e.name)))?;
                if single {
                    // no shard placement / alignment rules
                } else if si == 5 || t.role == Role::Engram {
                    if !(si == 5 && t.role == Role::Engram) {
                        return Err(invalid(format!("{} in shard {}", e.name, si + 1)));
                    }
                } else if t.role.is_expert() && t.file_off % DS41_ALIGN != 0 {
                    return Err(invalid(format!(
                        "{} at file offset {} is not {DS41_ALIGN}-aligned",
                        e.name, t.file_off
                    )));
                }
                if !t.role.allowed().contains(&t.ty) {
                    return Err(invalid(format!(
                        "{} has type {}, not one of {:?}",
                        e.name,
                        t.ty.name(),
                        t.role
                            .allowed()
                            .iter()
                            .map(|q| q.name())
                            .collect::<Vec<_>>()
                    )));
                }
                match (t.layer, classify(&e.name).and_then(|c| c.2)) {
                    (None, _) => {
                        globals.insert(t.role, t.clone());
                    }
                    (Some(il), _) if il >= hp.n_layer => {
                        return Err(invalid(format!(
                            "{} beyond block_count {}",
                            e.name, hp.n_layer
                        )));
                    }
                    (Some(il), Some((ffn, k))) => {
                        let s = if ffn {
                            &mut layers[il].hc_ffn[k]
                        } else {
                            &mut layers[il].hc_attn[k]
                        };
                        *s = Some(t.clone());
                    }
                    (Some(il), None) => {
                        *layers[il].slot(t.role) = Some(t.clone());
                    }
                }
                all.insert(e.name.clone(), t);
            }
        }
        let take = |g: &mut BTreeMap<Role, TensorLoc>, r: Role, n: &str| {
            g.remove(&r)
                .ok_or_else(|| CoreError::MissingTensor { name: n.into() })
        };
        let tok_embd = take(&mut globals, Role::TokEmbd, "token_embd.weight")?;
        let output = take(&mut globals, Role::Output, "output.weight")?;
        let output_norm = take(&mut globals, Role::OutputNorm, "output_norm.weight")?;
        let engram = match single {
            true => globals.remove(&Role::Engram),
            false => Some(take(&mut globals, Role::Engram, ENGRAM_TENSOR)?),
        };
        if hp.n_vocab == 0 {
            hp.n_vocab = tok_embd.ne[1] as usize;
        }
        let cat = Self {
            hp,
            paths,
            alignment,
            tok_embd,
            output,
            output_norm,
            engram,
            layers,
            all,
        };
        cat.validate()?;
        Ok(cat)
    }

    /// Every tensor present where the hyper-parameters say, with the expected dims; nothing extra.
    fn validate(&self) -> Result<()> {
        let hp = &self.hp;
        let check = |t: &TensorLoc| -> Result<()> {
            let want = expected_dims(hp, t.role);
            let have = &t.ne[..want.len()];
            if have != want.as_slice() || t.ne[want.len()..].iter().any(|&x| x != 1) {
                return Err(CoreError::ShapeMismatch {
                    tensor: t.name.clone(),
                    expected: want,
                    actual: t.ne.to_vec(),
                });
            }
            Ok(())
        };
        for t in [&self.tok_embd, &self.output, &self.output_norm]
            .into_iter()
            .chain(self.engram.as_ref())
        {
            check(t)?;
        }
        if !hp.engram.token_map.is_empty() && hp.engram.token_map.len() != hp.n_vocab {
            return Err(invalid(format!(
                "engram.token_map {} entries vs vocabulary {}",
                hp.engram.token_map.len(),
                hp.n_vocab
            )));
        }
        let mut expected_total = 3 + self.engram.is_some() as usize;
        for il in 0..hp.n_layer {
            let roles = layer_roles(hp, il);
            let mut lm = self.layers[il].clone();
            for &r in &roles {
                let t = lm.slot(r).take().ok_or_else(|| CoreError::MissingTensor {
                    name: format!("blk.{il}.{r:?}"),
                })?;
                check(&t)?;
            }
            for (k, t) in lm.hc_attn.iter().chain(lm.hc_ffn.iter()).enumerate() {
                let t = t.as_ref().ok_or_else(|| CoreError::MissingTensor {
                    name: format!(
                        "blk.{il}.hc_{}[{}]",
                        if k < 3 { "attn" } else { "ffn" },
                        k % 3
                    ),
                })?;
                check(t)?;
            }
            expected_total += roles.len() + 6;
        }
        if self.all.len() != expected_total {
            // a tensor present on a layer that should not have it (e.g. a compressor on a non-source layer)
            let extra: Vec<&String> = self
                .all
                .values()
                .filter(|t| match t.layer {
                    Some(il) => {
                        !matches!(t.role, Role::HcFn | Role::HcBase | Role::HcScale)
                            && !layer_roles(hp, il).contains(&t.role)
                    }
                    None => false,
                })
                .map(|t| &t.name)
                .collect();
            return Err(invalid(format!(
                "{} tensors, expected {expected_total}; unexpected: {extra:?}",
                self.all.len()
            )));
        }
        Ok(())
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorLoc> {
        self.all.get(name)
    }

    /// Bytes of all tensors except the Engram table.
    pub fn backbone_bytes(&self) -> u64 {
        self.all
            .values()
            .filter(|t| t.role != Role::Engram)
            .map(|t| t.bytes)
            .sum()
    }

    /// Bytes of the routed experts (all layers).
    pub fn routed_bytes(&self) -> u64 {
        self.all
            .values()
            .filter(|t| t.role.is_expert())
            .map(|t| t.bytes)
            .sum()
    }

    /// Count of tensors per ggml type name (for logs and tests).
    pub fn type_counts(&self) -> BTreeMap<&'static str, usize> {
        let mut m = BTreeMap::new();
        for t in self.all.values() {
            *m.entry(t.ty.name()).or_default() += 1;
        }
        m
    }

    /// The shard path (the real `.gguf`, with a `.hdr` suffix stripped) holding tensor `t`.
    pub fn shard_path(&self, t: &TensorLoc) -> PathBuf {
        self.file_path(t.shard)
    }

    /// The data file of shard `i` (a `.hdr` header path maps to its full file).
    pub fn file_path(&self, i: usize) -> PathBuf {
        let p = &self.paths[i];
        match p.to_str().and_then(|s| s.strip_suffix(".hdr")) {
            Some(s) => PathBuf::from(s),
            None => p.clone(),
        }
    }
}

/// `general.architecture == "deepseek41"` (shard 1 of a split set, header only).
pub fn is_ds41_gguf(path: &Path) -> bool {
    talus_gguf::GgufFile::open_header(path, None)
        .ok()
        .and_then(|f| {
            f.get_metadata("general.architecture")
                .and_then(GgufValue::as_str)
                .map(|a| a == ARCH_NAME)
        })
        .unwrap_or(false)
}
