//! DSpark drafter (P1, opt-in `TALUS_DS_DSPARK`; DESIGN-dspark-p1.md). Step 1: the catalog.
//!
//! The released JigSawPT sidecar GGUF (arch `dflash`, 3 V4.1 blocks of block size 5 on target layers 37..39) is read
//! as is. Its MXFP4 routed experts have no shipped `ds_mmvq_ids` kernel, so they come from a requantized side file
//! (`experts.<Q>.bin` + `.json` offset map from dspark_requant.py) in a type the shipped kernel runs (IQ1_S / IQ2_XXS /
//! IQ2_XS / IQ2_S / IQ3_XXS). Every other drafter tensor is checked against the type / shape the shipped kernels take:
//! Q8_0 dense (talus_ds_dense_mmvq), F32 norms / hc / sinks, BF16 router (converted exactly to F32 for talus_ds_router),
//! BF16 Markov / conf (talus_ds_bf16_mv). The LM head and token embedding are the target's own tensors.
//! The drafter is outside the target's bitwise contract: it only proposes tokens, the exact greedy verify decides.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use talus_core_api::{CoreError, QuantType, Result};
use talus_gguf::GgufFile;

fn bad(reason: String) -> CoreError {
    CoreError::InvalidArgument { reason }
}

/// drafter blocks, positions per block, routed experts per block / used per row, sliding window
pub const DSP_BLOCKS: usize = 3;
pub const DSP_BS: usize = 5;
pub const DSP_EXPERTS: usize = 128;
pub const DSP_EXPERTS_USED: usize = 3;
pub const DSP_WIN: usize = 128;
/// the noise token of the draft block's rows 1..4
pub const DSP_NOISE: u32 = 128799;

/// ggml type ids the shipped ds_mmvq_ids runs (mimo_kernels.cu DS_IDS_CASE)
pub fn ids_kernel_supports(ggml: u32) -> bool {
    matches!(ggml, 16 | 17 | 18 | 19 | 22)
}

/// One routed-expert matrix in the side file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpSlice {
    pub offset: u64,
    pub rows: u64,
    pub row_bytes: u64,
}

pub struct DsparkCatalog {
    pub sidecar: GgufFile,
    pub dense_q4: Option<GgufFile>,
    pub sidecar_path: PathBuf,
    pub experts_path: PathBuf,
    /// ggml type of the requantized experts
    pub exp_ggml: u32,
    /// [block][gate, up, down][expert]
    pub exp: Vec<[Vec<ExpSlice>; 3]>,
    pub target_layers: Vec<usize>,
    /// [block]: the routed experts to load, ascending (all DSP_EXPERTS unless TALUS_DS_DSPARK_KEEP names a subset)
    pub keep: Vec<Vec<usize>>,
}

/// TALUS_DS_DSPARK_KEEP=builtin:n128: the P* keep list (N128), embedded.
const KEEP_N128: &str = include_str!("res/ds41-dspark-keep.n128.json");

/// Parse a TALUS_DS_DSPARK_KEEP file: `{"keep": [[ids], [ids], [ids]]}`, per block ascending distinct ids < DSP_EXPERTS, at
/// least the 6 the router kernel ranks.
pub fn parse_keep(js: &str) -> Result<Vec<Vec<usize>>> {
    let v: serde_json::Value =
        serde_json::from_str(js).map_err(|e| bad(format!("DSpark keep: {e}")))?;
    let blocks = v["keep"]
        .as_array()
        .filter(|a| a.len() == DSP_BLOCKS)
        .ok_or_else(|| bad(format!("DSpark keep: want {DSP_BLOCKS} lists in \"keep\"")))?;
    let mut out = Vec::new();
    for (b, l) in blocks.iter().enumerate() {
        let ids: Option<Vec<usize>> = l.as_array().map(|a| {
            a.iter()
                .map(|x| x.as_u64().map_or(usize::MAX, |x| x as usize))
                .collect()
        });
        let ids = ids.unwrap_or_default();
        if ids.len() < 6
            || ids.windows(2).any(|w| w[0] >= w[1])
            || ids.iter().any(|&e| e >= DSP_EXPERTS)
        {
            return Err(bad(format!(
                "DSpark keep: block {b} needs at least 6 ascending distinct ids below {DSP_EXPERTS}"
            )));
        }
        out.push(ids);
    }
    Ok(out)
}

/// Expert id -> its slot among the loaded ones (-1: not loaded).
pub fn keep_slots(keep: &[usize]) -> Vec<i32> {
    let mut m = vec![-1i32; DSP_EXPERTS];
    for (s, &e) in keep.iter().enumerate() {
        m[e] = s as i32;
    }
    m
}

/// (name suffix, expected type, dims [ne0, ne1, ..]) of each per-block tensor
fn block_spec() -> Vec<(&'static str, QuantType, Vec<u64>)> {
    use QuantType::*;
    vec![
        ("attn_norm.weight", F32, vec![5120]),
        ("attn_q_a.weight", Q8_0, vec![5120, 1280]),
        ("attn_q_a_norm.weight", F32, vec![1280]),
        ("attn_q_b.weight", Q8_0, vec![1280, 32768]),
        ("attn_kv.weight", Q8_0, vec![5120, 512]),
        ("attn_kv_a_norm.weight", F32, vec![512]),
        ("attn_sinks.weight", F32, vec![64]),
        ("attn_output_a.weight", Q8_0, vec![4096, 8192]),
        ("attn_output_b.weight", Q8_0, vec![8192, 5120]),
        ("ffn_norm.weight", F32, vec![5120]),
        ("ffn_gate_inp.weight", BF16, vec![5120, 128]),
        ("exp_probs_b.bias", F32, vec![128]),
        ("ffn_gate_shexp.weight", Q8_0, vec![5120, 2304]),
        ("ffn_up_shexp.weight", Q8_0, vec![5120, 2304]),
        ("ffn_down_shexp.weight", Q8_0, vec![2304, 5120]),
        ("hc_attn_fn.weight", F32, vec![20480, 24]),
        ("hc_attn_scale.weight", F32, vec![3]),
        ("hc_attn_base.weight", F32, vec![24]),
        ("hc_ffn_fn.weight", F32, vec![20480, 24]),
        ("hc_ffn_scale.weight", F32, vec![3]),
        ("hc_ffn_base.weight", F32, vec![24]),
    ]
}

fn global_spec() -> Vec<(&'static str, QuantType, Vec<u64>)> {
    use QuantType::*;
    vec![
        ("fc.weight", Q8_0, vec![15360, 5120]),
        ("enc.output_norm.weight", F32, vec![5120]),
        ("output_norm.weight", F32, vec![5120]),
        ("markov_w1.weight", BF16, vec![256, 129280]),
        ("markov_w2.weight", BF16, vec![256, 129280]),
        ("conf_proj.weight", BF16, vec![5376, 1]),
    ]
}

impl DsparkCatalog {
    /// Open and check the sidecar and the experts side file (`<experts>` raw bytes + `<experts>.json`).
    pub fn open(sidecar: &Path, experts: &Path) -> Result<Self> {
        let f = GgufFile::open(sidecar)
            .map_err(|e| bad(format!("DSpark sidecar {}: {e}", sidecar.display())))?;
        let u = |k: &str| f.get_u64(k);
        let arch = f.get_str("general.architecture").unwrap_or("?");
        if arch != "dflash" {
            return Err(bad(format!(
                "DSpark sidecar: architecture {arch}, expected dflash"
            )));
        }
        for (k, want) in [
            ("dflash.block_count", DSP_BLOCKS),
            ("dflash.block_size", DSP_BS),
            ("dflash.expert_count", DSP_EXPERTS),
            ("dflash.expert_used_count", DSP_EXPERTS_USED),
            ("dflash.attention.sliding_window", DSP_WIN),
        ] {
            if u(k) != Some(want as u64) {
                return Err(bad(format!(
                    "DSpark sidecar: {k} = {:?}, expected {want}",
                    u(k)
                )));
            }
        }
        let target_layers: Vec<usize> = f
            .get_metadata("dflash.target_layers")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_u64())
                    .map(|x| x as usize)
                    .collect()
            })
            .unwrap_or_default();
        if target_layers != [37, 38, 39] {
            return Err(bad(format!(
                "DSpark sidecar: target_layers {target_layers:?}, expected [37, 38, 39]"
            )));
        }
        let check = |name: String, ty: QuantType, dims: &[u64]| -> Result<()> {
            let t = f
                .find_tensor(&name)
                .ok_or_else(|| bad(format!("DSpark sidecar: no {name}")))?;
            if t.qtype != ty || t.shape() != dims {
                return Err(bad(format!(
                    "DSpark sidecar: {name} is {:?} {:?}, expected {ty:?} {dims:?}",
                    t.qtype,
                    t.shape()
                )));
            }
            Ok(())
        };
        for (n, ty, d) in global_spec() {
            check(n.to_string(), ty, &d)?;
        }
        for b in 0..DSP_BLOCKS {
            for (n, ty, d) in block_spec() {
                check(format!("blk.{b}.{n}"), ty, &d)?;
            }
        }
        let dense_q4 = std::env::var_os("TALUS_DS_DSPARK_Q4_DENSE")
            .map(|path| -> Result<GgufFile> {
                let overlay = GgufFile::open(Path::new(&path))
                    .map_err(|e| bad(format!("DSpark Q4_K overlay: {e}")))?;
                if overlay.get_str("general.architecture") != Some("dflash-dense")
                    || overlay.tensors().is_empty()
                {
                    return Err(bad(
                        "DSpark Q4_K overlay: expected nonempty dflash-dense".into()
                    ));
                }
                for t in overlay.tensors() {
                    let original = f
                        .find_tensor(&t.name)
                        .ok_or_else(|| bad(format!("unknown DSpark dense tensor {}", t.name)))?;
                    if original.qtype != QuantType::Q8_0
                        || t.qtype != QuantType::Q4_K
                        || t.shape() != original.shape()
                    {
                        return Err(bad(format!(
                            "invalid DSpark Q4_K overlay tensor {}",
                            t.name
                        )));
                    }
                }
                Ok(overlay)
            })
            .transpose()?;
        // experts side file
        let mut jp = experts.as_os_str().to_owned();
        jp.push(".json");
        let js = std::fs::read_to_string(&jp).map_err(|e| {
            bad(format!(
                "DSpark experts map {}: {e}",
                Path::new(&jp).display()
            ))
        })?;
        let v: serde_json::Value =
            serde_json::from_str(&js).map_err(|e| bad(format!("DSpark experts map: {e}")))?;
        let ty_name = v["type"].as_str().unwrap_or("");
        let exp_ggml = match ty_name {
            "IQ2_XXS" => 16,
            "IQ2_XS" => 17,
            "IQ3_XXS" => 18,
            "IQ1_S" => 19,
            "IQ2_S" => 22,
            "Q2_K" if std::env::var_os("TALUS_DS_DSPARK_Q2_KERNEL_LIB").is_some() => 10,
            _ => 0,
        };
        let qt = QuantType::from_ggml_type_id(exp_ggml)
            .ok_or_else(|| bad(format!("DSpark experts: unknown type {ty_name}")))?;
        if exp_ggml != 10 && !ids_kernel_supports(exp_ggml) {
            return Err(bad(format!("DSpark experts: {ty_name} has no shipped ds_mmvq_ids kernel (IQ1_S / IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS)")));
        }
        let rows = v["rows"]
            .as_object()
            .ok_or_else(|| bad("DSpark experts map: no rows".into()))?;
        let fsz = std::fs::metadata(experts)
            .map_err(|e| bad(format!("DSpark experts {}: {e}", experts.display())))?
            .len();
        let (blk_vals, blk_bytes) = qt.block_geometry();
        let mut exp = Vec::new();
        for b in 0..DSP_BLOCKS {
            let mut kinds: [Vec<ExpSlice>; 3] = Default::default();
            for (ki, (k, n_in, n_out)) in [
                ("ffn_gate_exps", 5120u64, 2304u64),
                ("ffn_up_exps", 5120, 2304),
                ("ffn_down_exps", 2304, 5120),
            ]
            .iter()
            .enumerate()
            {
                for e in 0..DSP_EXPERTS {
                    let key = format!("blk.{b}.{k}.{e}");
                    let a = rows
                        .get(&key)
                        .and_then(|x| x.as_array())
                        .ok_or_else(|| bad(format!("DSpark experts map: no {key}")))?;
                    let g = |i: usize| a.get(i).and_then(|x| x.as_u64()).unwrap_or(u64::MAX);
                    let s = ExpSlice {
                        offset: g(0),
                        rows: g(1),
                        row_bytes: g(2),
                    };
                    let want_rb = n_in / blk_vals as u64 * blk_bytes as u64;
                    if s.rows != *n_out
                        || s.row_bytes != want_rb
                        || s.offset.saturating_add(s.rows * s.row_bytes) > fsz
                    {
                        return Err(bad(format!("DSpark experts: {key} = {s:?}, expected {n_out} rows x {want_rb} B inside {fsz} B")));
                    }
                    kinds[ki].push(s);
                }
            }
            exp.push(kinds);
        }
        let keep = match std::env::var("TALUS_DS_DSPARK_KEEP") {
            // the Talus 2.0 profile default (P*: keep.n128.json 61c28afc, 128 of 256 experts per block)
            Ok(p) if p.trim() == "builtin:n128" => parse_keep(KEEP_N128)?,
            Ok(p) if !p.trim().is_empty() => {
                let js = std::fs::read_to_string(p.trim())
                    .map_err(|e| bad(format!("DSpark keep {p}: {e}")))?;
                parse_keep(&js)?
            }
            _ => vec![(0..DSP_EXPERTS).collect(); DSP_BLOCKS],
        };
        Ok(DsparkCatalog {
            keep,
            sidecar: f,
            dense_q4,
            sidecar_path: sidecar.to_path_buf(),
            experts_path: experts.to_path_buf(),
            exp_ggml,
            exp,
            target_layers,
        })
    }

    /// Device bytes the drafter keeps resident (its own tensors; the LM head / embedding are the target's).
    pub fn resident_bytes(&self) -> u64 {
        let own: u64 = self
            .sidecar
            .tensors()
            .iter()
            .filter(|t| !t.name.contains("_exps."))
            .map(|t| {
                self.dense_q4
                    .as_ref()
                    .and_then(|q4| q4.find_tensor(&t.name))
                    .unwrap_or(t)
                    .byte_size
            })
            .sum();
        let ex: u64 = self
            .exp
            .iter()
            .zip(&self.keep)
            .flat_map(|(k, ids)| k.iter().flat_map(move |v| ids.iter().map(move |&e| &v[e])))
            .map(|s| s.rows * s.row_bytes)
            .sum();
        // BF16 router -> F32 (+ 2 x 5120 x 128 B per block), ring [3][128][512] f16, block activations (generous)
        own + ex
            + DSP_BLOCKS as u64 * 5120 * 128 * 2
            + (DSP_BLOCKS * DSP_WIN * 512 * 2) as u64
            + (64 << 20)
    }

    /// tensor counts by kind for logs
    pub fn summary(&self) -> String {
        let mut by: BTreeMap<String, u64> = BTreeMap::new();
        for t in self
            .sidecar
            .tensors()
            .iter()
            .filter(|t| !t.name.contains("_exps."))
        {
            *by.entry(format!("{:?}", t.qtype)).or_default() += t.byte_size;
        }
        format!(
            "DSpark drafter: sidecar {} ({}), experts {} (ggml {}), resident {:.2} GiB",
            self.sidecar_path.display(),
            by.iter()
                .map(|(k, v)| format!("{k} {:.2} GiB", *v as f64 / (1u64 << 30) as f64))
                .collect::<Vec<_>>()
                .join(", "),
            self.experts_path.display(),
            self.exp_ggml,
            self.resident_bytes() as f64 / (1u64 << 30) as f64
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keep_lists_are_checked_and_mapped() {
        let all: Vec<String> = (0..DSP_EXPERTS).map(|e| e.to_string()).collect();
        let f = format!("[{}]", all.join(","));
        let k = parse_keep(&format!("{{\"keep\": [{f}, [1,3,5,7,9,127], {f}]}}")).unwrap();
        assert_eq!(k[1], vec![1, 3, 5, 7, 9, 127]);
        let m = keep_slots(&k[1]);
        assert_eq!((m[1], m[9], m[127], m[0], m[126]), (0, 4, 5, -1, -1));
        assert!(keep_slots(&k[0])
            .iter()
            .enumerate()
            .all(|(e, &s)| s == e as i32));
        for bad in [
            format!("{{\"keep\": [{f}, {f}]}}"),                // two blocks
            format!("{{\"keep\": [{f}, [1,2,3,4,5], {f}]}}"),   // fewer than 6
            format!("{{\"keep\": [{f}, [1,2,3,4,5,5], {f}]}}"), // repeated
            format!("{{\"keep\": [{f}, [1,2,3,4,5,128], {f}]}}"), // out of range
            "{}".to_string(),
        ] {
            assert!(parse_keep(&bad).is_err(), "{bad}");
        }
    }

    /// The real sidecar (TALUS_DS_DSPARK_TEST=<sidecar> + TALUS_DS_DSPARK_TEST_EXPERTS=<bin>; skipped if unset).
    #[test]
    fn dspark_catalog_real() {
        let (Ok(s), Ok(x)) = (
            std::env::var("TALUS_DS_DSPARK_TEST"),
            std::env::var("TALUS_DS_DSPARK_TEST_EXPERTS"),
        ) else {
            eprintln!("skip: TALUS_DS_DSPARK_TEST(_EXPERTS) not set");
            return;
        };
        let c = DsparkCatalog::open(Path::new(&s), Path::new(&x)).expect("catalog");
        eprintln!("{}", c.summary());
        assert_eq!(c.exp.len(), DSP_BLOCKS);
        assert!(ids_kernel_supports(c.exp_ggml));
    }

    #[test]
    fn ids_types() {
        assert!(
            ids_kernel_supports(22)
                && ids_kernel_supports(18)
                && !ids_kernel_supports(10)
                && !ids_kernel_supports(11)
                && !ids_kernel_supports(39)
        );
    }
}
