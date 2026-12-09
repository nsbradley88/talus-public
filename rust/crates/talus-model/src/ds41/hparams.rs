//! DeepSeek V4.1 Flash (`deepseek41`) hyper-parameters, read from the GGUF KV of shard 1.
//!
//! Every value the forward pass needs is read from the GGUF (nothing is hard-coded from config.json); geometry the
//! Talus kernels assume (hc = 4, 512-dim latent, 64 rope dims, 128-dim indexer heads) is checked here so an
//! unexpected GGUF fails at open, not inside a kernel.

use talus_core_api::{CoreError, Result};
use talus_gguf::GgufValue;

pub const ARCH_NAME: &str = "deepseek41";

/// `deepseek41.expert_gating_func` values (llama.cpp `llama_expert_gating_func_type`).
pub const GATING_SQRT_SOFTPLUS: u32 = 4;

/// Metadata lookup over one header (shard 1) or a merged multi-shard view.
pub trait Meta {
    fn meta(&self, key: &str) -> Option<&GgufValue>;
}

impl Meta for talus_gguf::GgufFile {
    fn meta(&self, key: &str) -> Option<&GgufValue> {
        self.get_metadata(key)
    }
}

impl Meta for std::collections::BTreeMap<String, GgufValue> {
    fn meta(&self, key: &str) -> Option<&GgufValue> {
        self.get(key)
    }
}

fn bad(field: &'static str, reason: impl Into<String>) -> CoreError {
    CoreError::InvalidModelDesc {
        field,
        reason: reason.into(),
    }
}

fn key(s: &str) -> String {
    format!("{ARCH_NAME}.{s}")
}

fn u(g: &dyn Meta, k: &'static str) -> Result<usize> {
    g.meta(&key(k))
        .and_then(GgufValue::as_u64)
        .map(|v| v as usize)
        .ok_or_else(|| {
            bad(
                k,
                format!("missing or non-integer GGUF key {ARCH_NAME}.{k}"),
            )
        })
}

fn u_or(g: &dyn Meta, k: &'static str, def: usize) -> usize {
    g.meta(&key(k))
        .and_then(GgufValue::as_u64)
        .map(|v| v as usize)
        .unwrap_or(def)
}

fn f(g: &dyn Meta, k: &'static str) -> Result<f64> {
    g.meta(&key(k))
        .and_then(GgufValue::as_f64)
        .ok_or_else(|| bad(k, format!("missing or non-float GGUF key {ARCH_NAME}.{k}")))
}

fn arr_u(g: &dyn Meta, k: &'static str) -> Result<Vec<u64>> {
    match g.meta(&key(k)) {
        Some(GgufValue::Array(a)) => a
            .iter()
            .map(|v| {
                v.as_u64()
                    .ok_or_else(|| bad(k, "non-integer array element"))
            })
            .collect(),
        Some(_) => Err(bad(k, "not an array")),
        None => Err(bad(k, format!("missing GGUF key {ARCH_NAME}.{k}"))),
    }
}

fn arr_f(g: &dyn Meta, k: &'static str) -> Result<Vec<f32>> {
    match g.meta(&key(k)) {
        Some(GgufValue::Array(a)) => a
            .iter()
            .map(|v| {
                v.as_f64()
                    .map(|x| x as f32)
                    .ok_or_else(|| bad(k, "non-float array element"))
            })
            .collect(),
        Some(_) => Err(bad(k, "not an array")),
        None => Err(bad(k, format!("missing GGUF key {ARCH_NAME}.{k}"))),
    }
}

/// Attention kind of one layer (from `attention.compress_ratios`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttnKind {
    /// Sliding window (128) + sinks only (`compress_ratio == 0`; layers 0-1).
    SwaOnly,
    /// Window + compressed KV at `ratio` (2: softmax-gated pool, layers 2-19; 1: RMSNorm(wkv), layers 20-39).
    Compressed { ratio: u32 },
}

/// YaRN rope parameters (one table per base: plain SWA layers use `freq_base` without YaRN; compressed layers use
/// `compress_freq_base` with YaRN).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rope {
    pub n_rot: usize,
    pub freq_base: f32,
    pub compress_freq_base: f32,
    pub factor: f32,
    pub orig_ctx: usize,
    pub beta_fast: f32,
    pub beta_slow: f32,
}

/// Engram (per-layer n-gram embedding, `ple.*` / `engram.*` keys).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Engram {
    pub layers: Vec<usize>,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub head_dim: usize,
    /// Per (layer, n-gram) multiplier of the rolling hash: `layers.len() * ngram_size` values in GGUF order.
    pub layer_multipliers: Vec<u64>,
    /// Row offset of each (layer, n-gram order, head) table inside `per_layer_token_embd`.
    pub head_offsets: Vec<u64>,
    /// Rows (prime bucket count) of each table.
    pub head_vocab_sizes: Vec<u64>,
    /// Bucket base of the hash tables (0 when the header leaves it out).
    pub vocab_size: u64,
    pub pad_token: u32,
    /// Compressed token-id space (0 = unknown: no key and no token_map in the header).
    pub compressed_vocab: usize,
    /// Raw token id -> compressed id (`engram.token_map`, one per vocabulary entry). Empty when the header was read
    /// without it (compact fixtures).
    pub token_map: Vec<u32>,
}

impl Engram {
    /// Rows looked up per token per Engram layer: (ngram_size - 1) n-gram orders (2..=ngram_size) x heads.
    pub fn rows_per_token(&self) -> usize {
        self.ngram_size.saturating_sub(1) * self.heads_per_ngram
    }
}

/// DSpark (multi-token draft) block parameters; the draft layers are not in the phase-1 GGUF sets.
#[derive(Debug, Clone, PartialEq)]
pub struct DSpark {
    pub block_size: usize,
    pub noise_token: u32,
    pub target_layers: Vec<usize>,
    pub markov_rank: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Ds41Hparams {
    pub n_layer: usize,
    pub n_embd: usize,
    /// hc_mult * n_embd (the mHC residual width, `embedding_length_out`).
    pub n_embd_hc: usize,
    /// Vocabulary size (tokenizer length, else `token_embd` dim 1; 0 until known).
    pub n_vocab: usize,
    pub ctx_train: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    /// Latent head width (key = value = 512).
    pub head_dim: usize,
    pub q_lora: usize,
    pub o_lora: usize,
    pub o_groups: usize,
    pub swa: usize,
    pub rope: Rope,
    pub rms_eps: f32,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_expert_shared: usize,
    pub n_ff_exp: usize,
    pub gating: u32,
    pub w_scale: f32,
    pub w_norm: bool,
    pub clamp_exp: Vec<f32>,
    pub clamp_shexp: Vec<f32>,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub idx_topk: usize,
    /// Per backbone layer (the GGUF array also covers the 3 DSpark layers; those entries are dropped here).
    pub compress_ratios: Vec<u32>,
    /// Layers that compress their own KV (and own index keys): 2, 8, 14, 20.
    pub kv_source_layers: Vec<usize>,
    /// Layers that run the indexer top-k (owner + rescoring): 2, 8, 14, 20, 24, 28, 32, 36.
    pub idx_source_layers: Vec<usize>,
    /// Candidate-block pre-selection source layer (None: the GGUF has no candidate selection).
    pub cand_source_layer: Option<usize>,
    pub cand_topk_blocks: usize,
    pub cand_block: usize,
    pub hc_mult: usize,
    pub hc_iters: usize,
    pub hc_eps: f32,
    pub engram: Engram,
    pub dspark: DSpark,
    pub bos: u32,
    pub eos: u32,
}

impl Ds41Hparams {
    pub fn from_meta(g: &dyn Meta) -> Result<Self> {
        let arch = g
            .meta("general.architecture")
            .and_then(GgufValue::as_str)
            .unwrap_or("");
        if arch != ARCH_NAME {
            return Err(CoreError::UnsupportedArch {
                arch: arch.to_string(),
                supported: &[ARCH_NAME],
            });
        }
        let n_layer = u(g, "block_count")?;
        let mut compress_ratios: Vec<u32> = arr_u(g, "attention.compress_ratios")?
            .into_iter()
            .map(|v| v as u32)
            .collect();
        if compress_ratios.len() < n_layer {
            return Err(bad(
                "attention.compress_ratios",
                format!("{} entries < block_count {n_layer}", compress_ratios.len()),
            ));
        }
        compress_ratios.truncate(n_layer);
        let to_usize = |v: Vec<u64>| v.into_iter().map(|x| x as usize).collect::<Vec<_>>();
        let hc_mult = u(g, "hyper_connection.count")?;
        let n_embd = u(g, "embedding_length")?;
        let tok_u32 = |k: &str| g.meta(k).and_then(GgufValue::as_u64).map(|v| v as u32);
        let token_map = match g.meta(&key("engram.token_map")) {
            Some(GgufValue::Array(a)) => a
                .iter()
                .map(|v| v.as_u64().map(|x| x as u32))
                .collect::<Option<Vec<u32>>>()
                .ok_or_else(|| bad("engram.token_map", "non-integer element"))?,
            _ => Vec::new(),
        };
        let hp = Self {
            n_layer,
            n_embd,
            n_embd_hc: u_or(g, "embedding_length_out", hc_mult * n_embd),
            // from the tokenizer when the header carries it; the catalog sets it from token_embd otherwise
            n_vocab: match g.meta("tokenizer.ggml.tokens") {
                Some(GgufValue::Array(a)) => a.len(),
                _ => 0,
            },
            ctx_train: u(g, "context_length")?,
            n_head: u(g, "attention.head_count")?,
            n_head_kv: u(g, "attention.head_count_kv")?,
            head_dim: u(g, "attention.key_length")?,
            q_lora: u(g, "attention.q_lora_rank")?,
            o_lora: u(g, "attention.output_lora_rank")?,
            o_groups: u(g, "attention.output_group_count")?,
            swa: u(g, "attention.sliding_window")?,
            rope: Rope {
                n_rot: u(g, "rope.dimension_count")?,
                freq_base: f(g, "rope.freq_base")? as f32,
                compress_freq_base: f(g, "attention.compress_rope_freq_base")? as f32,
                factor: f(g, "rope.scaling.factor")? as f32,
                orig_ctx: u(g, "rope.scaling.original_context_length")?,
                beta_fast: f(g, "rope.scaling.yarn_beta_fast")? as f32,
                beta_slow: f(g, "rope.scaling.yarn_beta_slow")? as f32,
            },
            rms_eps: f(g, "attention.layer_norm_rms_epsilon")? as f32,
            n_expert: u(g, "expert_count")?,
            n_expert_used: u(g, "expert_used_count")?,
            n_expert_shared: u(g, "expert_shared_count")?,
            n_ff_exp: u(g, "expert_feed_forward_length")?,
            gating: u(g, "expert_gating_func")? as u32,
            w_scale: f(g, "expert_weights_scale")? as f32,
            w_norm: g
                .meta(&key("expert_weights_norm"))
                .and_then(GgufValue::as_bool)
                .unwrap_or(false),
            clamp_exp: arr_f(g, "swiglu_clamp_exp")?,
            clamp_shexp: arr_f(g, "swiglu_clamp_shexp")?,
            idx_heads: u(g, "attention.indexer.head_count")?,
            idx_dim: u(g, "attention.indexer.key_length")?,
            idx_topk: u(g, "attention.indexer.top_k")?,
            compress_ratios,
            kv_source_layers: to_usize(arr_u(g, "attention.kv_source_layers")?),
            idx_source_layers: to_usize(arr_u(g, "attention.indexer.source_layers")?),
            // optional (as in llama.cpp): no candidate pre-selection when absent
            cand_source_layer: g
                .meta(&key("attention.indexer.candidate_source_layer"))
                .and_then(GgufValue::as_i64)
                .filter(|&v| v >= 0)
                .map(|v| v as usize),
            cand_topk_blocks: u_or(g, "attention.indexer.candidate_top_k_blocks", 0),
            cand_block: u_or(g, "attention.indexer.candidate_block_size", 0),
            hc_mult,
            hc_iters: u(g, "hyper_connection.sinkhorn_iterations")?,
            hc_eps: f(g, "hyper_connection.epsilon")? as f32,
            engram: if g.meta(&key("ple.layers")).is_some() {
                Engram {
                    layers: to_usize(arr_u(g, "ple.layers")?),
                    ngram_size: u(g, "ple.ngram_size")?,
                    heads_per_ngram: u(g, "ple.heads_per_ngram")?,
                    head_dim: u(g, "embedding_length_per_layer_input")?,
                    layer_multipliers: arr_u(g, "ple.layer_multipliers")?,
                    head_offsets: arr_u(g, "ple.head_offsets")?,
                    head_vocab_sizes: arr_u(g, "ple.head_vocab_sizes")?,
                    // engram.vocab_size / compressed_vocab_size are absent from the ISTA (GSQ-RCO) headers: the
                    // tables carry their own sizes and the compressed vocab is max(token_map) + 1
                    vocab_size: u_or(g, "engram.vocab_size", 0) as u64,
                    pad_token: u(g, "engram.pad_token_id")? as u32,
                    compressed_vocab: u_or(
                        g,
                        "engram.compressed_vocab_size",
                        token_map.iter().max().map_or(0, |&m| m as usize + 1),
                    ),
                    token_map,
                }
            } else {
                // no Engram (e.g. the parity mini model): llama.cpp builds no Engram ops either
                Engram::default()
            },
            dspark: DSpark {
                block_size: u_or(g, "dspark.block_size", 0),
                noise_token: u_or(g, "dspark.noise_token_id", 0) as u32,
                target_layers: arr_u(g, "dspark.target_layers")
                    .map(to_usize)
                    .unwrap_or_default(),
                markov_rank: u_or(g, "dspark.markov_rank", 0),
                n_expert: u_or(g, "dspark.expert_count", 0),
                n_expert_used: u_or(g, "dspark.expert_used_count", 0),
            },
            bos: tok_u32("tokenizer.ggml.bos_token_id").unwrap_or(0),
            eos: tok_u32("tokenizer.ggml.eos_token_id").unwrap_or(1),
        };
        hp.validate()?;
        Ok(hp)
    }

    /// Geometry the Talus DS41 path assumes; anything else is refused at open.
    pub fn validate(&self) -> Result<()> {
        let refuse = |reason: String| {
            Err(CoreError::CapabilityRefused {
                arch: ARCH_NAME.into(),
                reason,
            })
        };
        let checks: [(&str, usize, usize); 9] = [
            ("hyper_connection.count", self.hc_mult, 4),
            ("attention.head_count_kv", self.n_head_kv, 1),
            ("attention.key_length", self.head_dim, 512),
            ("rope.dimension_count", self.rope.n_rot, 64),
            ("attention.indexer.key_length", self.idx_dim, 128),
            ("expert_shared_count", self.n_expert_shared, 1),
            (
                "embedding_length_out",
                self.n_embd_hc,
                self.hc_mult * self.n_embd,
            ),
            (
                "ple.ngram_size",
                self.engram.ngram_size,
                if self.engram.layers.is_empty() { 0 } else { 4 },
            ),
            (
                "embedding_length_per_layer_input",
                self.engram.head_dim,
                if self.engram.layers.is_empty() {
                    0
                } else {
                    256
                },
            ),
        ];
        for (k, have, want) in checks {
            if have != want {
                return refuse(format!("{k} = {have}, expected {want}"));
            }
        }
        if self.gating != GATING_SQRT_SOFTPLUS {
            return refuse(format!(
                "expert_gating_func = {}, expected {GATING_SQRT_SOFTPLUS} (sqrt-softplus)",
                self.gating
            ));
        }
        if self.n_head * self.head_dim % self.o_groups != 0 {
            return refuse(format!(
                "n_head*head_dim {} not divisible by output groups {}",
                self.n_head * self.head_dim,
                self.o_groups
            ));
        }
        for (k, v) in [
            ("swiglu_clamp_exp", self.clamp_exp.len()),
            ("swiglu_clamp_shexp", self.clamp_shexp.len()),
        ] {
            if v != self.n_layer {
                return refuse(format!("{k} has {v} entries, expected {}", self.n_layer));
            }
        }
        for &l in self
            .kv_source_layers
            .iter()
            .chain(&self.idx_source_layers)
            .chain(&self.engram.layers)
        {
            if l >= self.n_layer {
                return refuse(format!("source/engram layer {l} >= block_count"));
            }
        }
        for &l in &self.kv_source_layers {
            if self.compress_ratios[l] == 0 {
                return refuse(format!("kv source layer {l} has compress ratio 0"));
            }
        }
        for il in 0..self.n_layer {
            if self.compress_ratios[il] == 0 {
                continue;
            }
            match self.kv_source_of(il) {
                Some(s) if self.compress_ratios[s] == self.compress_ratios[il] => {}
                Some(s) => {
                    return refuse(format!(
                        "layer {il} (ratio {}) would read kv source {s} (ratio {})",
                        self.compress_ratios[il], self.compress_ratios[s]
                    ))
                }
                None => {
                    return refuse(format!(
                        "compressed layer {il} has no kv source at or below it"
                    ))
                }
            }
            if self.idx_source_of(il).is_none() {
                return refuse(format!("compressed layer {il} has no indexer source"));
            }
        }
        let n_tab = self.engram.layers.len() * self.engram.rows_per_token();
        if self.engram.head_offsets.len() != n_tab || self.engram.head_vocab_sizes.len() != n_tab {
            return refuse(format!(
                "engram tables: {} offsets / {} sizes, expected {n_tab}",
                self.engram.head_offsets.len(),
                self.engram.head_vocab_sizes.len()
            ));
        }
        for i in 1..n_tab {
            if self.engram.head_offsets[i]
                != self.engram.head_offsets[i - 1] + self.engram.head_vocab_sizes[i - 1]
            {
                return refuse(format!("engram head_offsets not contiguous at table {i}"));
            }
        }
        if !self.engram.token_map.is_empty() && self.engram.compressed_vocab > 0 {
            if self.n_vocab != 0 && self.engram.token_map.len() != self.n_vocab {
                return refuse(format!(
                    "engram.token_map has {} entries, vocabulary {}",
                    self.engram.token_map.len(),
                    self.n_vocab
                ));
            }
            if let Some(&m) = self
                .engram
                .token_map
                .iter()
                .find(|&&m| m as usize >= self.engram.compressed_vocab)
            {
                return refuse(format!(
                    "engram.token_map value {m} >= compressed vocab {}",
                    self.engram.compressed_vocab
                ));
            }
        }
        Ok(())
    }

    /// Total Engram table rows (`per_layer_token_embd` dim 1).
    pub fn engram_rows(&self) -> u64 {
        match (
            self.engram.head_offsets.last(),
            self.engram.head_vocab_sizes.last(),
        ) {
            (Some(o), Some(s)) => o + s,
            _ => 0,
        }
    }

    pub fn attn_kind(&self, il: usize) -> AttnKind {
        match self.compress_ratios[il] {
            0 => AttnKind::SwaOnly,
            r => AttnKind::Compressed { ratio: r },
        }
    }

    /// Layer that produced the compressed KV / index keys layer `il` reads: the last kv source at or below `il`
    /// (one shared slot, overwritten by each source in layer order). None for SWA-only. Checked at open: a consumer
    /// has the same compress ratio as its source.
    pub fn kv_source_of(&self, il: usize) -> Option<usize> {
        if self.compress_ratios[il] == 0 {
            return None;
        }
        self.kv_source_layers
            .iter()
            .copied()
            .filter(|&s| s <= il)
            .max()
    }

    /// Layer whose indexer top-k layer `il` uses (the last index source at or below `il`); None for SWA-only.
    pub fn idx_source_of(&self, il: usize) -> Option<usize> {
        if self.compress_ratios[il] == 0 {
            return None;
        }
        self.idx_source_layers
            .iter()
            .copied()
            .filter(|&s| s <= il)
            .max()
    }

    pub fn is_engram_layer(&self, il: usize) -> bool {
        self.engram.layers.contains(&il)
    }

    /// mHC mix width: (2 + hc) * hc (pre, post, comb).
    pub fn hc_mix(&self) -> usize {
        (2 + self.hc_mult) * self.hc_mult
    }
}
