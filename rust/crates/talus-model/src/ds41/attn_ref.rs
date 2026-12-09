//! CPU reference of the DeepSeek V4.1 attention block (M2b), prefill of one sequence from position 0, in the
//! llama.cpp op order of the deepseek41 graph (so its named tensors line up one to one) and the DeepSeek reference
//! formulas (MIT model.py). f32 weights (dequantized from the GGUF), f32/f64 math; slow and exact, for parity only.
//!
//! Per layer `il`, input `x` = attn_norm output [nt, d]:
//!   qr_norm = rms(wq_a x) * q_a_norm;  q = rope(wq_b qr_norm) on the last n_rot dims of each 512 head
//!   kv      = rope(rms(wkv x) * kv_a_norm)           (one 512 latent per token, K = V)
//!   compressed (ratio r > 0, kv source = the layer itself or the last source below):
//!     source: comp = rms(sum_j softmax_j(wgate x_j) * wkv_c x_j over each group of r) * comp_norm (ratio 1:
//!             rms(wkv_c x) * comp_norm), row g at position g*r: index key ik = rope(rms(idx_k comp) * k_norm),
//!             comp_k = rope(comp)
//!     index source: score[t, g] = sum_h relu(iq_h(t) . ik_g) * iw_h(t) / sqrt(idx_dim*idx_heads),
//!             iq = rope(idx_q_b qr_norm), iw = idx_proj x; visible iff (g+1)*r <= t+1; top-k (k = idx_topk)
//!   attention over [window of the last swa tokens | the chosen compressed rows], softmax with the per-head sink as
//!   an extra logit, scale 1/sqrt(512); attn_derope = inverse rope on the output; grouped o-LoRA: attn_wo_a per
//!   group g (head block g of n_head/o_groups heads), attn_out = wo_b . concat_g.
//! Rope: adjacent pairs (llama.cpp ROPE_TYPE_NORM) on dims [nope, 512) of each head; SWA-only layers plain base
//! `freq_base`, compressed layers YaRN with `compress_freq_base` and llama.cpp's mscale 1/(1 + 0.1 ln(1/freq_scale))
//! folded into `attn_factor` (applied to sin/cos, which the inverse rope of the output undoes again).
//! Candidate-block pre-selection (layer >= cand source, only past 16K tokens of visible rows) is not modelled: at the
//! parity prompts (<= 2K tokens, <= 1024 compressed rows) it never removes a row from the top-512.

use super::hparams::{AttnKind, Ds41Hparams};
use super::refops::rms_norm;

/// f32 weights of one layer's attention (row-major [n_out][n_in], i.e. GGUF ne0 = n_in fastest).
#[derive(Debug, Clone, Default)]
pub struct AttnWeights {
    pub q_a: Vec<f32>,
    pub q_a_norm: Vec<f32>,
    pub q_b: Vec<f32>,
    pub kv: Vec<f32>,
    pub kv_norm: Vec<f32>,
    pub sinks: Vec<f32>,
    pub out_a: Vec<f32>,
    pub out_b: Vec<f32>,
    pub comp_kv: Vec<f32>,
    pub comp_gate: Vec<f32>,
    pub comp_norm: Vec<f32>,
    pub idx_k: Vec<f32>,
    pub idx_k_norm: Vec<f32>,
    pub idx_q_b: Vec<f32>,
    pub idx_proj: Vec<f32>,
}

/// y[o] = sum_i w[o*n_in + i] * x[i]  (f64 accumulate)
pub fn matvec(w: &[f32], x: &[f32], n_out: usize) -> Vec<f32> {
    let n_in = x.len();
    assert_eq!(w.len(), n_in * n_out, "matvec shape");
    (0..n_out)
        .map(|o| {
            w[o * n_in..(o + 1) * n_in]
                .iter()
                .zip(x)
                .map(|(&a, &b)| a as f64 * b as f64)
                .sum::<f64>() as f32
        })
        .collect()
}

fn rms(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mut o = vec![0f32; x.len()];
    rms_norm(x, w, eps, &mut o);
    o
}

/// Rope table for one layer kind: (theta per pair, mscale). llama.cpp ggml_rope_yarn semantics.
#[derive(Debug, Clone)]
pub struct RopeTab {
    pub n_rot: usize,
    pub base: f32,
    pub freq_scale: f32,
    pub ext_factor: f32,
    pub attn_factor: f32,
    pub corr: [f32; 2],
}

impl RopeTab {
    pub fn for_layer(hp: &Ds41Hparams, kind: AttnKind) -> Self {
        let r = &hp.rope;
        match kind {
            AttnKind::SwaOnly => Self {
                n_rot: r.n_rot,
                base: r.freq_base,
                freq_scale: 1.0,
                ext_factor: 0.0,
                attn_factor: 1.0,
                corr: [0.0, 0.0],
            },
            AttnKind::Compressed { .. } => {
                let fs = 1.0 / r.factor;
                let corr_dim = |rot: f32| {
                    r.n_rot as f32 * (r.orig_ctx as f32 / (rot * 2.0 * std::f32::consts::PI)).ln()
                        / (2.0 * r.compress_freq_base.ln())
                };
                let lo = corr_dim(r.beta_fast).floor().max(0.0);
                let hi = corr_dim(r.beta_slow).ceil().min(r.n_rot as f32 - 1.0);
                Self {
                    n_rot: r.n_rot,
                    base: r.compress_freq_base,
                    freq_scale: fs,
                    ext_factor: 1.0,
                    // llama.cpp dsv4_rope_attn_factor: cancels ggml's YaRN magnitude scaling
                    attn_factor: 1.0 / (1.0 + 0.1 * (1.0 / fs).ln()),
                    corr: [lo, hi],
                }
            }
        }
    }

    /// (cos, sin) for pair i at position p (ggml rope_yarn).
    pub fn cs(&self, p: usize, i: usize) -> (f32, f32) {
        let theta_scale = self.base.powf(-2.0 / self.n_rot as f32);
        let theta_extrap = p as f32 * theta_scale.powi(i as i32);
        let theta_interp = self.freq_scale * theta_extrap;
        let mut theta = theta_interp;
        let mut mscale = self.attn_factor;
        if self.ext_factor != 0.0 {
            let y =
                ((2 * i) as f32 / 2.0 - self.corr[0]) / (self.corr[1] - self.corr[0]).max(0.001);
            let ramp = 1.0 - y.clamp(0.0, 1.0);
            let mix = ramp * self.ext_factor;
            theta = theta_interp * (1.0 - mix) + theta_extrap * mix;
            mscale *= 1.0 + 0.1 * (1.0 / self.freq_scale).ln();
        }
        (theta.cos() * mscale, theta.sin() * mscale)
    }

    /// Rotate the last n_rot dims of `x` (adjacent pairs) at position p; `inverse` = ggml_rope_ext_back.
    pub fn apply(&self, x: &mut [f32], p: usize, inverse: bool) {
        let off = x.len() - self.n_rot;
        for i in 0..self.n_rot / 2 {
            let (c, s) = self.cs(p, i);
            let s = if inverse { -s } else { s };
            let (a, b) = (x[off + 2 * i], x[off + 2 * i + 1]);
            x[off + 2 * i] = a * c - b * s;
            x[off + 2 * i + 1] = a * s + b * c;
        }
    }
}

/// Compressed rows of a kv source over the prompt: (comp_k rows [n_comp][512] roped, index keys [n_comp][idx_dim]).
pub fn compress(
    hp: &Ds41Hparams,
    w: &AttnWeights,
    xs: &[Vec<f32>],
    ratio: usize,
    rope: &RopeTab,
) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let lat = hp.head_dim;
    let n_comp = xs.len() / ratio;
    let mut comp_k = Vec::with_capacity(n_comp);
    let mut ik = Vec::with_capacity(n_comp);
    for g in 0..n_comp {
        let grp = &xs[g * ratio..(g + 1) * ratio];
        let latent: Vec<f32> = if ratio == 1 {
            matvec(&w.comp_kv, &grp[0], lat)
        } else {
            let kvs: Vec<Vec<f32>> = grp.iter().map(|x| matvec(&w.comp_kv, x, lat)).collect();
            let sc: Vec<Vec<f32>> = grp.iter().map(|x| matvec(&w.comp_gate, x, lat)).collect();
            (0..lat)
                .map(|e| {
                    let m = sc.iter().map(|s| s[e]).fold(f32::NEG_INFINITY, f32::max);
                    let z: f32 = sc.iter().map(|s| (s[e] - m).exp()).sum();
                    (0..ratio)
                        .map(|j| kvs[j][e] * ((sc[j][e] - m).exp() / z))
                        .sum()
                })
                .collect()
        };
        let comp = rms(&latent, &w.comp_norm, hp.rms_eps);
        let mut k = rms(
            &matvec(&w.idx_k, &comp, hp.idx_dim),
            &w.idx_k_norm,
            hp.rms_eps,
        );
        rope.apply(&mut k, g * ratio, false);
        let mut c = comp;
        rope.apply(&mut c, g * ratio, false);
        comp_k.push(c);
        ik.push(k);
    }
    (comp_k, ik)
}

/// Indexer top-k per query: indices into the compressed rows (ascending), visible rows only.
pub fn indexer_topk(
    hp: &Ds41Hparams,
    w: &AttnWeights,
    xs: &[Vec<f32>],
    qr: &[Vec<f32>],
    ik: &[Vec<f32>],
    ratio: usize,
    rope: &RopeTab,
) -> Vec<Vec<usize>> {
    let (nh, dh) = (hp.idx_heads, hp.idx_dim);
    let scale = 1.0 / ((dh * nh) as f32).sqrt();
    (0..xs.len())
        .map(|t| {
            let mut iq = matvec(&w.idx_q_b, &qr[t], nh * dh);
            for h in 0..nh {
                rope.apply(&mut iq[h * dh..(h + 1) * dh], t, false);
            }
            let iw: Vec<f32> = matvec(&w.idx_proj, &xs[t], nh)
                .iter()
                .map(|v| v * scale)
                .collect();
            let vis = (t + 1) / ratio;
            let mut sc: Vec<(f32, usize)> = (0..vis.min(ik.len()))
                .map(|g| {
                    let s: f32 = (0..nh)
                        .map(|h| {
                            let d: f32 = iq[h * dh..(h + 1) * dh]
                                .iter()
                                .zip(&ik[g])
                                .map(|(a, b)| a * b)
                                .sum();
                            d.max(0.0) * iw[h]
                        })
                        .sum();
                    (s, g)
                })
                .collect();
            sc.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
            sc.truncate(hp.idx_topk);
            let mut v: Vec<usize> = sc.into_iter().map(|p| p.1).collect();
            v.sort_unstable();
            v
        })
        .collect()
}

/// Named intermediates of one attention block (per token, flattened), for comparison with llama.cpp dumps.
#[derive(Debug, Default, Clone)]
pub struct AttnTrace {
    pub qr_norm: Vec<Vec<f32>>,
    pub q: Vec<Vec<f32>>,
    pub kv: Vec<Vec<f32>>,
    pub attn: Vec<Vec<f32>>,
    pub attn_derope: Vec<Vec<f32>>,
    pub attn_wo_a: Vec<Vec<f32>>,
    pub attn_out: Vec<Vec<f32>>,
    pub topk: Vec<Vec<usize>>,
}

/// Shared compressed state handed from a source layer to its consumers.
#[derive(Debug, Default, Clone)]
pub struct CompState {
    pub comp_k: Vec<Vec<f32>>,
    pub ik: Vec<Vec<f32>>,
    pub topk: Vec<Vec<usize>>,
}

/// One attention block over the prompt. `kv_src` / `idx_src`: the state a consumer layer reads (from the source
/// layers, by `hp.kv_source_of` / `idx_source_of`); a source layer fills them.
#[allow(clippy::too_many_arguments)]
pub fn attention(
    hp: &Ds41Hparams,
    il: usize,
    w: &AttnWeights,
    xs: &[Vec<f32>],
    kv_state: &mut CompState,
    idx_state: &mut CompState,
) -> AttnTrace {
    let (nh, lat) = (hp.n_head, hp.head_dim);
    let kind = hp.attn_kind(il);
    let rope = RopeTab::for_layer(hp, kind);
    let nt = xs.len();
    let mut tr = AttnTrace::default();
    for (t, x) in xs.iter().enumerate() {
        let qr = rms(&matvec(&w.q_a, x, hp.q_lora), &w.q_a_norm, hp.rms_eps);
        let mut q = matvec(&w.q_b, &qr, nh * lat);
        for h in 0..nh {
            rope.apply(&mut q[h * lat..(h + 1) * lat], t, false);
        }
        let mut kv = rms(&matvec(&w.kv, x, lat), &w.kv_norm, hp.rms_eps);
        rope.apply(&mut kv, t, false);
        tr.qr_norm.push(qr);
        tr.q.push(q);
        tr.kv.push(kv);
    }
    if let AttnKind::Compressed { ratio } = kind {
        let r = ratio as usize;
        if hp.kv_source_of(il) == Some(il) {
            let (ck, ik) = compress(hp, w, xs, r, &rope);
            kv_state.comp_k = ck;
            kv_state.ik = ik;
        }
        if hp.idx_source_of(il) == Some(il) {
            idx_state.topk = indexer_topk(hp, w, xs, &tr.qr_norm, &kv_state.ik, r, &rope);
        }
        tr.topk = idx_state.topk.clone();
    }
    let scale = 1.0 / (lat as f32).sqrt();
    let og = hp.o_groups;
    let hpg = nh / og;
    for t in 0..nt {
        let lo = (t + 1).saturating_sub(hp.swa);
        let mut keys: Vec<&[f32]> = (lo..=t).map(|j| tr.kv[j].as_slice()).collect();
        if let AttnKind::Compressed { .. } = kind {
            for &g in &tr.topk[t] {
                keys.push(&kv_state.comp_k[g]);
            }
        }
        let mut o = vec![0f32; nh * lat];
        for h in 0..nh {
            let qh = &tr.q[t][h * lat..(h + 1) * lat];
            let logits: Vec<f32> = keys
                .iter()
                .map(|k| qh.iter().zip(k.iter()).map(|(a, b)| a * b).sum::<f32>() * scale)
                .collect();
            let m = logits.iter().cloned().fold(w.sinks[h], f32::max);
            let mut z = (w.sinks[h] - m).exp();
            let p: Vec<f32> = logits.iter().map(|l| (l - m).exp()).collect();
            z += p.iter().sum::<f32>();
            for (pk, k) in p.iter().zip(&keys) {
                for e in 0..lat {
                    o[h * lat + e] += pk / z * k[e];
                }
            }
        }
        tr.attn.push(o.clone());
        for h in 0..nh {
            rope.apply(&mut o[h * lat..(h + 1) * lat], t, true);
        }
        tr.attn_derope.push(o.clone());
        let gin = hpg * lat;
        let mut oa = Vec::with_capacity(og * hp.o_lora);
        for g in 0..og {
            let wg = &w.out_a[g * hp.o_lora * gin..(g + 1) * hp.o_lora * gin];
            oa.extend(matvec(wg, &o[g * gin..(g + 1) * gin], hp.o_lora));
        }
        tr.attn_out.push(matvec(&w.out_b, &oa, hp.n_embd));
        tr.attn_wo_a.push(oa);
    }
    tr
}
