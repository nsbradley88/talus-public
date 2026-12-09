//! CPU single-op references for DeepSeek V4.1 (M2 parity scaffolding; f32/f64, slow, exact to the formulas).
//!
//! Written from the published DeepSeek V4.1 reference model (inference/model.py + kernel.py in the MIT
//! deepseek-ai/DeepSeek-V4.1-Flash-1017 repo): RMSNorm, the mHC mix split + Sinkhorn, hc_pre / hc_post, the
//! sqrt-softplus router, the clamped SwiGLU, YaRN rope (adjacent pairs, forward and inverse) and the Engram gate.
//! Each op is a plain function over slices so a GPU kernel's output can be compared element-wise against it on the
//! same inputs (`dump` writes/reads the f32 tensors the harness exchanges). See docs/ds41/M2-PARITY-PLAN.md.

use std::fs;
use std::io::Write;
use std::path::Path;

/// `x * rsqrt(mean(x^2) + eps) * w` (f32 accumulate in f64 for the mean).
pub fn rms_norm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let ms = x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / x.len() as f64;
    let r = 1.0 / (ms as f32 + eps).sqrt();
    for i in 0..x.len() {
        out[i] = w[i] * (x[i] * r);
    }
}

/// The three mHC coefficient sets of one token.
#[derive(Debug, Clone, PartialEq)]
pub struct HcMix {
    pub pre: Vec<f32>,
    pub post: Vec<f32>,
    /// hc x hc, row-major `comb[j * hc + k]` (row j = output copy... as in the reference: comb[j, k]).
    pub comb: Vec<f32>,
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// mixes = (hc_fn @ flat(x)) * rsqrt(mean(flat(x)^2) + norm_eps), flat(x) = the hc copies of the token
/// concatenated (hc * d). `hc_fn` is GGUF [hc*d, mix] (ne0 = hc*d): row m is `hc_fn[m*hc*d ..]`.
pub fn hc_mixes(x_hc: &[f32], hc_fn: &[f32], mix: usize, norm_eps: f32) -> Vec<f32> {
    let n = x_hc.len();
    let ms = x_hc.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / n as f64;
    let r = 1.0 / (ms as f32 + norm_eps).sqrt();
    (0..mix)
        .map(|m| {
            let row = &hc_fn[m * n..(m + 1) * n];
            let dot: f64 = row
                .iter()
                .zip(x_hc)
                .map(|(&a, &b)| a as f64 * b as f64)
                .sum();
            dot as f32 * r
        })
        .collect()
}

/// Split `mixes` (len (2+hc)*hc) into pre (sigmoid + eps), post (2 * sigmoid) and comb (row softmax + eps, then
/// `iters` alternating column / row normalisations, column first, as the reference kernel).
pub fn hc_split_sinkhorn(
    mixes: &[f32],
    scale: &[f32; 3],
    base: &[f32],
    hc: usize,
    iters: usize,
    eps: f32,
) -> HcMix {
    let pre = (0..hc)
        .map(|j| sigmoid(mixes[j] * scale[0] + base[j]) + eps)
        .collect();
    let post = (0..hc)
        .map(|j| 2.0 * sigmoid(mixes[j + hc] * scale[1] + base[j + hc]))
        .collect();
    let mut c = vec![0f32; hc * hc];
    for j in 0..hc {
        for k in 0..hc {
            let i = j * hc + k + 2 * hc;
            c[j * hc + k] = mixes[i] * scale[2] + base[i];
        }
    }
    for j in 0..hc {
        let row = &mut c[j * hc..(j + 1) * hc];
        let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut s = 0.0;
        for v in row.iter_mut() {
            *v = (*v - mx).exp();
            s += *v;
        }
        for v in row.iter_mut() {
            *v = *v / s + eps;
        }
    }
    let col_norm = |c: &mut [f32]| {
        for k in 0..hc {
            let s: f32 = (0..hc).map(|j| c[j * hc + k]).sum();
            for j in 0..hc {
                c[j * hc + k] /= s + eps;
            }
        }
    };
    let row_norm = |c: &mut [f32]| {
        for j in 0..hc {
            let s: f32 = c[j * hc..(j + 1) * hc].iter().sum();
            for v in &mut c[j * hc..(j + 1) * hc] {
                *v /= s + eps;
            }
        }
    };
    col_norm(&mut c);
    for _ in 1..iters {
        row_norm(&mut c);
        col_norm(&mut c);
    }
    HcMix { pre, post, comb: c }
}

/// Collapse the hc copies (`x_hc[c*d ..]`) with weights `pre`: out = sum_c pre[c] * x_c.
pub fn hc_pre(x_hc: &[f32], pre: &[f32], d: usize) -> Vec<f32> {
    let mut out = vec![0f32; d];
    for (c, &w) in pre.iter().enumerate() {
        for i in 0..d {
            out[i] += w * x_hc[c * d + i];
        }
    }
    out
}

/// Expand back: out_k = post[k] * x + sum_j comb[j, k] * residual_j.
pub fn hc_post(x: &[f32], residual_hc: &[f32], post: &[f32], comb: &[f32], hc: usize) -> Vec<f32> {
    let d = x.len();
    let mut out = vec![0f32; hc * d];
    for k in 0..hc {
        for i in 0..d {
            let mut v = post[k] * x[i];
            for j in 0..hc {
                v += comb[j * hc + k] * residual_hc[j * d + i];
            }
            out[k * d + i] = v;
        }
    }
    out
}

/// sqrt(softplus(logit)) scores; top-k on score + bias (bias picks experts, not their weights); weights = the
/// unbiased scores of the chosen experts, normalised to sum 1 (+1e-20) when `norm`, times `scale`.
/// Returns (expert ids in descending biased score, weights). Ties break to the lower id.
pub fn router_sqrtsoftplus(
    logits: &[f32],
    bias: &[f32],
    k: usize,
    norm: bool,
    scale: f32,
) -> (Vec<u32>, Vec<f32>) {
    let score: Vec<f32> = logits
        .iter()
        .map(|&z| {
            // softplus without overflow: log1p(exp(-|z|)) + max(z, 0)
            let sp = (-z.abs()).exp().ln_1p() + z.max(0.0);
            sp.sqrt()
        })
        .collect();
    let mut idx: Vec<u32> = (0..logits.len() as u32).collect();
    idx.sort_by(|&a, &b| {
        let sa = score[a as usize] + bias[a as usize];
        let sb = score[b as usize] + bias[b as usize];
        sb.partial_cmp(&sa)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    idx.truncate(k);
    let mut w: Vec<f32> = idx.iter().map(|&i| score[i as usize]).collect();
    if norm && k > 1 {
        let s: f32 = w.iter().sum::<f32>() + 1e-20;
        for v in &mut w {
            *v /= s;
        }
    }
    for v in &mut w {
        *v *= scale;
    }
    (idx, w)
}

/// SwiGLU with the training clamps: up clamped to [-limit, limit], gate to (-inf, limit]; silu(gate) * up.
pub fn swiglu_clamp(gate: &[f32], up: &[f32], limit: f32, out: &mut [f32]) {
    for i in 0..gate.len() {
        let (g, u) = if limit > 0.0 {
            (gate[i].min(limit), up[i].clamp(-limit, limit))
        } else {
            (gate[i], up[i])
        };
        out[i] = g / (1.0 + (-g).exp()) * u;
    }
}

/// Rope frequencies (n_rot / 2) with YaRN when `orig_ctx > 0`: dims whose wavelength fits the training context
/// keep their frequency, those far beyond are divided by `factor`, a linear ramp between beta_fast and beta_slow.
pub fn yarn_freqs(
    n_rot: usize,
    base: f32,
    orig_ctx: usize,
    factor: f32,
    beta_fast: f32,
    beta_slow: f32,
) -> Vec<f32> {
    let dim = n_rot as f64;
    let base = base as f64;
    let mut f: Vec<f64> = (0..n_rot / 2)
        .map(|i| 1.0 / base.powf((2 * i) as f64 / dim))
        .collect();
    if orig_ctx > 0 {
        let corr = |rot: f64| {
            dim * ((orig_ctx as f64) / (rot * 2.0 * std::f64::consts::PI)).ln() / (2.0 * base.ln())
        };
        let low = corr(beta_fast as f64).floor().max(0.0);
        let high = corr(beta_slow as f64).ceil().min(dim - 1.0);
        let span = (high - low).max(1e-3);
        for (i, v) in f.iter_mut().enumerate() {
            // the reference computes the ramp in f32: ((i - low) / span).clamp(0, 1)
            let ramp = (((i as f64 - low) / span) as f32).clamp(0.0, 1.0) as f64;
            let smooth = 1.0 - ramp;
            *v = *v / factor as f64 * (1.0 - smooth) + *v * smooth;
        }
    }
    f.into_iter().map(|v| v as f32).collect()
}

/// Rotate adjacent pairs (x[2i], x[2i+1]) by angle pos * freqs[i]; `inverse` rotates by -angle (removes the
/// query's rotation from the attention output).
pub fn rope_pairs(x: &mut [f32], pos: usize, freqs: &[f32], inverse: bool) {
    for (i, &fr) in freqs.iter().enumerate() {
        let a = pos as f32 * fr;
        let (s, c) = if inverse {
            (-a.sin(), a.cos())
        } else {
            (a.sin(), a.cos())
        };
        let (x0, x1) = (x[2 * i], x[2 * i + 1]);
        x[2 * i] = x0 * c - x1 * s;
        x[2 * i + 1] = x0 * s + x1 * c;
    }
}

/// Engram write for one token: per hc copy c, gate_c = sigmoid(signed_sqrt(dot)) with
/// dot = sum(h_c * w_c * key_c) times rsqrt(mean h_c^2 + eps) times rsqrt(mean key_c^2 + eps) / sqrt(d);
/// then h_c += gate_c * value.
/// `w` = q_weight * k_weight per copy (hc x d); `key` hc x d; `value` d.
pub fn engram_gate(
    h_hc: &mut [f32],
    w: &[f32],
    key: &[f32],
    value: &[f32],
    hc: usize,
    eps: f32,
    clamp: f32,
) -> Vec<f32> {
    let d = value.len();
    let mut gates = Vec::with_capacity(hc);
    for c in 0..hc {
        let h = &h_hc[c * d..(c + 1) * d];
        let k = &key[c * d..(c + 1) * d];
        let ms = |v: &[f32]| v.iter().map(|&x| x as f64 * x as f64).sum::<f64>() / d as f64;
        let rstd = 1.0 / (ms(h) as f32 + eps).sqrt() * (1.0 / (ms(k) as f32 + eps).sqrt());
        let dot: f64 = (0..d)
            .map(|i| h[i] as f64 * w[c * d + i] as f64 * k[i] as f64)
            .sum();
        let dot = dot as f32 * rstd / (d as f32).sqrt();
        let g = sigmoid(dot.abs().max(clamp).sqrt().copysign(dot));
        gates.push(g);
        for i in 0..d {
            h_hc[c * d + i] += g * value[i];
        }
    }
    gates
}

/// Dump exchange: `<dir>/<name>.f32` raw little-endian + `<dir>/<name>.json` {"shape": [...], "dtype": "f32"}.
pub mod dump {
    use super::*;

    pub fn write(dir: &Path, name: &str, shape: &[usize], data: &[f32]) -> std::io::Result<()> {
        assert_eq!(
            shape.iter().product::<usize>(),
            data.len(),
            "{name}: shape/data mismatch"
        );
        fs::create_dir_all(dir)?;
        let mut f = fs::File::create(dir.join(format!("{name}.f32")))?;
        let mut b = Vec::with_capacity(data.len() * 4);
        for v in data {
            b.extend_from_slice(&v.to_le_bytes());
        }
        f.write_all(&b)?;
        let dims = shape
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        fs::write(
            dir.join(format!("{name}.json")),
            format!("{{\"shape\": [{dims}], \"dtype\": \"f32\"}}\n"),
        )
    }

    pub fn read(dir: &Path, name: &str) -> std::io::Result<(Vec<usize>, Vec<f32>)> {
        let meta = fs::read_to_string(dir.join(format!("{name}.json")))?;
        let inner = meta
            .split_once('[')
            .and_then(|(_, r)| r.split_once(']'))
            .map(|(s, _)| s)
            .unwrap_or("");
        let shape: Vec<usize> = inner
            .split(',')
            .filter_map(|s| s.trim().parse().ok())
            .collect();
        let raw = fs::read(dir.join(format!("{name}.f32")))?;
        let data: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        if shape.iter().product::<usize>() != data.len() {
            return Err(std::io::Error::other(format!(
                "{name}: shape {shape:?} vs {} values",
                data.len()
            )));
        }
        Ok((shape, data))
    }

    /// Max |a - b| and the max relative error (|a-b| / max(|b|, floor)).
    pub fn compare(a: &[f32], b: &[f32], floor: f32) -> (f32, f32) {
        let mut abs = 0f32;
        let mut rel = 0f32;
        for (&x, &y) in a.iter().zip(b) {
            let d = (x - y).abs();
            abs = abs.max(d);
            rel = rel.max(d / y.abs().max(floor));
        }
        (abs, rel)
    }
}
