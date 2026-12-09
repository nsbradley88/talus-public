//! DeepSeek V4.1 MoE block (talus#103 M3): CPU reference and the GPU plan of the routed + shared FFN.
//!
//! Block (llama.cpp deepseek41.cpp / build_moe_ffn order, the DeepSeek reference model.py semantics):
//!   `x` = RMSNorm(hc_ffn_pre) * ffn_norm (the caller's `ffn_norm` output, per token, n_embd);
//!   router: logits = gate_inp (F32 [384][n_embd]) x; probs = sqrt(softplus(logits)); top-6 on probs + exp_probs_b;
//!           w = probs[ids] / (sum + 1e-20) * 1.5 (refops::router_sqrtsoftplus);
//!   expert e: h = swiglu_clamp(gate_e x, up_e x, 10); y_e = down_e h; moe_out = sum_k w_k y_{e_k} (in slot order:
//!           ((y0 + y1) + y2) + ..., llama.cpp's chain of adds);
//!   shared: h = swiglu_clamp(gate_sh x, up_sh x, 10); sh = down_sh h (Q8_0 layers 0-26, Q5_K layers 27-39);
//!   ffn_out = moe_out + sh.
//! The reference here is f64 with exact (dequantized) weights and f32 activations: it is the "what the model means"
//! side of a parity check (refops style), not a copy of either engine's rounding.
//!
//! GPU plan (decode, T <= 8 tokens; `plan_decode`): talus_ds_router -> ds_mmvq_ids gate/up pair (q8_1 of x) ->
//! tkg_swiglu_clamp -> q8_1 of h per slot -> ds_mmvq_ids down (per-slot input) -> combine (w, slot order) + shared
//! expert (native mmvq Q8_0 / Q5_K) -> ffn_out. Prompt: the same router, tp_moe grouped products on MMQ rows.

use super::refops;

/// One expert's (or the shared expert's) dequantized weights, row-major: gate / up [n_ff][n_embd], down
/// [n_embd][n_ff].
#[derive(Clone, Debug)]
pub struct FfnWeights {
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub down: Vec<f32>,
    pub n_ff: usize,
}

/// Router weights of a layer: gate_inp F32 [n_exp][n_embd], exp_probs_b [n_exp].
#[derive(Clone, Debug)]
pub struct RouterWeights {
    pub gate_inp: Vec<f32>,
    pub bias: Vec<f32>,
    pub n_exp: usize,
}

/// Routing of one token: expert ids (descending biased score) and weights (normalised, scaled).
#[derive(Clone, Debug, PartialEq)]
pub struct Routing {
    pub ids: Vec<u32>,
    pub w: Vec<f32>,
    /// The router logits (f32 of the f64 dot), kept for parity reports.
    pub logits: Vec<f32>,
    /// Gap between the k-th and (k+1)-th biased score (tie sensitivity of this token).
    pub margin: f32,
}

pub const N_EXPERT_USED: usize = 6;
pub const W_SCALE: f32 = 1.5;
pub const SWIGLU_LIMIT: f32 = 10.0;

fn dot64(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum()
}

/// y = W x for row-major W [rows][x.len()] (f64 accumulation, f32 out).
pub fn matvec(w: &[f32], x: &[f32]) -> Vec<f32> {
    let n = x.len();
    w.chunks_exact(n).map(|r| dot64(r, x) as f32).collect()
}

/// Router of one token (refops::router_sqrtsoftplus on f64-accurate logits).
pub fn route(r: &RouterWeights, x: &[f32], k: usize) -> Routing {
    let logits = matvec(&r.gate_inp, x);
    let (ids, w) = refops::router_sqrtsoftplus(&logits, &r.bias, k, true, W_SCALE);
    // margin: k-th vs (k+1)-th biased score
    let mut sel: Vec<f32> = logits
        .iter()
        .zip(&r.bias)
        .map(|(&z, &b)| ((-z.abs()).exp().ln_1p() + z.max(0.0)).sqrt() + b)
        .collect();
    sel.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    let margin = if sel.len() > k {
        sel[k - 1] - sel[k]
    } else {
        f32::INFINITY
    };
    Routing {
        ids,
        w,
        logits,
        margin,
    }
}

/// One SwiGLU FFN (expert or shared) on x: down(swiglu_clamp(gate x, up x, limit)).
pub fn ffn(f: &FfnWeights, x: &[f32], limit: f32) -> Vec<f32> {
    let g = matvec(&f.gate, x);
    let u = matvec(&f.up, x);
    let mut h = vec![0f32; f.n_ff];
    refops::swiglu_clamp(&g, &u, limit, &mut h);
    matvec(&f.down, &h)
}

/// The MoE block output for one token. `expert(e)` supplies expert e's weights (dequantized); `shared` the shared
/// expert. Returns (routing, moe_out, shared_out, ffn_out).
pub fn moe_block<'a>(
    r: &RouterWeights,
    expert: &mut dyn FnMut(u32) -> &'a FfnWeights,
    shared: &FfnWeights,
    x: &[f32],
) -> (Routing, Vec<f32>, Vec<f32>, Vec<f32>) {
    let rt = route(r, x, N_EXPERT_USED);
    let d = x.len();
    let mut moe = vec![0f32; d];
    for (slot, (&e, &w)) in rt.ids.iter().zip(&rt.w).enumerate() {
        let y = ffn(expert(e), x, SWIGLU_LIMIT);
        for i in 0..d {
            let v = y[i] * w;
            moe[i] = if slot == 0 { v } else { moe[i] + v };
        }
    }
    let sh = ffn(shared, x, SWIGLU_LIMIT);
    let out = moe.iter().zip(&sh).map(|(a, b)| a + b).collect();
    (rt, moe, sh, out)
}

/// Decode launch plan of the GPU MoE block for one layer (host side; what the engine issues per step). Kept as data
/// so the parity harness and the engine share one description.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Step {
    /// talus_ds_router: logits, top-6 ids / weights (F32 gate_inp, bias), T tokens
    Router,
    /// q8_1 of x (tk_quantize_q8_1), one column per token
    QuantX,
    /// ds_mmvq_ids gate + up as one pair launch (blockIdx.z), per-token input
    ExpertGateUp { ggml_type: u32 },
    /// tkg_swiglu_clamp over T x 6 x n_ff, then q8_1 per slot
    SwigluQuant,
    /// ds_mmvq_ids down, per-slot input (x_per_id); `ver` from the uploaded tensor's layout (upload::ids_ver: 5 on
    /// the R4 IQ1_S layout the loader writes, else -1 = kernel default)
    ExpertDown { ggml_type: u32, ver: i32 },
    /// shared expert gate/up/down (talus_ds_dense_mmvq: llama.cpp b11972 order, bitwise for Q8_0 and Q5_K), clamp 10
    Shared { ggml_type: u32 },
    /// ffn_out = sum_k w_k y_k (slot order) + shared
    Combine,
}

/// `n_embd` / `n_ff` fix the down tensor's layout (upload::expert_layout).
pub fn plan_decode(
    gu_type: u32,
    down_type: u32,
    shared_type: u32,
    n_embd: usize,
    n_ff: usize,
) -> Vec<Step> {
    let down_layout =
        super::upload::expert_layout(super::weights::Role::ExpDown, down_type, n_embd, n_ff);
    vec![
        Step::Router,
        Step::QuantX,
        Step::ExpertGateUp { ggml_type: gu_type },
        Step::SwigluQuant,
        Step::ExpertDown {
            ggml_type: down_type,
            ver: super::upload::ids_ver(down_layout),
        },
        Step::Shared {
            ggml_type: shared_type,
        },
        Step::Combine,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    }

    fn rand_ffn(n_embd: usize, n_ff: usize, seed: &mut u64) -> FfnWeights {
        let mut v = |n: usize| (0..n).map(|_| lcg(seed) * 0.2).collect::<Vec<_>>();
        FfnWeights {
            gate: v(n_ff * n_embd),
            up: v(n_ff * n_embd),
            down: v(n_embd * n_ff),
            n_ff,
        }
    }

    #[test]
    fn router_picks_by_biased_score_and_weighs_by_raw() {
        let n_embd = 8;
        let mut gate_inp = vec![0f32; 10 * n_embd];
        // logits = expert index (x = e_0); expert 9 is best raw, but a -10 bias drops it
        for e in 0..10 {
            gate_inp[e * n_embd] = e as f32;
        }
        let mut bias = vec![0f32; 10];
        bias[9] = -10.0;
        let r = RouterWeights {
            gate_inp,
            bias,
            n_exp: 10,
        };
        let mut x = vec![0f32; n_embd];
        x[0] = 1.0;
        let rt = route(&r, &x, 6);
        assert_eq!(rt.ids, vec![8, 7, 6, 5, 4, 3]);
        let s: f32 = rt.w.iter().sum();
        assert!((s - W_SCALE).abs() < 1e-5, "weights sum to the scale: {s}");
        assert!(rt.margin > 0.0);
    }

    #[test]
    fn moe_block_is_router_weighted_sum_plus_shared() {
        let (n_embd, n_ff, n_exp) = (16, 8, 12);
        let mut seed = 7u64;
        let experts: Vec<FfnWeights> = (0..n_exp)
            .map(|_| rand_ffn(n_embd, n_ff, &mut seed))
            .collect();
        let shared = rand_ffn(n_embd, n_ff, &mut seed);
        let r = RouterWeights {
            gate_inp: (0..n_exp * n_embd).map(|_| lcg(&mut seed)).collect(),
            bias: (0..n_exp).map(|_| lcg(&mut seed) * 0.1).collect(),
            n_exp,
        };
        let x: Vec<f32> = (0..n_embd).map(|_| lcg(&mut seed) * 4.0).collect();
        let (rt, moe, sh, out) = moe_block(&r, &mut |e| &experts[e as usize], &shared, &x);
        assert_eq!(rt.ids.len(), 6);
        // independent recomputation
        for i in 0..n_embd {
            let mut a = 0f64;
            for (&e, &w) in rt.ids.iter().zip(&rt.w) {
                a += ffn(&experts[e as usize], &x, SWIGLU_LIMIT)[i] as f64 * w as f64;
            }
            assert!((moe[i] as f64 - a).abs() < 1e-5, "moe {i}");
            assert!((out[i] - (moe[i] + sh[i])).abs() == 0.0);
        }
    }

    #[test]
    fn swiglu_clamp_limits_both_inputs() {
        let f = FfnWeights {
            gate: vec![100.0],
            up: vec![-100.0],
            down: vec![1.0],
            n_ff: 1,
        };
        let y = ffn(&f, &[1.0], SWIGLU_LIMIT);
        let silu10 = 10.0 / (1.0 + (-10.0f32).exp());
        assert!((y[0] - silu10 * -10.0).abs() < 1e-4, "{}", y[0]);
    }

    #[test]
    fn decode_plan_orders_router_first_and_combine_last() {
        let p = plan_decode(19, 16, 8, 4096, 2048);
        assert_eq!(p.first(), Some(&Step::Router));
        assert_eq!(p.last(), Some(&Step::Combine));
        assert!(p.contains(&Step::ExpertDown {
            ggml_type: 16,
            ver: -1
        }));
        let p = plan_decode(19, 19, 8, 4096, 2048);
        assert!(
            p.contains(&Step::ExpertDown {
                ggml_type: 19,
                ver: 5
            }),
            "IQ1_S down runs variant 5 on R4"
        );
    }
}
