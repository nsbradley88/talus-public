//! Our own preprocessing, written from the algorithm (not from mtmd's code):
//!
//! * Grid: the Qwen-VL "smart resize" rule. Round each side to a multiple of 32, then, if the area is outside
//!   [8, cap] tokens, rescale both sides by sqrt(area ratio), flooring when shrinking and ceiling when growing.
//!   Arithmetic in f32, as the reference does, since the grid must match exactly.
//! * Resampling: separable convolution with the Keys cubic (a = -0.5). When shrinking, the kernel is widened
//!   by the scale factor (antialiasing). Each output sample's taps are normalised to sum to 1 and quantised
//!   to 22-bit fixed point (round half away from zero). Accumulation is an integer sum seeded with one half,
//!   then an arithmetic shift and a clamp to 0..255. This is the scheme Pillow introduced. Horizontal pass first.
//! * Fit: letterbox (scale to fit, ceil, centre on black), or a direct stretch to the grid.
//!
//! Integer sums are exact, so the only freedom left is how the f64 tap weights are formed; gate P checks
//! that they round to the same fixed-point values as mtmd's.
use crate::Mode;

const FRAC: u32 = 22;
const ONE: f64 = (1u64 << FRAC) as f64;

/// Grid size in pixels (multiples of 32) for a `w x h` picture under a `cap`-token budget.
pub fn grid(w: i32, h: i32, cap: i64, mode: Mode) -> (i32, i32) {
    const UNIT: i32 = 32;
    if w <= 0 || h <= 0 {
        return (0, 0);
    }
    let unit = UNIT as f32;
    let snap = |v: f32| -> i32 {
        let q = v / unit;
        let q = if mode == Mode::Direct {
            q.round_ties_even()
        } else {
            q.round()
        };
        UNIT.max(q as i32 * UNIT)
    };
    let (wf, hf) = (w as f32, h as f32);
    let (mut gw, mut gh) = (snap(wf), snap(hf));
    let tok = (UNIT * UNIT) as i64;
    let (lo, hi) = ((8 * tok) as i32, (cap * tok) as i32);
    if gw * gh > hi {
        let r = (hf * wf / hi as f32).sqrt();
        gw = UNIT.max((wf / r / unit).floor() as i32 * UNIT);
        gh = UNIT.max((hf / r / unit).floor() as i32 * UNIT);
    } else if gw * gh < lo {
        let r = (lo as f32 / (hf * wf)).sqrt();
        gw = (wf * r / unit).ceil() as i32 * UNIT;
        gh = (hf * r / unit).ceil() as i32 * UNIT;
    }
    (gw, gh)
}

fn keys(t: f64) -> f64 {
    const A: f64 = -0.5;
    let t = t.abs();
    if t < 1.0 {
        ((A + 2.0) * t - (A + 3.0)) * t * t + 1.0
    } else if t < 2.0 {
        (((t - 5.0) * t + 8.0) * t - 4.0) * A
    } else {
        0.0
    }
}

/// Fixed-point taps for one axis: output `o` reads inputs `first[o] .. first[o] + count[o]`.
struct Taps {
    first: Vec<usize>,
    count: Vec<usize>,
    weight: Vec<i32>, // `stride` per output, zero-padded
    stride: usize,
}

impl Taps {
    fn plan(n_in: usize, n_out: usize) -> Self {
        let step = n_in as f64 / n_out as f64;
        let widen = step.max(1.0);
        let reach = 2.0 * widen;
        let stride = 2 * reach.ceil() as usize + 1;
        let mut t = Taps {
            first: Vec::with_capacity(n_out),
            count: Vec::with_capacity(n_out),
            weight: vec![0; n_out * stride],
            stride,
        };
        let mut raw = vec![0f64; stride];
        for o in 0..n_out {
            let c = (o as f64 + 0.5) * step;
            let lo = ((c - reach + 0.5) as i64).max(0) as usize;
            let hi = ((c + reach + 0.5) as i64).min(n_in as i64) as usize;
            let n = hi - lo;
            let mut sum = 0.0;
            for (j, r) in raw[..n].iter_mut().enumerate() {
                *r = keys(((lo + j) as f64 - c + 0.5) / widen);
                sum += *r;
            }
            let row = &mut t.weight[o * stride..o * stride + n];
            for (q, &r) in row.iter_mut().zip(&raw[..n]) {
                let v = if sum != 0.0 { r / sum } else { r };
                *q = (v * ONE + 0.5f64.copysign(v)) as i32;
            }
            t.first.push(lo);
            t.count.push(n);
        }
        t
    }
}

/// Horizontal pass: each row of `w` pixels becomes `n_out` pixels.
fn pass_x(src: &[u8], w: usize, h: usize, n_out: usize) -> Vec<u8> {
    let taps = Taps::plan(w, n_out);
    let mut dst = vec![0u8; n_out * h * 3];
    let seed = 1i32 << (FRAC - 1);
    for (line, out) in src.chunks_exact(w * 3).zip(dst.chunks_exact_mut(n_out * 3)) {
        for (o, px) in out.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let (f, n) = (taps.first[o], taps.count[o]);
            let k = &taps.weight[o * taps.stride..o * taps.stride + n];
            let mut acc = [seed; 3];
            for (p, &kw) in line[f * 3..(f + n) * 3].as_chunks::<3>().0.iter().zip(k) {
                for c in 0..3 {
                    acc[c] = acc[c].wrapping_add(i32::from(p[c]).wrapping_mul(kw));
                }
            }
            for c in 0..3 {
                px[c] = (acc[c] >> FRAC).clamp(0, 255) as u8;
            }
        }
    }
    dst
}

/// Vertical pass: output row `o` is a weighted sum of whole input rows (row-major, cache friendly).
fn pass_y(src: &[u8], w: usize, h: usize, n_out: usize) -> Vec<u8> {
    let taps = Taps::plan(h, n_out);
    let row = w * 3;
    let mut dst = vec![0u8; row * n_out];
    let mut acc = vec![0i32; row];
    for (o, out) in dst.chunks_exact_mut(row).enumerate() {
        let (f, n) = (taps.first[o], taps.count[o]);
        acc.fill(1i32 << (FRAC - 1));
        for (j, &kw) in taps.weight[o * taps.stride..o * taps.stride + n]
            .iter()
            .enumerate()
        {
            for (a, &p) in acc.iter_mut().zip(&src[(f + j) * row..(f + j + 1) * row]) {
                *a = a.wrapping_add(i32::from(p).wrapping_mul(kw));
            }
        }
        for (d, &a) in out.iter_mut().zip(&acc) {
            *d = (a >> FRAC).clamp(0, 255) as u8;
        }
    }
    dst
}

/// Bicubic resize of RGB u8 `w x h` to `tw x th` (horizontal pass, then vertical).
pub fn resize(src: &[u8], w: i32, h: i32, tw: i32, th: i32) -> Vec<u8> {
    let (w, h, tw, th) = (w as usize, h as usize, tw as usize, th as usize);
    let across = if tw != w {
        Some(pass_x(src, w, h, tw))
    } else {
        None
    };
    let mid: &[u8] = across.as_deref().unwrap_or(src);
    if th != h {
        pass_y(mid, tw, h, th)
    } else {
        mid.to_vec()
    }
}

/// Picture fitted to a `gw x gh` grid.
pub fn fit(src: &[u8], w: i32, h: i32, gw: i32, gh: i32, mode: Mode) -> Vec<u8> {
    if (w, h) == (gw, gh) {
        return src.to_vec();
    }
    if mode == Mode::Direct {
        return resize(src, w, h, gw, gh);
    }
    let s = (gw as f32 / w as f32).min(gh as f32 / h as f32);
    let iw = ((w as f32 * s).ceil() as i32).min(gw);
    let ih = ((h as f32 * s).ceil() as i32).min(gh);
    let pic = resize(src, w, h, iw, ih);
    let mut canvas = vec![0u8; (gw * gh * 3) as usize];
    let (x0, y0) = (((gw - iw) / 2) as usize, ((gh - ih) / 2) as usize);
    let row = iw as usize * 3;
    for (y, line) in pic.chunks_exact(row).enumerate() {
        let d = ((y + y0) * gw as usize + x0) * 3;
        canvas[d..d + row].copy_from_slice(line);
    }
    canvas
}

/// Decoded RGB to (normalised f32 pixels, grid width, grid height in 16-pixel patches).
pub fn preprocess(rgb: &[u8], w: i32, h: i32, cap: i64, mode: Mode) -> (Vec<f32>, i32, i32) {
    let (gw, gh) = grid(w, h, cap, mode);
    let px = fit(rgb, w, h, gw, gh, mode);
    (crate::normalize(&px), gw / 16, gh / 16)
}
