//! CPU dequantization of the dense DS41 types to f32 (for the M2 CPU references): F32, F16, BF16, Q8_0, Q5_K, Q6_K.
//! Written from the GGUF block formats (256-value super-blocks for the k-quants); the experts' i-quants are not
//! needed by the attention references.

use talus_core_api::QuantType;

fn h(b: &[u8], i: usize) -> f32 {
    half(u16::from_le_bytes([b[i], b[i + 1]]))
}

/// IEEE binary16 -> f32.
pub fn half(x: u16) -> f32 {
    let s = if x & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let e = ((x >> 10) & 0x1f) as i32;
    let m = (x & 0x3ff) as f32;
    match e {
        0 => s * m * 2f32.powi(-24),
        31 => {
            if m == 0.0 {
                s * f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => s * (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    }
}

/// Q6_K super-block (210 B): 128 B low nibbles, 64 B high 2-bit pairs, 16 i8 scales (one per 16 values), f16 d.
/// Value v (0..256) of a block: half = v / 128, within the half j = v % 128, lane l = j % 32, quarter k = j / 32;
/// 4-bit low = nibble (k / 2) of ql[half*64 + (k % 2)*32 + l], 2-bit high = bits 2k..2k+1 of qh[half*32 + l];
/// q = low | high << 4, minus 32; scale index = half*8 + k*2 + l/16.
fn q6_k(b: &[u8], out: &mut [f32]) {
    let d = h(b, 208);
    for v in 0..256 {
        let (half, j) = (v / 128, v % 128);
        let (k, l) = (j / 32, j % 32);
        let lo_byte = b[half * 64 + (k % 2) * 32 + l];
        let lo = if k / 2 == 0 {
            lo_byte & 0xf
        } else {
            lo_byte >> 4
        };
        let hi = (b[128 + half * 32 + l] >> (2 * k)) & 3;
        let q = (lo | (hi << 4)) as i32 - 32;
        let sc = b[192 + half * 8 + k * 2 + l / 16] as i8;
        out[v] = d * sc as f32 * q as f32;
    }
}

/// 6-bit scale and min `j` (0..8) of a Q4_K/Q5_K block's 12-byte packed table.
fn k4_scale_min(s: &[u8], j: usize) -> (f32, f32) {
    if j < 4 {
        ((s[j] & 63) as f32, (s[j + 4] & 63) as f32)
    } else {
        (
            ((s[j + 4] & 0xf) | ((s[j - 4] >> 6) << 4)) as f32,
            ((s[j + 4] >> 4) | ((s[j] >> 6) << 4)) as f32,
        )
    }
}

/// Q5_K super-block (176 B): f16 d, f16 dmin, 12 B scales/mins, 32 B high bits, 128 B low nibbles. 8 sub-blocks of
/// 32: sub-block p uses nibble (p % 2) of qs[(p/2)*32 + l] and bit p of qh[l].
fn q5_k(b: &[u8], out: &mut [f32]) {
    let (d, dmin) = (h(b, 0), h(b, 2));
    let sc = &b[4..16];
    let qh = &b[16..48];
    let qs = &b[48..176];
    for p in 0..8 {
        let (s, m) = k4_scale_min(sc, p);
        for l in 0..32 {
            let byte = qs[(p / 2) * 32 + l];
            let lo = if p % 2 == 0 { byte & 0xf } else { byte >> 4 };
            let hi = (qh[l] >> p) & 1;
            out[p * 32 + l] = d * s * (lo as f32 + 16.0 * hi as f32) - dmin * m;
        }
    }
}

/// Dequantize `n` values of `ty` from `src` (whole blocks).
pub fn dequant(ty: QuantType, src: &[u8], n: usize) -> Vec<f32> {
    let mut o = vec![0f32; n];
    match ty {
        QuantType::F32 => {
            for (i, v) in o.iter_mut().enumerate() {
                *v = f32::from_le_bytes(src[4 * i..4 * i + 4].try_into().unwrap());
            }
        }
        QuantType::F16 => {
            for (i, v) in o.iter_mut().enumerate() {
                *v = h(src, 2 * i);
            }
        }
        QuantType::BF16 => {
            for (i, v) in o.iter_mut().enumerate() {
                *v =
                    f32::from_bits((u16::from_le_bytes([src[2 * i], src[2 * i + 1]]) as u32) << 16);
            }
        }
        QuantType::Q8_0 => {
            for blk in 0..n / 32 {
                let b = &src[blk * 34..blk * 34 + 34];
                let d = h(b, 0);
                for l in 0..32 {
                    o[blk * 32 + l] = d * (b[2 + l] as i8) as f32;
                }
            }
        }
        QuantType::Q6_K => {
            for blk in 0..n / 256 {
                q6_k(
                    &src[blk * 210..blk * 210 + 210],
                    &mut o[blk * 256..blk * 256 + 256],
                );
            }
        }
        QuantType::Q5_K => {
            for blk in 0..n / 256 {
                q5_k(
                    &src[blk * 176..blk * 176 + 176],
                    &mut o[blk * 256..blk * 256 + 256],
                );
            }
        }
        t => panic!("dequant: {} not supported by the CPU reference", t.name()),
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_values() {
        assert_eq!(half(0x3c00), 1.0);
        assert_eq!(half(0xc000), -2.0);
        assert_eq!(half(0x0001), 2f32.powi(-24));
        assert_eq!(half(0x7bff), 65504.0);
    }

    #[test]
    fn q6k_layout() {
        // d = 1, all scales 1, ql/qh chosen so value v encodes (v % 64) - 32
        let mut b = vec![0u8; 210];
        b[208..210].copy_from_slice(&0x3c00u16.to_le_bytes());
        for s in 0..16 {
            b[192 + s] = 1;
        }
        for v in 0..256usize {
            let q = (v % 64) as u8;
            let (half, j) = (v / 128, v % 128);
            let (k, l) = (j / 32, j % 32);
            let idx = half * 64 + (k % 2) * 32 + l;
            if k / 2 == 0 {
                b[idx] |= q & 0xf;
            } else {
                b[idx] |= (q & 0xf) << 4;
            }
            b[128 + half * 32 + l] |= (q >> 4) << (2 * k);
        }
        let o = dequant(QuantType::Q6_K, &b, 256);
        for v in 0..256 {
            assert_eq!(o[v], (v % 64) as f32 - 32.0, "v {v}");
        }
    }

    #[test]
    fn q5k_layout() {
        let mut b = vec![0u8; 176];
        b[0..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // d 1
        b[2..4].copy_from_slice(&0x3c00u16.to_le_bytes()); // dmin 1
                                                           // scales 1, mins 0 for all 8 sub-blocks
        for j in 0..4 {
            b[4 + j] = 1;
        }
        for j in 4..8 {
            b[4 + j + 4] = 1;
        }
        for p in 0..8 {
            for l in 0..32 {
                let q = ((p * 32 + l) % 32) as u8; // 0..31
                let i = 48 + (p / 2) * 32 + l;
                if p % 2 == 0 {
                    b[i] |= q & 0xf;
                } else {
                    b[i] |= (q & 0xf) << 4;
                }
                b[16 + l] |= ((q >> 4) & 1) << p;
            }
        }
        let o = dequant(QuantType::Q5_K, &b, 256);
        for v in 0..256 {
            assert_eq!(o[v], (v % 32) as f32, "v {v}");
        }
    }
}
