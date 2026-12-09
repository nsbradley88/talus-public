//! Routed-expert upload with the device layout each ids GEMV variant wants (talus#103 M3, ds-iq1s Tune 2).
//!
//! IQ1_S `ffn_down_exps` goes to the device in the R4 layout (`talus_ds_repack_r4`: per expert, per 4-row group, per
//! superblock one 200-byte chunk {qs dword[32], qh u16[32], d f16[4]}, same expert_bytes), so the down GEMV runs
//! `ds_mmvq_ids` variant 5 (balanced lanes, coalesced; bitwise variant 4 on the plain layout, checked on the
//! real model). Every other expert tensor keeps the plain block rows and the kernel's own default variant.
//! The layout travels with the device tensor ([`DevExperts::ids_ver`]); a kernel never guesses it.

use std::ffi::{c_int, c_void};

use talus_core_api::{CoreError, QuantType, Result};

use super::ffi::{ck, dev_alloc, dev_free, h2d, hipStream_t, sync, DsLib};
use super::weights::Role;

/// ggml type id of IQ1_S.
pub const GGML_IQ1_S: u32 = 19;
const IQ1S_BLOCK: usize = 50; // half d, u8 qs[32], u16 qh[8]
const R4_CHUNK: usize = 200;

/// Device layout of a routed-expert tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpLayout {
    /// ggml block rows, as in the GGUF
    Plain,
    /// 4-row x 1-superblock chunks (IQ1_S only), read by ds_mmvq_ids variant 5
    R4,
}

/// The layout the loader gives an expert tensor: R4 for IQ1_S down (n_out % 4 == 0, n_in % 256 == 0), else plain.
pub fn expert_layout(role: Role, ggml_type: u32, n_out: usize, n_in: usize) -> ExpLayout {
    if role == Role::ExpDown && ggml_type == GGML_IQ1_S && n_out % 4 == 0 && n_in % 256 == 0 {
        ExpLayout::R4
    } else {
        ExpLayout::Plain
    }
}

/// `ver` argument of talus_ds_mmvq_ids for a layout: 5 on R4, else -1 (the kernel default: 4 for <= 12 superblocks
/// per row, 0 otherwise).
pub fn ids_ver(layout: ExpLayout) -> c_int {
    match layout {
        ExpLayout::R4 => 5,
        ExpLayout::Plain => -1,
    }
}

/// Host reference of `talus_ds_repack_r4` (same byte placement), for tests and CPU-side staging.
pub fn repack_r4_host(
    src: &[u8],
    expert_bytes: usize,
    n_experts: usize,
    n_out: usize,
    n_in: usize,
) -> Vec<u8> {
    assert!(n_out % 4 == 0 && n_in % 256 == 0);
    let bpr = n_in / 256;
    assert!(expert_bytes >= n_out * bpr * IQ1S_BLOCK && src.len() >= n_experts * expert_bytes);
    let mut dst = src[..n_experts * expert_bytes].to_vec();
    for e in 0..n_experts {
        let (se, de) = (&src[e * expert_bytes..], e * expert_bytes);
        for g in 0..n_out / 4 {
            for kbx in 0..bpr {
                let c = de + (g * bpr + kbx) * R4_CHUNK;
                for lane in 0..32 {
                    let (q, sub) = (lane & 3, lane >> 2);
                    let b = &se[((4 * g + q) * bpr + kbx) * IQ1S_BLOCK..][..IQ1S_BLOCK];
                    dst[c + 4 * lane..c + 4 * lane + 4]
                        .copy_from_slice(&b[2 + 4 * sub..2 + 4 * sub + 4]);
                    dst[c + 128 + 2 * lane..c + 130 + 2 * lane]
                        .copy_from_slice(&b[34 + 2 * sub..36 + 2 * sub]);
                    if sub == 0 {
                        dst[c + 192 + 2 * q..c + 194 + 2 * q].copy_from_slice(&b[0..2]);
                    }
                }
            }
        }
    }
    dst
}

/// A routed-expert tensor on the device: `n_experts` slices of `expert_bytes`, in `layout`.
#[derive(Debug)]
pub struct DevExperts {
    pub ptr: *mut c_void,
    pub expert_bytes: usize,
    pub n_experts: usize,
    pub n_out: usize,
    pub n_in: usize,
    pub ggml_type: u32,
    pub layout: ExpLayout,
}

impl DevExperts {
    pub fn ids_ver(&self) -> c_int {
        ids_ver(self.layout)
    }
}

impl Drop for DevExperts {
    fn drop(&mut self) {
        dev_free(self.ptr);
    }
}

/// Upload `n_experts` expert slices (`src`, plain GGUF bytes) of a `role` tensor; IQ1_S down is rewritten to R4 on
/// the device (plain bytes to a staging buffer, `talus_ds_repack_r4` into the final one, staging freed).
pub fn upload_experts(
    lib: &DsLib,
    src: &[u8],
    role: Role,
    ty: QuantType,
    expert_bytes: usize,
    n_experts: usize,
    n_out: usize,
    n_in: usize,
    s: hipStream_t,
) -> Result<DevExperts> {
    let bytes = expert_bytes * n_experts;
    if src.len() < bytes {
        return Err(CoreError::KernelError {
            code: -1,
            message: format!("upload_experts: {} bytes, need {bytes}", src.len()),
        });
    }
    let ggml_type = ty.ggml_type_id();
    let layout = expert_layout(role, ggml_type, n_out, n_in);
    let ptr = dev_alloc(bytes)?;
    let mut d = DevExperts {
        ptr,
        expert_bytes,
        n_experts,
        n_out,
        n_in,
        ggml_type,
        layout,
    };
    match layout {
        ExpLayout::Plain => h2d(ptr, src.as_ptr().cast(), bytes)?,
        ExpLayout::R4 => {
            let stage = dev_alloc(bytes)?;
            let r = (|| {
                h2d(stage, src.as_ptr().cast(), bytes)?;
                // SAFETY: stage / ptr are device buffers of `bytes`, not overlapping; shapes checked by the layout.
                let rc = unsafe {
                    (lib.ds.repack_r4)(
                        stage,
                        ptr,
                        expert_bytes,
                        n_experts as c_int,
                        n_out as c_int,
                        n_in as c_int,
                        s as _,
                    )
                };
                ck(rc, "talus_ds_repack_r4")?;
                sync(s)
            })();
            dev_free(stage);
            if let Err(e) = r {
                d.layout = ExpLayout::Plain;
                return Err(e);
            }
        }
    }
    Ok(d)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_is_r4_only_for_iq1s_down() {
        assert_eq!(expert_layout(Role::ExpDown, 19, 4096, 2048), ExpLayout::R4);
        assert_eq!(
            expert_layout(Role::ExpGate, 19, 2048, 4096),
            ExpLayout::Plain
        );
        assert_eq!(
            expert_layout(Role::ExpDown, 16, 4096, 2048),
            ExpLayout::Plain
        );
        assert_eq!(
            expert_layout(Role::ExpDown, 19, 4098, 2048),
            ExpLayout::Plain
        );
        assert_eq!(ids_ver(ExpLayout::R4), 5);
        assert_eq!(ids_ver(ExpLayout::Plain), -1);
    }

    #[test]
    fn host_repack_places_qs_qh_d() {
        let (n_out, n_in, eb) = (4usize, 256usize, 4 * 50);
        let src: Vec<u8> = (0..eb).map(|i| (i * 7 % 251) as u8).collect();
        let r = repack_r4_host(&src, eb, 1, n_out, n_in);
        // lane 5 = row 1, sub-block 1: qs bytes 4..8 of row 1, qh[1] of row 1
        assert_eq!(&r[20..24], &src[50 + 2 + 4..50 + 2 + 8]);
        assert_eq!(&r[128 + 10..128 + 12], &src[50 + 36..50 + 38]);
        assert_eq!(&r[192 + 6..192 + 8], &src[150..152]);
        let mut a = src.clone();
        a.sort();
        let mut b = r.clone();
        b.sort();
        assert_eq!(a, b, "a permutation of the bytes");
    }

    /// GPU test (ignored by default): every IQ1_S ffn_down_exps of the real model (first NE experts) uploaded by
    /// `upload_experts` (R4 + variant 5, the loader default) gives bitwise the down GEMV of the plain upload with
    /// variant 4 and variant 0; the device R4 bytes equal `repack_r4_host`. DS41_MODEL=<any shard>
    /// TALUS_KERNELS_LIB=<libtalus_kernels.so> [DS41_LD_NE=16] [DS41_LD_T=4] cargo test ... ld1 -- --ignored
    #[test]
    #[ignore]
    fn ld1_r4_loader_bitwise_vs_plain() {
        use super::super::ffi::{d2h, stream_create};
        use super::super::weights::Ds41Catalog;
        use std::os::unix::fs::FileExt;
        let model = std::env::var("DS41_MODEL").expect("DS41_MODEL");
        let lib = DsLib::load(
            std::env::var("TALUS_KERNELS_LIB")
                .ok()
                .as_deref()
                .map(std::path::Path::new),
        )
        .unwrap();
        let env = |k: &str, d: usize| {
            std::env::var(k)
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(d)
        };
        let (ne, t) = (env("DS41_LD_NE", 16), env("DS41_LD_T", 4));
        let cat = Ds41Catalog::open(&model).unwrap();
        let s = stream_create().unwrap();
        let mut seed = 0x9e3779b97f4a7c15u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let (mut layers, mut bad) = (0, 0usize);
        for il in 0..cat.layers.len() {
            let Some(tl) = cat.layers[il].exp_down.as_ref() else {
                continue;
            };
            if tl.ggml_type() != GGML_IQ1_S {
                continue;
            }
            let (n_in, n_out, eb) = (
                tl.ne[0] as usize,
                tl.ne[1] as usize,
                tl.expert_bytes() as usize,
            );
            let mut src = vec![0u8; eb * ne];
            std::fs::File::open(cat.shard_path(tl))
                .unwrap()
                .read_exact_at(&mut src, tl.file_off)
                .unwrap();
            let plain =
                upload_experts(&lib, &src, Role::ExpGate, tl.ty, eb, ne, n_out, n_in, s).unwrap();
            let r4 =
                upload_experts(&lib, &src, Role::ExpDown, tl.ty, eb, ne, n_out, n_in, s).unwrap();
            assert_eq!(
                (plain.layout, r4.layout, r4.ids_ver()),
                (ExpLayout::Plain, ExpLayout::R4, 5)
            );
            let mut dev = vec![0u8; eb * ne];
            d2h(dev.as_mut_ptr().cast(), r4.ptr, dev.len()).unwrap();
            let layout_ok = dev == repack_r4_host(&src, eb, ne, n_out, n_in);
            // T tokens x top-6 slots, per-slot q8_1 input (block: half d, half s, i8 qs[32])
            let n_ids = t * 6;
            let ids: Vec<i32> = (0..n_ids).map(|_| (rnd() % ne as u64) as i32).collect();
            let xb = n_in / 32 * 36;
            let mut xq = vec![0u8; n_ids * xb];
            for b in xq.chunks_mut(36) {
                // finite f16 d (2^-10 .. 2^-3) and s; values are arbitrary, both arms read the same bytes
                let d = ((5 + rnd() % 8) << 10 | (rnd() & 0x3ff)) as u16;
                let sm = ((rnd() & 1) << 15 | (8 + rnd() % 10) << 10 | (rnd() & 0x3ff)) as u16;
                b[0..2].copy_from_slice(&d.to_le_bytes());
                b[2..4].copy_from_slice(&sm.to_le_bytes());
                for q in &mut b[4..] {
                    *q = rnd() as u8;
                }
            }
            let dids = dev_alloc(n_ids * 4).unwrap();
            let dx = dev_alloc(xq.len()).unwrap();
            let dy = dev_alloc(n_ids * n_out * 4).unwrap();
            h2d(dids, ids.as_ptr().cast(), n_ids * 4).unwrap();
            h2d(dx, xq.as_ptr().cast(), xq.len()).unwrap();
            let run = |w: &DevExperts, ver: c_int| -> Vec<u32> {
                // SAFETY: device buffers sized above; weights2/y2 null.
                let rc = unsafe {
                    (lib.ds.mmvq_ids)(
                        19,
                        w.ptr,
                        eb,
                        dids.cast(),
                        n_ids as c_int,
                        dx,
                        true,
                        dy.cast(),
                        n_in as c_int,
                        n_out as c_int,
                        s as _,
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        ver,
                    )
                };
                ck(rc, "talus_ds_mmvq_ids").unwrap();
                sync(s).unwrap();
                let mut y = vec![0u32; n_ids * n_out];
                d2h(y.as_mut_ptr().cast(), dy, y.len() * 4).unwrap();
                y
            };
            let (y0, y4, y5) = (run(&plain, 0), run(&plain, 4), run(&r4, r4.ids_ver()));
            let d4 = y4.iter().zip(&y5).filter(|(a, b)| a != b).count();
            let d0 = y0.iter().zip(&y5).filter(|(a, b)| a != b).count();
            let nz = y5
                .iter()
                .filter(|v| f32::from_bits(**v) != 0.0 && f32::from_bits(**v).is_finite())
                .count();
            println!(
                "ld1 L{il} n_in {n_in} n_out {n_out} experts {ne} slots {n_ids}: layout {} v5(R4) vs v4(plain) differ {d4} vs v0 differ {d0} nonzero-finite {nz}/{}",
                if layout_ok { "== host" } else { "!= host" },
                y5.len()
            );
            bad += d4 + d0 + usize::from(!layout_ok) + usize::from(nz < y5.len() / 2);
            layers += 1;
            for p in [dids, dx, dy] {
                dev_free(p);
            }
        }
        println!(
            "ld1 layers {layers}: {}",
            if bad == 0 && layers > 0 {
                "R4 LOADER BITWISE"
            } else {
                "R4 LOADER MISMATCH"
            }
        );
        assert!(bad == 0 && layers > 0);
    }
}
