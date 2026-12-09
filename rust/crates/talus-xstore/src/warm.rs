//! Warm-start persistence: the ARC lists (T1/T2 residents, B1/B2 ghosts, in LRU→MRU order) and `p`, saved at
//! shutdown and restored at start, so a restarted server serves its last working set without the cold-start
//! TTFT spike and first-touch misses (design §5.4).
//!
//! Format (little endian): `XSTW` | version u32 | layout fingerprint u64 | p u64 | |T1| |T2| |B1| |B2| (u32 each)
//! | entries (layer id u16, expert u16) | FNV-1a 64 of everything before. Written to a temp file, fsynced and
//! renamed, so a crash leaves the previous file intact. Entries are model (layer id, expert) pairs, not dense
//! keys; the fingerprint pins the file to one layout (same GGUF tensors and offsets).

use std::io::Write;
use std::path::Path;

use crate::arc::ArcSnapshot;
use crate::layout::Layout;
use crate::{Result, StoreError};

const MAGIC: &[u8; 4] = b"XSTW";
const VERSION: u32 = 1;

fn fnv(b: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &x in b {
        h ^= x as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

pub fn encode(layout: &Layout, s: &ArcSnapshot) -> Vec<u8> {
    let mut v = Vec::with_capacity(48 + 4 * (s.t1.len() + s.t2.len() + s.b1.len() + s.b2.len()));
    v.extend_from_slice(MAGIC);
    v.extend_from_slice(&VERSION.to_le_bytes());
    v.extend_from_slice(&layout.fingerprint().to_le_bytes());
    v.extend_from_slice(&(s.p as u64).to_le_bytes());
    for l in [&s.t1, &s.t2, &s.b1, &s.b2] {
        v.extend_from_slice(&(l.len() as u32).to_le_bytes());
    }
    for l in [&s.t1, &s.t2, &s.b1, &s.b2] {
        for &k in l.iter() {
            let (li, e) = layout.split_key(k);
            v.extend_from_slice(&layout.layers()[li as usize].layer.to_le_bytes());
            v.extend_from_slice(&e.to_le_bytes());
        }
    }
    let h = fnv(&v);
    v.extend_from_slice(&h.to_le_bytes());
    v
}

pub fn decode(layout: &Layout, b: &[u8]) -> Result<ArcSnapshot> {
    let bad = |m: &str| StoreError::Warm(m.to_string());
    if b.len() < 48 || &b[..4] != MAGIC {
        return Err(bad("not a warm-start file"));
    }
    let (body, tail) = b.split_at(b.len() - 8);
    if fnv(body) != u64::from_le_bytes(tail.try_into().unwrap()) {
        return Err(bad("checksum mismatch"));
    }
    let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let u64_at = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
    if u32_at(4) != VERSION {
        return Err(bad("version"));
    }
    if u64_at(8) != layout.fingerprint() {
        return Err(bad("layout fingerprint differs (other model or GGUF)"));
    }
    let p = u64_at(16) as usize;
    let n = [u32_at(24), u32_at(28), u32_at(32), u32_at(36)];
    let total: usize = n.iter().map(|&x| x as usize).sum();
    if body.len() != 40 + 4 * total {
        return Err(bad("truncated"));
    }
    let mut off = 40;
    let mut lists: [Vec<u32>; 4] = Default::default();
    for (i, l) in lists.iter_mut().enumerate() {
        for _ in 0..n[i] {
            let id = u16::from_le_bytes([b[off], b[off + 1]]);
            let e = u16::from_le_bytes([b[off + 2], b[off + 3]]);
            off += 4;
            let li = layout.layer_index(id).ok_or_else(|| bad("unknown layer"))?;
            l.push(layout.key(li, e)?);
        }
    }
    let [t1, t2, b1, b2] = lists;
    Ok(ArcSnapshot { p, t1, t2, b1, b2 })
}

/// Save atomically (temp file + fsync + rename).
pub fn save(path: &Path, layout: &Layout, s: &ArcSnapshot) -> Result<()> {
    let tmp = path.with_extension("tmp");
    {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(&encode(layout, s))?;
        f.sync_all()?;
    }
    std::fs::rename(&tmp, path)?;
    Ok(())
}

pub fn load(path: &Path, layout: &Layout) -> Result<ArcSnapshot> {
    decode(layout, &std::fs::read(path)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::{ClassGrouping, LayerSpec, PartSpec};

    fn lay(off: u64) -> Layout {
        Layout::new(
            (0..3)
                .map(|i| LayerSpec {
                    layer: 5 + i,
                    n_expert: 10,
                    parts: vec![PartSpec {
                        file: 0,
                        offset: off,
                        bytes: 64,
                    }],
                })
                .collect(),
            ClassGrouping::ExactParts,
        )
        .unwrap()
    }

    #[test]
    fn roundtrip_and_rejects() {
        let l = lay(0);
        let s = ArcSnapshot {
            p: 3,
            t1: vec![1, 2, 25],
            t2: vec![11, 0],
            b1: vec![7],
            b2: vec![],
        };
        let dir = std::env::var_os("TMPDIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let p = dir.join(format!("xstore-warm-{}", std::process::id()));
        save(&p, &l, &s).unwrap();
        assert_eq!(load(&p, &l).unwrap(), s);
        // other layout -> refused
        assert!(matches!(load(&p, &lay(4096)), Err(StoreError::Warm(_))));
        // corruption -> refused
        let mut b = std::fs::read(&p).unwrap();
        b[45] ^= 1;
        assert!(matches!(decode(&l, &b), Err(StoreError::Warm(_))));
        std::fs::remove_file(&p).ok();
    }
}
