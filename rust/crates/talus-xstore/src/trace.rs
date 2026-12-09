//! NVX1 routing traces (rd-nvx GLM traces, ds-route-trace DeepSeek traces) and their window grouping, ported
//! from `rd-nvx/tools/nvxtrace.py` (GLM) and `ds_sim.py::load` (DeepSeek) so the Rust replay sees exactly the
//! windows the Python simulators saw.
//!
//! Record: u32 magic `NVX1`, u16 il, u16 dist, u16 il_r, u16 k, u32 pos0, u32 rows, rows×k u16 expert ids.
//! `prefix.idx.jsonl` gives each request's byte range [b0, b1) and token counts.

use std::collections::BTreeMap;
use std::io;

const MAGIC: u32 = 0x3158_564E;

#[derive(Clone, Debug)]
pub struct Rec {
    pub il: u16,
    pub dist: u16,
    pub ilr: u16,
    pub k: u16,
    pub pos0: u32,
    pub rows: u32,
    pub ids: Vec<u16>,
}

pub fn read_recs(buf: &[u8], b0: usize, b1: usize) -> io::Result<Vec<Rec>> {
    let mut off = b0;
    let mut out = Vec::new();
    let u16_at = |o: usize| u16::from_le_bytes([buf[o], buf[o + 1]]);
    let u32_at = |o: usize| u32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]);
    while off + 20 <= b1 {
        if u32_at(off) != MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("bad NVX1 magic at {off}"),
            ));
        }
        let (il, dist, ilr, k) = (
            u16_at(off + 4),
            u16_at(off + 6),
            u16_at(off + 8),
            u16_at(off + 10),
        );
        let (pos0, rows) = (u32_at(off + 12), u32_at(off + 16));
        let n = rows as usize * k as usize;
        if off + 20 + 2 * n > buf.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "truncated NVX1 record",
            ));
        }
        let ids = (0..n).map(|i| u16_at(off + 20 + 2 * i)).collect();
        out.push(Rec {
            il,
            dist,
            ilr,
            k,
            pos0,
            rows,
            ids,
        });
        off += 20 + 2 * n;
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WinKind {
    Decode,
    Mtp,
    Prefill,
}

/// One forward window: per layer the unique experts (ascending), and the d=1 lookahead prediction per target
/// layer (column-major over rows, first occurrence kept: the order sim2.py prefetches in).
#[derive(Clone, Debug)]
pub struct Window {
    pub kind: WinKind,
    pub pos0: u32,
    pub rows: u32,
    pub demand: Vec<(u16, Vec<u16>)>,
    pub ahead1: Vec<(u16, Vec<u16>)>,
}

impl Window {
    pub fn ahead_for(&self, il: u16) -> Option<&[u16]> {
        self.ahead1
            .iter()
            .find(|(l, _)| *l == il)
            .map(|(_, v)| v.as_slice())
    }
}

#[derive(Clone, Debug)]
pub struct Request {
    pub kind: String,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub windows: Vec<Window>,
}

fn uniq(ids: &[u16]) -> Vec<u16> {
    let mut v = ids.to_vec();
    v.sort_unstable();
    v.dedup();
    v
}

fn col_major_dedup(ids: &[u16], rows: u32, k: u16) -> Vec<u16> {
    let mut out: Vec<u16> = Vec::new();
    for j in 0..k as usize {
        for i in 0..rows as usize {
            let e = ids[i * k as usize + j];
            if !out.contains(&e) {
                out.push(e);
            }
        }
    }
    out
}

fn read_idx(prefix: &str) -> io::Result<(Vec<u8>, Vec<serde_json::Value>)> {
    let buf = std::fs::read(format!("{prefix}.bin"))?;
    let idx = std::fs::read_to_string(format!("{prefix}.idx.jsonl"))?
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e)))
        .collect::<io::Result<Vec<_>>>()?;
    Ok((buf, idx))
}

fn num(v: &serde_json::Value, k: &str) -> u64 {
    v.get(k).and_then(|x| x.as_u64()).unwrap_or(0)
}

/// (pos0, rows, mtp, real records by layer, lookahead records by (target layer, distance))
type GlmWin = (
    u32,
    u32,
    bool,
    BTreeMap<u16, Rec>,
    BTreeMap<(u16, u16), Rec>,
);

/// GLM: a window starts at the layer-3 lookahead record (il=3, dist=1), at an MTP record (il=45,
/// dist=0), or at the first record. kind = mtp | prefill (rows > 8) | decode; decode windows inside the prompt
/// (pos0 + rows <= prompt_tokens) count as prefill.
pub fn load_glm(prefix: &str) -> io::Result<Vec<Request>> {
    let (buf, idx) = read_idx(prefix)?;
    let mut reqs = Vec::new();
    for q in idx {
        let recs = read_recs(&buf, num(&q, "b0") as usize, num(&q, "b1") as usize)?;
        let pt = num(&q, "prompt_tokens");
        let mut wins: Vec<GlmWin> = Vec::new();
        for r in recs {
            if (r.il == 3 && r.dist == 1) || (r.il == 45 && r.dist == 0) || wins.is_empty() {
                wins.push((r.pos0, r.rows, r.il == 45, BTreeMap::new(), BTreeMap::new()));
            }
            let w = wins.last_mut().unwrap();
            if r.dist == 0 {
                w.3.insert(r.il, r);
            } else {
                w.4.insert((r.ilr, r.dist), r);
            }
        }
        let windows = wins
            .into_iter()
            .map(|(pos0, rows, mtp, real, ahead)| {
                let mut kind = if mtp {
                    WinKind::Mtp
                } else if rows > 8 {
                    WinKind::Prefill
                } else {
                    WinKind::Decode
                };
                if kind == WinKind::Decode && (pos0 + rows) as u64 <= pt {
                    kind = WinKind::Prefill;
                }
                Window {
                    kind,
                    pos0,
                    rows,
                    demand: real.into_iter().map(|(il, r)| (il, uniq(&r.ids))).collect(),
                    ahead1: ahead
                        .into_iter()
                        .filter(|((_, d), _)| *d == 1)
                        .map(|((ilr, _), r)| (ilr, col_major_dedup(&r.ids, r.rows, r.k)))
                        .collect(),
                }
            })
            .collect();
        reqs.push(Request {
            kind: q
                .get("kind")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string(),
            prompt_tokens: pt,
            completion_tokens: num(&q, "completion_tokens"),
            windows,
        });
    }
    Ok(reqs)
}

/// DeepSeek (ds-route-trace): a new window when pos0 changes or a layer repeats; rows == 1 → decode.
pub fn load_ds(prefix: &str) -> io::Result<Vec<Request>> {
    let (buf, idx) = read_idx(prefix)?;
    let mut reqs = Vec::new();
    for q in idx {
        let recs = read_recs(&buf, num(&q, "b0") as usize, num(&q, "b1") as usize)?;
        let mut wins: Vec<(u32, u32, BTreeMap<u16, Vec<u16>>)> = Vec::new();
        for r in recs {
            let new = match wins.last() {
                None => true,
                Some(w) => r.pos0 != w.0 || w.2.contains_key(&r.il),
            };
            if new {
                wins.push((r.pos0, r.rows, BTreeMap::new()));
            }
            wins.last_mut().unwrap().2.insert(r.il, uniq(&r.ids));
        }
        let windows = wins
            .into_iter()
            .map(|(pos0, rows, real)| Window {
                kind: if rows == 1 {
                    WinKind::Decode
                } else {
                    WinKind::Prefill
                },
                pos0,
                rows,
                demand: real.into_iter().collect(),
                ahead1: Vec::new(),
            })
            .collect();
        reqs.push(Request {
            kind: q
                .get("kind")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string(),
            prompt_tokens: num(&q, "prompt_tokens"),
            completion_tokens: num(&q, "completion_tokens"),
            windows,
        });
    }
    Ok(reqs)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rec(il: u16, dist: u16, ilr: u16, pos0: u32, ids: &[u16], k: u16) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(&MAGIC.to_le_bytes());
        for x in [il, dist, ilr, k] {
            v.extend_from_slice(&x.to_le_bytes());
        }
        v.extend_from_slice(&pos0.to_le_bytes());
        v.extend_from_slice(&((ids.len() / k as usize) as u32).to_le_bytes());
        for &i in ids {
            v.extend_from_slice(&i.to_le_bytes());
        }
        v
    }

    #[test]
    fn glm_windowing() {
        let mut b = Vec::new();
        b.extend(rec(3, 1, 4, 10, &[5, 6, 7, 5], 2)); // lookahead for layer 4 -> new window
        b.extend(rec(3, 0, 3, 10, &[9, 1, 9, 2], 2));
        b.extend(rec(4, 0, 4, 10, &[3, 3, 4, 4], 2));
        b.extend(rec(45, 0, 45, 11, &[8, 7], 2)); // MTP window
        let dir = std::env::var_os("TMPDIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let p = dir.join(format!("xstore-tr-{}", std::process::id()));
        let ps = p.to_str().unwrap();
        std::fs::write(format!("{ps}.bin"), &b).unwrap();
        std::fs::write(format!("{ps}.idx.jsonl"), format!("{{\"kind\":\"chat\",\"b0\":0,\"b1\":{},\"prompt_tokens\":3,\"completion_tokens\":5}}\n", b.len())).unwrap();
        let r = load_glm(ps).unwrap();
        assert_eq!(r.len(), 1);
        let w = &r[0].windows;
        assert_eq!(w.len(), 2);
        assert_eq!(w[0].kind, WinKind::Decode);
        assert_eq!(w[0].demand, vec![(3, vec![1, 2, 9]), (4, vec![3, 4])]);
        assert_eq!(w[0].ahead_for(4), Some(&[5, 7, 6][..]));
        assert_eq!(w[1].kind, WinKind::Mtp);
        std::fs::remove_file(format!("{ps}.bin")).ok();
        std::fs::remove_file(format!("{ps}.idx.jsonl")).ok();
    }
}
