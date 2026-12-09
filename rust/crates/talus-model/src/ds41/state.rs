//! Sequence state save / restore (long prefills split into jobs; later a prompt cache). The state
//! a position carries into the next is: per layer the raw KV ring (or the dense raw rows), the compressor's staged
//! rows and its compressed rows written so far, and on the host the ring's cell positions and the token history
//! (Engram hashes the last tokens). Everything else is rebuilt per token. Restoring onto a reset engine reproduces the
//! device buffers bit for bit (unwritten rows stay zero, as in an unsplit run).
//!
//! File: "TLDSST01", u64 LE header length, a JSON header (identity, pos, cell_pos, hist, section list), then each
//! section's bytes followed by its FNV-1a 64 (LE).

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use serde_json::{json, Value};
use talus_core_api::{CoreError, Result};

use super::super::ffi::{d2h, h2d, sync};
use super::{bad, Ds41Engine, NRAW};

const MAGIC: &[u8; 8] = b"TLDSST01";

/// An in-memory sequence state (the serve loop's prefix cache).
pub struct Snapshot {
    pub pos: usize,
    cell_pos: Vec<i64>,
    pub hist: Vec<u32>,
    secs: Vec<Vec<u8>>,
}

/// PLD v1 rollback: the device regions a forward of up to `m` tokens from `pos` can write (the raw KV window — or,
/// dense, its rows pos.. — the compressor rings and the compressed rows from pos / ratio on), saved before the verify.
/// Restoring them leaves the state bit for bit as `restore` of a full `Snapshot` would: compressed / dense rows past the
/// frontier are zero in both (never written, or written back with the zeros saved here).
pub struct LightSnap {
    pos: usize,
    cell_pos: Vec<i64>,
    hist_len: usize,
    regs: Vec<(*mut std::ffi::c_void, Vec<u8>)>,
}

impl Snapshot {
    pub fn bytes(&self) -> usize {
        self.secs.iter().map(|b| b.len()).sum()
    }
}

fn fnv(b: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &x in b {
        h = (h ^ x as u64).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn ioe(p: &Path) -> impl Fn(std::io::Error) -> CoreError + '_ {
    move |e| CoreError::IoError {
        message: format!("{}: {e}", p.display()),
    }
}

impl Ds41Engine {
    /// Model identity of a state file: the hyper-parameters, the first shard's name and size, the KV layout.
    fn state_identity(&self) -> Value {
        let p0 = self.cat.file_path(0);
        let size = std::fs::metadata(&p0).map(|m| m.len()).unwrap_or(0);
        json!({
            "hp_fnv": format!("{:016x}", fnv(format!("{:?}", self.hp).as_bytes())),
            "model": p0.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(),
            "model_bytes": size,
            "fa_dense": self.opts.fa_dense,
        })
    }

    /// (name, device pointer, bytes) of every section at the current position.
    fn state_sections(&self) -> Vec<(String, *mut std::ffi::c_void, usize)> {
        let (lat, cs) = (self.hp.head_dim, self.hp.head_dim + self.hp.idx_dim);
        let raw_rows = if self.opts.fa_dense { self.pos } else { NRAW };
        let mut v = Vec::new();
        for (il, l) in self.layers.iter() {
            v.push((format!("kc.{il}"), l.kc.p, raw_rows * lat * 2));
            if let Some(c) = &l.comp {
                v.push((format!("ring_k.{il}"), c.ring_k.p, c.ring_k.bytes));
                if c.gate.is_some() {
                    v.push((format!("ring_g.{il}"), c.ring_g.p, c.ring_g.bytes));
                }
                v.push((format!("c.{il}"), c.c.p, (self.pos / c.ratio) * cs * 2));
            }
        }
        v
    }

    /// Write the sequence state at the current position to `path` (via a temporary file and rename).
    pub fn state_save(&self, path: &Path, note: Value) -> Result<u64> {
        if self.opts.cluster.is_some() {
            return Err(bad(
                "state files: single-box engines only (not a cluster stage)".into(),
            ));
        }
        sync(self.s)?;
        let secs = self.state_sections();
        let hdr = json!({
            "version": 1,
            "identity": self.state_identity(),
            "pos": self.pos,
            "cell_pos": self.cell_pos,
            "hist": self.hist,
            "note": note,
            "sections": secs.iter().map(|(n, _, b)| json!([n, b])).collect::<Vec<_>>(),
        });
        let hs = serde_json::to_vec(&hdr).map_err(|e| bad(format!("state header: {e}")))?;
        let tmp = path.with_extension("tmp");
        let mut w = BufWriter::with_capacity(8 << 20, File::create(&tmp).map_err(ioe(&tmp))?);
        w.write_all(MAGIC).map_err(ioe(&tmp))?;
        w.write_all(&(hs.len() as u64).to_le_bytes())
            .map_err(ioe(&tmp))?;
        w.write_all(&hs).map_err(ioe(&tmp))?;
        let mut total = (16 + hs.len()) as u64;
        let mut buf = Vec::new();
        for (_, p, b) in &secs {
            buf.resize(*b, 0);
            if *b > 0 {
                d2h(buf.as_mut_ptr().cast(), *p, *b)?;
            }
            w.write_all(&buf).map_err(ioe(&tmp))?;
            w.write_all(&fnv(&buf).to_le_bytes()).map_err(ioe(&tmp))?;
            total += *b as u64 + 8;
        }
        w.into_inner()
            .map_err(|e| bad(format!("{}: {e}", tmp.display())))?
            .sync_all()
            .map_err(ioe(&tmp))?;
        std::fs::rename(&tmp, path).map_err(ioe(path))?;
        Ok(total)
    }

    /// Reset, then restore the state saved by `state_save` (same model and KV layout; max_ctx must hold it).
    pub fn state_load(&mut self, path: &Path) -> Result<()> {
        if self.opts.cluster.is_some() {
            return Err(bad(
                "state files: single-box engines only (not a cluster stage)".into(),
            ));
        }
        let mut r = BufReader::with_capacity(8 << 20, File::open(path).map_err(ioe(path))?);
        let mut m = [0u8; 16];
        r.read_exact(&mut m).map_err(ioe(path))?;
        if &m[..8] != MAGIC {
            return Err(bad(format!("{}: not a ds41 state file", path.display())));
        }
        let hl = u64::from_le_bytes(m[8..16].try_into().unwrap()) as usize;
        let mut hs = vec![0u8; hl];
        r.read_exact(&mut hs).map_err(ioe(path))?;
        let hdr: Value =
            serde_json::from_slice(&hs).map_err(|e| bad(format!("state header: {e}")))?;
        if hdr["version"] != 1 || hdr["identity"] != self.state_identity() {
            return Err(bad(format!(
                "{}: state of another model / layout ({} vs {})",
                path.display(),
                hdr["identity"],
                self.state_identity()
            )));
        }
        let pos = hdr["pos"]
            .as_u64()
            .ok_or_else(|| bad("state: pos".into()))? as usize;
        if pos > self.opts.max_ctx {
            return Err(bad(format!(
                "state at {pos} past --max-ctx {}",
                self.opts.max_ctx
            )));
        }
        let arr = |k: &str| hdr[k].as_array().cloned().unwrap_or_default();
        let cell_pos: Vec<i64> = arr("cell_pos").iter().filter_map(|v| v.as_i64()).collect();
        let hist: Vec<u32> = arr("hist")
            .iter()
            .filter_map(|v| v.as_u64().map(|x| x as u32))
            .collect();
        if cell_pos.len() != self.cell_pos.len() || hist.len() != pos {
            return Err(bad("state: cell_pos / hist sizes".into()));
        }
        self.reset()?;
        self.pos = pos;
        let want = self.state_sections();
        let got = arr("sections");
        if got.len() != want.len() {
            return Err(bad("state: section count".into()));
        }
        let mut buf = Vec::new();
        for ((n, p, b), g) in want.iter().zip(got.iter()) {
            if g[0].as_str() != Some(n.as_str()) || g[1].as_u64() != Some(*b as u64) {
                return Err(bad(format!("state: section {n} / {b} vs {g}")));
            }
            buf.resize(*b, 0);
            r.read_exact(&mut buf).map_err(ioe(path))?;
            let mut f = [0u8; 8];
            r.read_exact(&mut f).map_err(ioe(path))?;
            if u64::from_le_bytes(f) != fnv(&buf) {
                return Err(bad(format!("state: section {n} checksum")));
            }
            if *b > 0 {
                h2d(*p, buf.as_ptr().cast(), *b)?;
            }
        }
        self.cell_pos = cell_pos;
        self.hist = hist;
        Ok(())
    }

    pub fn hist(&self) -> &[u32] {
        &self.hist
    }

    pub fn max_ctx(&self) -> usize {
        self.opts.max_ctx
    }

    /// The sequence state at the current position in host memory (the same sections as `state_save`). A Mode 2 head
    /// also has the worker keep its own (one slot: the latest snapshot).
    pub fn snapshot(&mut self) -> Result<Snapshot> {
        self.remote_ctl(super::cluster::Ctl::Snapshot)?;
        sync(self.s)?;
        let mut secs = Vec::new();
        for (_, p, b) in self.state_sections() {
            let mut buf = vec![0u8; b];
            if b > 0 {
                d2h(buf.as_mut_ptr().cast(), p, b)?;
            }
            secs.push(buf);
        }
        Ok(Snapshot {
            pos: self.pos,
            cell_pos: self.cell_pos.clone(),
            hist: self.hist.clone(),
            secs,
        })
    }

    /// `LightSnap` for a forward of up to `m` tokens (None on a cluster head: use `snapshot`).
    pub fn snap_light(&mut self, m: usize) -> Result<Option<LightSnap>> {
        if self.head.is_some() || self.opts.cluster.is_some() {
            return Ok(None);
        }
        sync(self.s)?;
        let (lat, cs) = (self.hp.head_dim, self.hp.head_dim + self.hp.idx_dim);
        let mut regs = Vec::new();
        let mut save = |p: *mut std::ffi::c_void, off: usize, len: usize| -> Result<()> {
            let mut b = vec![0u8; len];
            // SAFETY: off + len within the buffer (clipped by the callers).
            let q = unsafe { p.cast::<u8>().add(off) }.cast();
            if len > 0 {
                d2h(b.as_mut_ptr().cast(), q, len)?;
            }
            regs.push((q, b));
            Ok(())
        };
        for (_, l) in self.layers.iter() {
            let rb = lat * 2;
            if self.opts.fa_dense {
                let (r0, r1) = (self.pos, (self.pos + m).min(l.kc.bytes / rb));
                save(l.kc.p, r0.min(r1) * rb, r1.saturating_sub(r0) * rb)?;
            } else {
                save(l.kc.p, 0, NRAW * rb)?;
            }
            if let Some(c) = &l.comp {
                save(c.ring_k.p, 0, c.ring_k.bytes)?;
                if c.gate.is_some() {
                    save(c.ring_g.p, 0, c.ring_g.bytes)?;
                }
                let rb = cs * 2;
                let (r0, r1) = (
                    self.pos / c.ratio,
                    ((self.pos + m) / c.ratio + 1).min(c.c.bytes / rb),
                );
                save(c.c.p, r0.min(r1) * rb, r1.saturating_sub(r0) * rb)?;
            }
        }
        Ok(Some(LightSnap {
            pos: self.pos,
            cell_pos: self.cell_pos.clone(),
            hist_len: self.hist.len(),
            regs,
        }))
    }

    /// Back to the position of `snap_light` (after a forward of at most its `m` tokens).
    pub fn restore_light(&mut self, s: &LightSnap) -> Result<()> {
        sync(self.s)?;
        for (p, b) in &s.regs {
            if !b.is_empty() {
                h2d(*p, b.as_ptr().cast(), b.len())?;
            }
        }
        self.pos = s.pos;
        self.cell_pos = s.cell_pos.clone();
        self.hist.truncate(s.hist_len);
        if let Some(g) = &self.dsp {
            self.dspark_reset(g);
        }
        Ok(())
    }

    /// Reset, then restore a `snapshot` of this engine.
    pub fn restore(&mut self, s: &Snapshot) -> Result<()> {
        self.reset()?;
        self.pos = s.pos;
        let want = self.state_sections();
        if want.len() != s.secs.len() || want.iter().zip(&s.secs).any(|(w, b)| w.2 != b.len()) {
            self.reset()?;
            return Err(bad("snapshot: section layout".into()));
        }
        for ((_, p, b), buf) in want.iter().zip(&s.secs) {
            if *b > 0 {
                h2d(*p, buf.as_ptr().cast(), *b)?;
            }
        }
        self.cell_pos = s.cell_pos.clone();
        self.hist = s.hist.clone();
        self.remote_ctl(super::cluster::Ctl::Restore(s.pos))?;
        Ok(())
    }
}
