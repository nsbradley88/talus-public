//! DeepSeek V4.1 Engram v1 (talus#103 M3): the host side of the per-layer n-gram embedding.
//!
//! Per Engram layer (1 and 14) and token, `rows_per_token` = (ngram_size - 1) x heads_per_ngram table rows are read
//! from `per_layer_token_embd` (IQ4_NL, head_dim = 256 values = 8 blocks = 144 B per row; 103 GiB, on NVMe), then
//! concatenated (6144 values), projected by `engram_kv` (Q6_K [n_embd x (hc + 1)][6144]) into hc keys + 1 value, and
//! written into the hc stream with the sigmoid gate (refops::engram_gate). This module:
//!   - `hash`: the n-gram row ids (the DeepSeek engram.py rolling hash as llama.cpp b11972's deepseek41 implements it,
//!     method only): token -> compressed id via `token_map` (out of range or an image token: dead); shift 0 is the
//!     token, shift s the token s back; once a shift is dead (sequence start or a dead token) every longer shift is
//!     the pad id. rolling = t0 m0; for o = 1..n-1: rolling ^= t_o m_o (wrapping u64), and every head h of order o
//!     takes row (rolling mod prime[col]) + offset[col], col = (o - 1) heads + h.
//!   - `RowMap`: row id -> (file offset, bytes) in the Engram shard; reads are planned as 4096-aligned O_DIRECT
//!     extents (one 144 B row lies within one or two 4 KiB pages).
//!   - `dequant_iq4_nl_row`: 144 B -> 256 f32 (ggml's IQ4_NL block: f16 d + 16 B of nibbles, kvalues codebook).
//!   - `Reader`: pread with O_DIRECT through an aligned bounce buffer; fails closed (an error is returned, never
//!     zeros: the caller must not decode with a missing row).
//!
//! # GPU side
//! Dequant + engram_kv GEMV + gate reuse the IQ4_NL / Q6_K GEMVs; they are wired with the MoE block.

use std::fs::File;
use std::io;
use std::path::Path;

use super::hparams::Engram;

/// Compressed id of a dead position (sequence start, out-of-vocab or image token).
const DEAD: i64 = -1;

/// Table rows for `toks` (one sequence; `pos0` = position of toks[0]; `prev` = the up-to-(n-1) tokens before toks[0],
/// oldest first). Returns [toks.len()][rows_per_token] row ids for Engram module `e` (0-based, in `layers` order).
/// `is_image[i]` marks embedding-input positions (hashed dead, as the reference).
pub fn hash(
    eg: &Engram,
    e: usize,
    toks: &[u32],
    prev: &[u32],
    pos0: usize,
    is_image: &[bool],
) -> Vec<Vec<u32>> {
    let n = eg.ngram_size;
    let heads = eg.heads_per_ngram;
    let ncols = (n - 1) * heads;
    let mult = &eg.layer_multipliers[e * n..(e + 1) * n];
    let primes = &eg.head_vocab_sizes[e * ncols..(e + 1) * ncols];
    let offs = &eg.head_offsets[e * ncols..(e + 1) * ncols];
    let cid = |t: i64| -> i64 {
        if t < 0 || t as usize >= eg.token_map.len() {
            DEAD
        } else {
            eg.token_map[t as usize] as i64
        }
    };
    let pad = eg.token_map[eg.pad_token as usize] as u64;
    // history: prev then toks
    let hist: Vec<u32> = prev.iter().chain(toks.iter()).copied().collect();
    let base = prev.len();
    let mut out = Vec::with_capacity(toks.len());
    let mut tv = vec![0u64; n];
    for i in 0..toks.len() {
        let img = is_image.get(i).copied().unwrap_or(false);
        let mut c = if img { DEAD } else { cid(toks[i] as i64) };
        let mut blocked = c == DEAD;
        tv[0] = if blocked { pad } else { c as u64 };
        for s in 1..n {
            let pos = pos0 + i;
            c = if pos < s || base + i < s {
                DEAD
            } else {
                cid(hist[base + i - s] as i64)
            };
            blocked = blocked || c == DEAD;
            tv[s] = if blocked { pad } else { c as u64 };
        }
        let mut rolling = tv[0].wrapping_mul(mult[0]);
        let mut row = vec![0u32; ncols];
        for o in 1..n {
            rolling ^= tv[o].wrapping_mul(mult[o]);
            for h in 0..heads {
                let col = (o - 1) * heads + h;
                row[col] = (rolling % primes[col] + offs[col]) as u32;
            }
        }
        out.push(row);
    }
    out
}

/// ggml's IQ4_NL codebook (the same 16 values as the IQ4_NL / IQ4_XS kernels).
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];
pub const IQ4_NL_BLOCK: usize = 18;

/// One Engram row (head_dim / 32 IQ4_NL blocks) to f32. Block: f16 d, 16 B: byte j holds values j (low nibble) and
/// j + 16 (high nibble).
pub fn dequant_iq4_nl_row(src: &[u8], out: &mut [f32]) {
    for (b, blk) in src.chunks_exact(IQ4_NL_BLOCK).enumerate() {
        let d = super::deq::half(u16::from_le_bytes([blk[0], blk[1]]));
        let y = &mut out[b * 32..b * 32 + 32];
        for j in 0..16 {
            let q = blk[2 + j];
            y[j] = d * KVALUES_IQ4NL[(q & 0xf) as usize] as f32;
            y[j + 16] = d * KVALUES_IQ4NL[(q >> 4) as usize] as f32;
        }
    }
}

/// Row id -> byte range in the Engram shard.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowMap {
    /// Absolute offset of row 0 in the file.
    pub base: u64,
    /// Bytes per row (head_dim / 32 * 18; 144 for head_dim 256).
    pub row_bytes: u64,
    pub rows: u64,
}

pub const DIO_ALIGN: u64 = 4096;

impl RowMap {
    pub fn new(base: u64, head_dim: usize, rows: u64) -> Self {
        RowMap {
            base,
            row_bytes: (head_dim / 32 * IQ4_NL_BLOCK) as u64,
            rows,
        }
    }
    pub fn range(&self, row: u32) -> io::Result<(u64, u64)> {
        if row as u64 >= self.rows {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("engram row {row} >= {}", self.rows),
            ));
        }
        Ok((self.base + row as u64 * self.row_bytes, self.row_bytes))
    }
    /// The aligned extent (start, len) an O_DIRECT read of `row` needs.
    pub fn aligned_extent(&self, row: u32) -> io::Result<(u64, u64)> {
        let (o, n) = self.range(row)?;
        let a = o / DIO_ALIGN * DIO_ALIGN;
        let e = (o + n).div_ceil(DIO_ALIGN) * DIO_ALIGN;
        Ok((a, e - a))
    }
}

/// Merge aligned extents of a batch of rows into sorted, non-overlapping reads (rows sharing or neighbouring a page
/// are read once). Returns (start, len) in file order.
pub fn plan_reads(map: &RowMap, rows: &[u32]) -> io::Result<Vec<(u64, u64)>> {
    let mut ex: Vec<(u64, u64)> = rows
        .iter()
        .map(|&r| map.aligned_extent(r))
        .collect::<io::Result<_>>()?;
    ex.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::new();
    for (a, n) in ex {
        if let Some(last) = out.last_mut() {
            if a <= last.0 + last.1 {
                let end = (a + n).max(last.0 + last.1);
                last.1 = end - last.0;
                continue;
            }
        }
        out.push((a, n));
    }
    Ok(out)
}

/// Engram row reader: pread through a 4096-aligned bounce buffer, O_DIRECT when the file system allows it
/// (falls back to buffered reads, reported by `direct`). Errors are returned; nothing is zero-filled.
pub struct Reader {
    file: std::sync::Arc<File>,
    pub map: RowMap,
    pub direct: bool,
    buf: AlignedBuf,
    decode_cache: Option<std::sync::Arc<std::sync::Mutex<DecodeCache>>>,
}

struct AlignedBuf {
    ptr: *mut u8,
    len: usize,
}

impl AlignedBuf {
    fn new(len: usize) -> Self {
        let layout =
            std::alloc::Layout::from_size_align(len.max(DIO_ALIGN as usize), DIO_ALIGN as usize)
                .unwrap();
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!ptr.is_null(), "aligned alloc");
        AlignedBuf {
            ptr,
            len: layout.size(),
        }
    }
    fn slice(&mut self, n: usize) -> &mut [u8] {
        assert!(n <= self.len);
        unsafe { std::slice::from_raw_parts_mut(self.ptr, n) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        let layout = std::alloc::Layout::from_size_align(self.len, DIO_ALIGN as usize).unwrap();
        unsafe { std::alloc::dealloc(self.ptr, layout) };
    }
}

// SAFETY: the buffer is owned by the Reader and only used through &mut self.
unsafe impl Send for Reader {}

impl Reader {
    pub fn open(path: &Path, map: RowMap) -> io::Result<Self> {
        use std::os::unix::fs::OpenOptionsExt;
        const O_DIRECT: i32 = 0o40000;
        let (file, direct) = match std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(O_DIRECT)
            .open(path)
        {
            Ok(f) => (f, true),
            Err(_) => (File::open(path)?, false),
        };
        Ok(Reader {
            file: std::sync::Arc::new(file),
            map,
            direct,
            buf: AlignedBuf::new(1 << 20),
            decode_cache: (map.row_bytes == ROW_CACHE_BYTES as u64
                && std::env::var("TALUS_DS_ENGRAM_ROW_CACHE").is_ok_and(|value| value == "1"))
            .then(|| std::sync::Arc::new(std::sync::Mutex::new(DecodeCache::default()))),
        })
    }

    /// A handle for `ParReader::read_rows` on another thread (same file, same O_DIRECT mode).
    pub fn par(&self) -> ParReader {
        ParReader {
            file: self.file.clone(),
            map: self.map,
            cache: None,
        }
    }

    /// Share a bounded cache only across parallel decode readers for this table.
    pub fn par_decode(&self) -> ParReader {
        let mut reader = self.par();
        reader.cache = self.decode_cache.clone();
        reader
    }

    /// Read the given rows into `out` ([rows.len()][row_bytes], in `rows` order). Batched by `plan_reads`.
    pub fn read_rows(&mut self, rows: &[u32], out: &mut [u8]) -> io::Result<()> {
        use std::os::unix::fs::FileExt;
        let rb = self.map.row_bytes as usize;
        if out.len() < rows.len() * rb {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "engram out buffer too small",
            ));
        }
        let plan = plan_reads(&self.map, rows)?;
        let mut got_row = vec![false; rows.len()];
        let step = self.buf.len as u64 - DIO_ALIGN; // chunks overlap by one page: a row (<= 4 KiB) is never cut
        for (a, n) in plan {
            let mut lo = a;
            loop {
                let want = (a + n - lo).min(self.buf.len as u64) as usize;
                let b = self.buf.slice(want);
                let mut filled = 0usize;
                while filled < want {
                    let k = self.file.read_at(&mut b[filled..], lo + filled as u64)?;
                    if k == 0 {
                        break;
                    }
                    filled += k;
                }
                let hi = lo + filled as u64;
                for (i, &r) in rows.iter().enumerate() {
                    let (o, len) = self.map.range(r)?;
                    if !got_row[i] && o >= lo && o + len <= hi {
                        let s = (o - lo) as usize;
                        out[i * rb..(i + 1) * rb].copy_from_slice(&b[s..s + rb]);
                        got_row[i] = true;
                    }
                }
                if filled < want || lo + want as u64 >= a + n {
                    break;
                }
                lo += step;
            }
        }
        if let Some(i) = got_row.iter().position(|&g| !g) {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("engram row {} not read (file too short?)", rows[i]),
            ));
        }
        Ok(())
    }
}

/// Engram rows read with one aligned pread per row from `threads` threads at once (the decode prefetch: a token's
/// rows are scattered, so latency, not bandwidth, bounds a sequential read). Same bytes as `Reader::read_rows`.
const ROW_CACHE_BYTES: usize = 144;
const ROW_CACHE_CAPACITY: usize = (4 * 1024 * 1024) / ROW_CACHE_BYTES;

#[derive(Default)]
struct DecodeCache {
    rows: std::collections::HashMap<u32, [u8; ROW_CACHE_BYTES]>,
    order: std::collections::VecDeque<u32>,
    hits: u64,
    misses: u64,
}

impl Drop for DecodeCache {
    fn drop(&mut self) {
        eprintln!(
            "ds41 Engram row cache: {} hits, {} misses",
            self.hits, self.misses
        );
    }
}

pub struct ParReader {
    file: std::sync::Arc<File>,
    pub map: RowMap,
    cache: Option<std::sync::Arc<std::sync::Mutex<DecodeCache>>>,
}

impl ParReader {
    pub fn read_rows(&self, rows: &[u32], out: &mut [u8], threads: usize) -> io::Result<()> {
        let Some(cache) = &self.cache else {
            return self.read_uncached(rows, out, threads);
        };
        let length = rows.len().checked_mul(ROW_CACHE_BYTES);
        if length.is_none_or(|length| out.len() < length)
            || rows.iter().any(|&row| u64::from(row) >= self.map.rows)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid Engram rows or output",
            ));
        }
        let lock = || {
            cache
                .lock()
                .map_err(|_| io::Error::other("Engram row cache lock poisoned"))
        };
        let mut missing = Vec::new();
        let mut offsets = std::collections::HashMap::new();
        let mut indices = Vec::with_capacity(rows.len());
        // Never hold the shared lock during direct I/O. Hits are copied while
        // protected so concurrent readers may evict them safely afterwards.
        {
            let mut cache = lock()?;
            for (&row, output) in rows.iter().zip(out.chunks_exact_mut(ROW_CACHE_BYTES)) {
                if let Some(bytes) = cache.rows.get(&row) {
                    output.copy_from_slice(bytes);
                    indices.push(None);
                } else {
                    let index = *offsets.entry(row).or_insert_with(|| {
                        let i = missing.len();
                        missing.push(row);
                        i
                    });
                    indices.push(Some(index));
                }
            }
            cache.hits += (rows.len() - missing.len()) as u64;
            cache.misses += missing.len() as u64;
        }

        if missing.is_empty() {
            return Ok(());
        }
        let mut fetched = vec![0; missing.len() * ROW_CACHE_BYTES];
        self.read_uncached(&missing, &mut fetched, threads)?;
        for (index, output) in indices
            .into_iter()
            .zip(out.chunks_exact_mut(ROW_CACHE_BYTES))
        {
            if let Some(index) = index {
                let start = index * ROW_CACHE_BYTES;
                output.copy_from_slice(&fetched[start..start + ROW_CACHE_BYTES]);
            }
        }
        let mut cache = lock()?;
        for (row, data) in missing
            .into_iter()
            .zip(fetched.chunks_exact(ROW_CACHE_BYTES))
        {
            // A concurrent read may already have populated the same row.
            if cache.rows.contains_key(&row) {
                continue;
            }
            if cache.rows.len() == ROW_CACHE_CAPACITY {
                let evicted = cache
                    .order
                    .pop_front()
                    .expect("row cache has an eviction entry");
                cache.rows.remove(&evicted);
            }
            cache
                .rows
                .insert(row, data.try_into().expect("exact Engram row width"));
            cache.order.push_back(row);
        }
        Ok(())
    }

    fn read_uncached(&self, rows: &[u32], out: &mut [u8], threads: usize) -> io::Result<()> {
        use std::os::unix::fs::FileExt;
        let rb = self.map.row_bytes as usize;
        if out.len() < rows.len() * rb {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "engram out buffer too small",
            ));
        }
        let per = rows.len().div_ceil(threads.max(1)).max(1);
        std::thread::scope(|sc| {
            let hs: Vec<_> = rows
                .chunks(per)
                .zip(out[..rows.len() * rb].chunks_mut(per * rb))
                .map(|(rs, os)| {
                    sc.spawn(move || -> io::Result<()> {
                        let mut buf = AlignedBuf::new(2 * DIO_ALIGN as usize);
                        for (i, &r) in rs.iter().enumerate() {
                            let (o, _) = self.map.range(r)?;
                            let (a, n) = self.map.aligned_extent(r)?;
                            let b = buf.slice(n as usize);
                            let mut filled = 0usize;
                            while filled < b.len() {
                                let k = self.file.read_at(&mut b[filled..], a + filled as u64)?;
                                if k == 0 {
                                    break;
                                }
                                filled += k;
                            }
                            let s = (o - a) as usize;
                            if filled < s + rb {
                                return Err(io::Error::new(
                                    io::ErrorKind::UnexpectedEof,
                                    format!("engram row {r} not read (file too short?)"),
                                ));
                            }
                            os[i * rb..(i + 1) * rb].copy_from_slice(&b[s..s + rb]);
                        }
                        Ok(())
                    })
                })
                .collect();
            hs.into_iter().try_for_each(|h| {
                h.join()
                    .unwrap_or_else(|_| Err(io::Error::other("engram read thread panicked")))
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn eg() -> Engram {
        // 2 modules, ngram 4, 2 heads per order -> 6 columns per module
        let ncols = 6;
        Engram {
            layers: vec![1, 14],
            ngram_size: 4,
            heads_per_ngram: 2,
            head_dim: 256,
            layer_multipliers: vec![3, 5, 7, 11, 13, 17, 19, 23],
            head_offsets: (0..2 * ncols as u64).map(|c| c * 1000).collect(),
            head_vocab_sizes: (0..2 * ncols as u64)
                .map(|c| [997, 991, 983, 977, 971, 967][c as usize % 6])
                .collect(),
            vocab_size: 0,
            pad_token: 2,
            compressed_vocab: 50,
            token_map: (0..100u32).map(|t| t / 2).collect(),
        }
    }

    // straightforward re-statement of the rule, for the tests
    fn naive(eg: &Engram, e: usize, hist: &[i64], i: usize, pos: usize) -> Vec<u32> {
        let n = eg.ngram_size;
        let pad = eg.token_map[eg.pad_token as usize] as u64;
        let mut t = vec![0u64; n];
        let mut blocked = false;
        for s in 0..n {
            let c = if pos < s {
                DEAD
            } else {
                let tok = hist[i - s];
                if tok < 0 || tok as usize >= eg.token_map.len() {
                    DEAD
                } else {
                    eg.token_map[tok as usize] as i64
                }
            };
            blocked = blocked || c == DEAD;
            t[s] = if blocked { pad } else { c as u64 };
        }
        let m = &eg.layer_multipliers[e * n..(e + 1) * n];
        let nc = (n - 1) * eg.heads_per_ngram;
        let mut r = t[0].wrapping_mul(m[0]);
        let mut v = vec![];
        for o in 1..n {
            r ^= t[o].wrapping_mul(m[o]);
            for h in 0..eg.heads_per_ngram {
                let c = e * nc + (o - 1) * eg.heads_per_ngram + h;
                v.push((r % eg.head_vocab_sizes[c] + eg.head_offsets[c]) as u32);
            }
        }
        v
    }

    #[test]
    fn hash_matches_the_rule_with_history_and_start() {
        let e = eg();
        let toks = [10u32, 11, 40, 7, 99];
        for m in 0..2 {
            let rows = hash(&e, m, &toks, &[], 0, &[]);
            let hist: Vec<i64> = toks.iter().map(|&t| t as i64).collect();
            for i in 0..toks.len() {
                assert_eq!(rows[i], naive(&e, m, &hist, i, i), "module {m} token {i}");
            }
        }
        // the same tokens split into two calls (prev carries the history) give the same rows
        let a = hash(&e, 0, &toks, &[], 0, &[]);
        let b = hash(&e, 0, &toks[3..], &toks[..3], 3, &[]);
        assert_eq!(&a[3..], &b[..]);
    }

    /// Real header + kld-p0 tokens vs an independent reference file (tools/engram_hash_ref.py, own GGUF parse):
    /// DS41_REAL_SET = shard-1 `.gguf.hdr` (full, with token_map); DS41_ENGRAM_REF = the reference text. The ids are
    /// hashed in one call and in 3 chunks (history through `prev`): both must equal the reference.
    #[test]
    fn real_header_hash_matches_reference() {
        let (Ok(set), Ok(refp)) = (
            std::env::var("DS41_REAL_SET"),
            std::env::var("DS41_ENGRAM_REF"),
        ) else {
            eprintln!("skip: DS41_REAL_SET / DS41_ENGRAM_REF not set");
            return;
        };
        let cat = crate::ds41::Ds41Catalog::open(&set).expect("open set");
        let eg = &cat.hp.engram;
        let ids_txt = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/ds41/tok/kld-p0.ids"),
        )
        .unwrap();
        let toks: Vec<u32> = ids_txt
            .trim()
            .trim_matches(|c| c == '[' || c == ']')
            .split(',')
            .map(|v| v.trim().parse().unwrap())
            .collect();
        let refs = std::fs::read_to_string(&refp).unwrap();
        let mut want: Vec<Vec<Vec<u32>>> = vec![Vec::new(); eg.layers.len()];
        for l in refs.lines() {
            let v: Vec<u64> = l.split(' ').map(|x| x.parse().unwrap()).collect();
            want[v[0] as usize].push(v[2..].iter().map(|&x| x as u32).collect());
        }
        let n = want[0].len();
        let toks = &toks[..n];
        for (m, w) in want.iter().enumerate() {
            let whole = hash(eg, m, toks, &[], 0, &[]);
            assert_eq!(&whole, w, "module {m}: one call");
            let mut parts = Vec::new();
            for (a, b) in [(0usize, 7usize), (7, 700), (700, n)] {
                let prev = &toks[a.saturating_sub(eg.ngram_size - 1)..a];
                parts.extend(hash(eg, m, &toks[a..b], prev, a, &[]));
            }
            assert_eq!(&parts, w, "module {m}: chunked");
        }
        eprintln!(
            "engram hash: {} modules x {n} tokens identical to the reference",
            want.len()
        );
    }

    #[test]
    fn dead_token_blocks_longer_ngrams_and_image_is_dead() {
        let e = eg();
        let pad = e.token_map[e.pad_token as usize] as u64;
        // token 200 is out of the map: it and every n-gram reaching back over it use pad
        let r = hash(&e, 0, &[5, 200, 6], &[], 0, &[]);
        let r_img = hash(&e, 0, &[5, 9, 6], &[], 0, &[false, true, false]);
        assert_eq!(r[1], r_img[1], "out-of-map and image tokens hash alike");
        // token 2 sees token 1 dead: its 2-gram (and longer) uses (t0, pad, pad, pad)
        let m = &e.layer_multipliers[0..4];
        let t0 = e.token_map[6] as u64;
        let roll1 = t0.wrapping_mul(m[0]) ^ pad.wrapping_mul(m[1]);
        assert_eq!(
            r[2][0],
            (roll1 % e.head_vocab_sizes[0] + e.head_offsets[0]) as u32
        );
    }

    #[test]
    fn iq4_nl_row_dequant() {
        let mut blk = vec![0u8; 2 * IQ4_NL_BLOCK];
        // d = 1.0 (0x3c00), byte j = (j & 0xf) | ((15 - (j & 0xf)) << 4)
        for b in 0..2 {
            blk[b * 18] = 0x00;
            blk[b * 18 + 1] = 0x3c;
            for j in 0..16 {
                blk[b * 18 + 2 + j] = (j as u8) | ((15 - j as u8) << 4);
            }
        }
        let mut out = vec![0f32; 64];
        dequant_iq4_nl_row(&blk, &mut out);
        for j in 0..16 {
            assert_eq!(out[j], KVALUES_IQ4NL[j] as f32);
            assert_eq!(out[16 + j], KVALUES_IQ4NL[15 - j] as f32);
        }
    }

    #[test]
    fn row_map_extents_and_merging() {
        let m = RowMap::new(32, 256, 1_000_000);
        assert_eq!(m.row_bytes, 144);
        assert_eq!(m.range(0).unwrap(), (32, 144));
        assert!(m.range(1_000_000).is_err(), "out of range refused");
        // row 28: bytes 32 + 4032 .. 32 + 4176 straddle the 4096 boundary -> two pages
        assert_eq!(m.aligned_extent(28).unwrap(), (0, 8192));
        let p = plan_reads(&m, &[0, 1, 28, 1000, 1001]).unwrap();
        assert_eq!(p[0], (0, 8192), "rows 0, 1, 28 share pages 0-1");
        assert_eq!(p.len(), 2);
    }

    #[test]
    fn reader_reads_rows_and_fails_closed() {
        let dir = std::env::temp_dir().join(format!("ds41_engram_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("tab.bin");
        let rows = 3000u64;
        let base = 100u64;
        let mut data = vec![0u8; (base + rows * 144) as usize];
        for (i, v) in data.iter_mut().enumerate() {
            *v = (i * 7 % 251) as u8;
        }
        std::fs::write(&p, &data).unwrap();
        let mut r = Reader::open(&p, RowMap::new(base, 256, rows)).unwrap();
        let want = [0u32, 2999, 28, 29, 1500, 7];
        let mut out = vec![0u8; want.len() * 144];
        r.read_rows(&want, &mut out).unwrap();
        for (i, &w) in want.iter().enumerate() {
            let o = (base + w as u64 * 144) as usize;
            assert_eq!(
                &out[i * 144..(i + 1) * 144],
                &data[o..o + 144],
                "row {w} (direct {})",
                r.direct
            );
        }
        // the parallel reader returns the same bytes for any thread count
        for th in [1, 4, 16] {
            let mut op = vec![0u8; want.len() * 144];
            r.par().read_rows(&want, &mut op, th).unwrap();
            assert_eq!(op, out, "par threads {th}");
        }
        // Exercise shared decode readers with different orders and duplicate rows.
        r.decode_cache = Some(std::sync::Arc::new(std::sync::Mutex::new(
            DecodeCache::default(),
        )));
        for requested in [want.to_vec(), vec![28, 28, 2999, 7, 0, 1501]] {
            let mut plain = vec![0u8; requested.len() * 144];
            let mut cached = plain.clone();
            r.par().read_rows(&requested, &mut plain, 4).unwrap();
            r.par_decode()
                .read_rows(&requested, &mut cached, 4)
                .unwrap();
            assert_eq!(plain, cached);
        }
        let cache = r.decode_cache.as_ref().unwrap().lock().unwrap();
        assert_eq!(cache.hits, 5);
        assert_eq!(cache.misses, 7);
        drop(cache);
        assert!(r
            .par_decode()
            .read_rows(&[rows as u32], &mut [0; 144], 2)
            .is_err());
        // a row past the end of the file (but inside the map) is an error, not zeros
        let mut r2 = Reader::open(&p, RowMap::new(base, 256, rows + 100)).unwrap();
        let mut o2 = vec![0u8; 144];
        assert!(r2.read_rows(&[(rows + 50) as u32], &mut o2).is_err());
        assert!(r2
            .par()
            .read_rows(&[(rows + 50) as u32], &mut o2, 2)
            .is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
