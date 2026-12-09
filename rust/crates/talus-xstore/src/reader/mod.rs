//! Expert reader: O_DIRECT reads of expert parts into slot memory, behind [`ExpertReader`].
//!
//! Two backends share one request engine ([`Reader`]): raw io_uring ([`uring::UringBackend`], no external
//! crates) and a pread thread pool ([`pread::PreadBackend`]) for kernels or sandboxes without io_uring
//! (`io_uring_disabled`, container seccomp). [`open_best`] picks io_uring when it can be set up.
//!
//! O_DIRECT needs the file offset and length aligned to `dio_offset_align` and the memory to `dio_mem_align`
//! (statx `STATX_DIOALIGN`; the laptop/the desktop dm-crypt: 512/512, raw NVMe: 512/4). GGUF tensors are only 32-byte
//! aligned, and slot addresses are fixed by the kernels' `base + sid * part_bytes`, so each request is split:
//! an unaligned head and tail block go through a small aligned bounce buffer (≤ 2 blocks copied), the aligned
//! middle is read **directly into the slot** when its memory address is sector (512) aligned, else bounced in
//! chunks (a direct read into a sub-sector phase is legal but measured slower than bounce + copy). Expert data
//! at 512-aligned file offsets (GGUF `general.alignment` ≥ 512; part sizes are multiples of 512) reads fully
//! direct.
//! Large middles are split into `max_piece` chunks so one expert's read uses several queue slots (lower
//! single-miss latency). Any failed piece fails its whole request (the store fails closed).

pub mod pread;
pub mod uring;

use std::collections::VecDeque;
use std::fs::File;
use std::io;
use std::os::fd::{AsRawFd, RawFd};
use std::path::Path;

/// One read: `len` bytes at `offset` of file `file` (index in the [`FileSet`]) into `dst`.
#[derive(Clone, Copy, Debug)]
pub struct ReadReq {
    pub file: u32,
    pub offset: u64,
    pub len: u64,
    pub dst: *mut u8,
    pub tag: u64,
}

// SAFETY: a ReadReq is a plain description; the caller guarantees `dst..dst+len` stays valid and unaliased
// until the request completes (documented on `ExpertReader::submit`).
unsafe impl Send for ReadReq {}

/// A completed request: `err` = 0 or a positive errno.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReadDone {
    pub tag: u64,
    pub err: i32,
}

pub trait ExpertReader: Send {
    /// Queue requests.
    ///
    /// # Safety
    /// Every `dst..dst+len` must stay valid, writable and untouched by others until its completion is reaped.
    unsafe fn submit(&mut self, reqs: &[ReadReq]) -> io::Result<()>;
    /// Reap completed requests; blocks until at least `min` are available (or nothing is in flight).
    fn reap(&mut self, min: usize, out: &mut Vec<ReadDone>) -> io::Result<()>;
    /// Requests submitted and not yet reaped.
    fn pending(&self) -> usize;
    fn name(&self) -> &'static str;
}

/// O_DIRECT alignment requirements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DioAlign {
    pub offset: u32,
    pub mem: u32,
}

/// The files experts are read from, opened O_DIRECT (or buffered where O_DIRECT is unsupported, e.g. tmpfs).
pub struct FileSet {
    files: Vec<File>,
    pub align: DioAlign,
    pub direct: bool,
    /// Read directly into the destination only when its address is aligned to this (performance rule, default
    /// the logical block size `align.offset`; the hard O_DIRECT requirement is `align.mem`). Otherwise the
    /// middle is bounced. Measured (notes §5): a destination at a sub-sector phase (e.g. 480) is legal with
    /// DIOALIGN mem 4 but 1.85x slower; 512-aligned destinations read at full speed.
    pub direct_mem_align: u32,
}

/// statx(STATX_DIOALIGN): (dio_mem_align, dio_offset_align), None when the filesystem does not report it.
pub fn dio_align_of(f: &File) -> Option<DioAlign> {
    const STATX_DIOALIGN: u32 = 0x2000;
    let mut buf = [0u8; 256];
    // SAFETY: statx writes at most 256 bytes into buf; the empty path with AT_EMPTY_PATH refers to the fd.
    let r = unsafe {
        libc::syscall(
            libc::SYS_statx,
            f.as_raw_fd(),
            c"".as_ptr(),
            libc::AT_EMPTY_PATH,
            STATX_DIOALIGN,
            buf.as_mut_ptr(),
        )
    };
    if r != 0 {
        return None;
    }
    let rd = |o: usize| u32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]);
    let (mask, mem, off) = (rd(0), rd(152), rd(156));
    (mask & STATX_DIOALIGN != 0 && off > 0).then_some(DioAlign {
        offset: off,
        mem: mem.max(1),
    })
}

impl FileSet {
    /// Open read-only with O_DIRECT. Falls back to buffered reads (alignment 1) only when `allow_buffered` and
    /// the filesystem rejects O_DIRECT.
    pub fn open<P: AsRef<Path>>(paths: &[P], allow_buffered: bool) -> io::Result<Self> {
        use std::os::unix::fs::OpenOptionsExt;
        let mut files = Vec::new();
        let mut align = DioAlign { offset: 1, mem: 1 };
        let mut direct = true;
        for p in paths {
            let f = match std::fs::OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_DIRECT)
                .open(p)
            {
                Ok(f) => f,
                Err(e) if allow_buffered && e.raw_os_error() == Some(libc::EINVAL) => {
                    direct = false;
                    std::fs::File::open(p)?
                }
                Err(e) => return Err(e),
            };
            let a = if direct {
                dio_align_of(&f).unwrap_or(DioAlign {
                    offset: 4096,
                    mem: 4096,
                })
            } else {
                align
            };
            align = DioAlign {
                offset: align.offset.max(a.offset),
                mem: align.mem.max(a.mem),
            };
            files.push(f);
        }
        if !direct {
            align = DioAlign { offset: 1, mem: 1 };
        }
        Ok(FileSet {
            files,
            align,
            direct,
            direct_mem_align: align.offset.max(align.mem),
        })
    }

    pub fn fd(&self, i: u32) -> RawFd {
        self.files[i as usize].as_raw_fd()
    }
    pub fn len(&self) -> usize {
        self.files.len()
    }
    pub fn is_empty(&self) -> bool {
        self.files.is_empty()
    }
    pub fn size(&self, i: u32) -> io::Result<u64> {
        Ok(self.files[i as usize].metadata()?.len())
    }
}

/// A page-aligned heap buffer (bounce buffers, test/bench pools).
pub struct AlignedBuf {
    ptr: *mut u8,
    len: usize,
    layout: std::alloc::Layout,
}

// SAFETY: owns its allocation exclusively.
unsafe impl Send for AlignedBuf {}

impl AlignedBuf {
    pub fn new(len: usize, align: usize) -> Self {
        let layout =
            std::alloc::Layout::from_size_align(len.max(1), align.max(1)).expect("buffer layout");
        // SAFETY: non-zero size, valid layout; zeroed so reads of unfilled bytes are defined.
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!ptr.is_null(), "out of memory for {len} bytes");
        AlignedBuf { ptr, len, layout }
    }
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: ptr..ptr+len is our zero-initialised allocation.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        // SAFETY: allocated with this layout in new().
        unsafe { std::alloc::dealloc(self.ptr, self.layout) }
    }
}

/// What a backend executes: read `len` bytes at `off` of `fd` into `buf`; completes with `(id, res)`.
pub trait Backend: Send {
    /// Queue one read (not yet submitted).
    fn push(&mut self, id: u64, fd: RawFd, off: u64, len: u32, buf: *mut u8) -> io::Result<()>;
    /// Submit queued reads and collect completions, blocking until at least `min` are available.
    fn submit_and_wait(&mut self, min: usize, out: &mut Vec<(u64, i32)>) -> io::Result<()>;
    fn name(&self) -> &'static str;
}

#[derive(Clone, Copy, Debug)]
struct Bounce {
    skip: u32,
    copy: u32,
    dst: *mut u8,
}

#[derive(Clone, Copy, Debug)]
struct Piece {
    req: u32,
    file: u32,
    off: u64,
    len: u32,
    /// bytes that must arrive (short reads past EOF are fine beyond this)
    needed: u32,
    done: u32,
    target: *mut u8,
    bounce: Option<Bounce>,
    buf: u32,
}

#[derive(Clone, Copy, Debug)]
struct ReqState {
    tag: u64,
    remaining: u32,
    err: i32,
}

/// Counters for the benchmark and the integration metrics.
#[derive(Clone, Copy, Debug, Default)]
pub struct ReaderStats {
    pub requests: u64,
    pub pieces: u64,
    pub direct_bytes: u64,
    pub bounce_bytes: u64,
    pub copied_bytes: u64,
    pub resubmits: u64,
}

/// The request engine shared by both backends.
pub struct Reader<B: Backend> {
    files: FileSet,
    backend: B,
    qd: usize,
    max_piece: u32,
    reqs: Vec<ReqState>,
    free_reqs: Vec<u32>,
    pieces: Vec<Piece>,
    free_pieces: Vec<u32>,
    queue: VecDeque<u32>,
    inflight: usize,
    bufs: Vec<AlignedBuf>,
    free_bufs: Vec<u32>,
    pending: usize,
    cq: Vec<(u64, i32)>,
    ready: Vec<ReadDone>,
    pub stats: ReaderStats,
}

// SAFETY: raw pointers inside pieces refer to caller memory pinned until completion (submit's contract) and to
// our own bounce buffers; the reader is used from one thread at a time.
unsafe impl<B: Backend> Send for Reader<B> {}

const NOBUF: u32 = u32::MAX;

impl<B: Backend> Reader<B> {
    /// `qd` = reads in flight at once; `max_piece` = largest single read (rounded to the alignment).
    pub fn new(files: FileSet, backend: B, qd: usize, max_piece: usize) -> Self {
        let a = files.align.offset.max(4096) as usize;
        let mp = (max_piece.max(a) / a * a).min(1 << 30) as u32;
        Reader {
            files,
            backend,
            qd: qd.max(1),
            max_piece: mp,
            reqs: Vec::new(),
            free_reqs: Vec::new(),
            pieces: Vec::new(),
            free_pieces: Vec::new(),
            queue: VecDeque::new(),
            inflight: 0,
            bufs: Vec::new(),
            free_bufs: Vec::new(),
            pending: 0,
            cq: Vec::new(),
            ready: Vec::new(),
            stats: ReaderStats::default(),
        }
    }

    pub fn files(&self) -> &FileSet {
        &self.files
    }

    fn new_piece(&mut self, p: Piece) {
        let id = match self.free_pieces.pop() {
            Some(i) => {
                self.pieces[i as usize] = p;
                i
            }
            None => {
                self.pieces.push(p);
                (self.pieces.len() - 1) as u32
            }
        };
        self.queue.push_back(id);
        self.reqs[p.req as usize].remaining += 1;
        self.stats.pieces += 1;
    }

    /// Split one request into aligned pieces.
    fn plan(&mut self, ri: u32, r: &ReadReq) {
        let a = self.files.align.offset as u64;
        let m = self.files.align.mem as u64;
        let (off, end) = (r.offset, r.offset + r.len);
        let bounce_piece = |s: &mut Self, blk: u64, skip: u64, copy: u64, dst: *mut u8| {
            let len = (skip + copy).div_ceil(a) * a;
            s.stats.bounce_bytes += len;
            s.new_piece(Piece {
                req: ri,
                file: r.file,
                off: blk,
                len: len as u32,
                needed: (skip + copy) as u32,
                done: 0,
                target: std::ptr::null_mut(),
                bounce: Some(Bounce {
                    skip: skip as u32,
                    copy: copy as u32,
                    dst,
                }),
                buf: NOBUF,
            });
        };
        if r.len == 0 {
            return;
        }
        if a == 1 && m == 1 {
            // buffered file: plain chunks
            let mut c = off;
            while c < end {
                let n = (end - c).min(self.max_piece as u64);
                // SAFETY: c - off < len, inside the caller's buffer.
                let t = unsafe { r.dst.add((c - off) as usize) };
                self.stats.direct_bytes += n;
                self.new_piece(Piece {
                    req: ri,
                    file: r.file,
                    off: c,
                    len: n as u32,
                    needed: n as u32,
                    done: 0,
                    target: t,
                    bounce: None,
                    buf: NOBUF,
                });
                c += n;
            }
            return;
        }
        let a0 = off / a * a;
        let mut cur = off;
        if off % a != 0 {
            let blk_end = a0 + a;
            let copy = blk_end.min(end) - off;
            bounce_piece(self, a0, off - a0, copy, r.dst);
            cur = blk_end.min(end);
        }
        if cur >= end {
            return;
        }
        let tail0 = end / a * a;
        let mid_end = if end % a != 0 { tail0 } else { end };
        if mid_end > cur {
            // SAFETY: cur - off < len.
            let dmid = unsafe { r.dst.add((cur - off) as usize) };
            // direct only into sector-aligned memory: a direct read into a buffer at a sub-sector phase is legal
            // with DIOALIGN mem 4 but measured 1.85x slower (2.52 vs 1.36 ms for 8.56 MiB); bouncing in max_piece
            // chunks overlaps the copies with the reads (1.82-1.90 ms). See notes §5.
            let direct = (dmid as u64).is_multiple_of(m.max(self.files.direct_mem_align as u64));
            let chunk = self.max_piece as u64;
            let mut c = cur;
            while c < mid_end {
                let n = (mid_end - c).min(chunk);
                // SAFETY: c - off < len.
                let t = unsafe { r.dst.add((c - off) as usize) };
                if direct {
                    self.stats.direct_bytes += n;
                    self.new_piece(Piece {
                        req: ri,
                        file: r.file,
                        off: c,
                        len: n as u32,
                        needed: n as u32,
                        done: 0,
                        target: t,
                        bounce: None,
                        buf: NOBUF,
                    });
                } else {
                    bounce_piece(self, c, 0, n, t);
                }
                c += n;
            }
        }
        if end % a != 0 && tail0 >= cur {
            // SAFETY: tail0 - off < len.
            let t = unsafe { r.dst.add((tail0 - off) as usize) };
            bounce_piece(self, tail0, 0, end - tail0, t);
        }
    }

    fn pump(&mut self) -> io::Result<()> {
        while self.inflight < self.qd {
            let Some(&pi) = self.queue.front() else { break };
            let mut p = self.pieces[pi as usize];
            if p.bounce.is_some() && p.buf == NOBUF {
                let bi = match self.free_bufs.pop() {
                    Some(b) => b,
                    None => {
                        let a =
                            self.files.align.offset.max(self.files.align.mem).max(4096) as usize;
                        self.bufs
                            .push(AlignedBuf::new(self.max_piece as usize + a, a));
                        (self.bufs.len() - 1) as u32
                    }
                };
                p.buf = bi;
                p.target = self.bufs[bi as usize].as_mut_ptr();
                self.pieces[pi as usize] = p;
            }
            self.queue.pop_front();
            // SAFETY: done < len; target..target+len is the caller's slot or our bounce buffer.
            let t = unsafe { p.target.add(p.done as usize) };
            self.backend.push(
                pi as u64,
                self.files.fd(p.file),
                p.off + p.done as u64,
                p.len - p.done,
                t,
            )?;
            self.inflight += 1;
        }
        Ok(())
    }

    fn complete_piece(&mut self, pi: u32, res: i32, out: &mut Vec<ReadDone>) {
        self.inflight -= 1;
        let mut p = self.pieces[pi as usize];
        let ri = p.req as usize;
        if res == -libc::EAGAIN || res == -libc::EINTR {
            self.stats.resubmits += 1;
            self.queue.push_front(pi);
            return;
        }
        let mut err = 0;
        if res < 0 {
            err = -res;
        } else {
            p.done += res as u32;
            if p.done < p.needed {
                let a = self.files.align.offset;
                if res > 0 && (res as u32).is_multiple_of(a) && p.done < p.len {
                    self.stats.resubmits += 1;
                    self.pieces[pi as usize] = p;
                    self.queue.push_front(pi);
                    return;
                }
                err = libc::EIO;
            }
        }
        if err == 0 {
            if let Some(b) = p.bounce {
                // SAFETY: the bounce buffer holds `needed` valid bytes; dst..dst+copy is the caller's slot.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        p.target.add(b.skip as usize),
                        b.dst,
                        b.copy as usize,
                    )
                };
                self.stats.copied_bytes += b.copy as u64;
            }
        }
        if p.buf != NOBUF {
            self.free_bufs.push(p.buf);
        }
        self.free_pieces.push(pi);
        let r = &mut self.reqs[ri];
        if err != 0 && r.err == 0 {
            r.err = err;
        }
        r.remaining -= 1;
        if r.remaining == 0 {
            out.push(ReadDone {
                tag: r.tag,
                err: r.err,
            });
            self.free_reqs.push(ri as u32);
            self.pending -= 1;
        }
    }
}

impl<B: Backend> ExpertReader for Reader<B> {
    unsafe fn submit(&mut self, reqs: &[ReadReq]) -> io::Result<()> {
        for r in reqs {
            if r.file as usize >= self.files.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "bad file index",
                ));
            }
            let st = ReqState {
                tag: r.tag,
                remaining: 0,
                err: 0,
            };
            let ri = match self.free_reqs.pop() {
                Some(i) => {
                    self.reqs[i as usize] = st;
                    i
                }
                None => {
                    self.reqs.push(st);
                    (self.reqs.len() - 1) as u32
                }
            };
            self.pending += 1;
            self.stats.requests += 1;
            self.plan(ri, r);
            if self.reqs[ri as usize].remaining == 0 {
                // zero-length request: done at the next reap
                self.ready.push(ReadDone { tag: r.tag, err: 0 });
                self.free_reqs.push(ri);
                self.pending -= 1;
            }
        }
        self.pump()
    }

    fn reap(&mut self, min: usize, out: &mut Vec<ReadDone>) -> io::Result<()> {
        let start = out.len();
        out.append(&mut self.ready);
        let mut cq = std::mem::take(&mut self.cq);
        loop {
            for (id, res) in cq.drain(..) {
                self.complete_piece(id as u32, res, out);
            }
            self.pump()?;
            let block = out.len() - start < min && self.inflight > 0;
            self.backend.submit_and_wait(usize::from(block), &mut cq)?;
            if cq.is_empty() {
                break;
            }
        }
        self.cq = cq;
        Ok(())
    }

    fn pending(&self) -> usize {
        self.pending
    }
    fn name(&self) -> &'static str {
        self.backend.name()
    }
}

/// Which backend [`open_best`] chose.
pub enum AnyReader {
    Uring(Reader<uring::UringBackend>),
    Pread(Reader<pread::PreadBackend>),
}

impl AnyReader {
    pub fn stats(&self) -> ReaderStats {
        match self {
            AnyReader::Uring(r) => r.stats,
            AnyReader::Pread(r) => r.stats,
        }
    }
    pub fn files(&self) -> &FileSet {
        match self {
            AnyReader::Uring(r) => r.files(),
            AnyReader::Pread(r) => r.files(),
        }
    }
}

impl ExpertReader for AnyReader {
    unsafe fn submit(&mut self, reqs: &[ReadReq]) -> io::Result<()> {
        // SAFETY: forwarded contract.
        unsafe {
            match self {
                AnyReader::Uring(r) => r.submit(reqs),
                AnyReader::Pread(r) => r.submit(reqs),
            }
        }
    }
    fn reap(&mut self, min: usize, out: &mut Vec<ReadDone>) -> io::Result<()> {
        match self {
            AnyReader::Uring(r) => r.reap(min, out),
            AnyReader::Pread(r) => r.reap(min, out),
        }
    }
    fn pending(&self) -> usize {
        match self {
            AnyReader::Uring(r) => r.pending(),
            AnyReader::Pread(r) => r.pending(),
        }
    }
    fn name(&self) -> &'static str {
        match self {
            AnyReader::Uring(r) => r.name(),
            AnyReader::Pread(r) => r.name(),
        }
    }
}

/// Reader kind selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReaderKind {
    Auto,
    Uring,
    Pread,
}

/// Open a reader: io_uring if available (and asked), else the pread pool.
pub fn open_best(
    files: FileSet,
    kind: ReaderKind,
    qd: usize,
    max_piece: usize,
) -> io::Result<AnyReader> {
    if kind != ReaderKind::Pread {
        match uring::UringBackend::new((qd * 2).max(8) as u32) {
            Ok(b) => return Ok(AnyReader::Uring(Reader::new(files, b, qd, max_piece))),
            Err(e) if kind == ReaderKind::Uring => return Err(e),
            Err(_) => {}
        }
    }
    Ok(AnyReader::Pread(Reader::new(
        files,
        pread::PreadBackend::new(qd),
        qd,
        max_piece,
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::XorShift;
    use std::io::Write;

    pub(crate) fn pattern(x: u64) -> u8 {
        (x.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56) as u8
    }

    pub(crate) fn test_file(name: &str, len: usize) -> std::path::PathBuf {
        let dir = std::env::var_os("TMPDIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let p = dir.join(format!("xstore-{name}-{}", std::process::id()));
        let mut f = File::create(&p).unwrap();
        let v: Vec<u8> = (0..len as u64).map(pattern).collect();
        f.write_all(&v).unwrap();
        f.sync_all().unwrap();
        p
    }

    fn exercise(kind: ReaderKind, align_override: Option<DioAlign>) {
        let len = 3 << 20;
        let p = test_file(
            &format!("rd{kind:?}{}", align_override.map(|a| a.mem).unwrap_or(0)),
            len + 777,
        );
        let mut fs = FileSet::open(&[&p], true).unwrap();
        if let Some(a) = align_override {
            if fs.direct {
                fs.align = DioAlign {
                    offset: fs.align.offset.max(a.offset),
                    mem: fs.align.mem.max(a.mem),
                };
            }
        }
        let mut rd = match open_best(fs, kind, 4, 64 << 10) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("skip {kind:?}: {e}");
                return;
            }
        };
        let mut r = XorShift::new(7);
        let mut dst = AlignedBuf::new(len + 8192, 4096);
        for round in 0..40 {
            let mut reqs = Vec::new();
            let mut cursor = r.below(64) as usize; // memory phase
            for t in 0..(1 + r.below(6)) {
                let n = 1 + r.below(if round % 3 == 0 { 300_000 } else { 9000 });
                let off = r.below((len as u64 + 777) - n);
                if cursor + n as usize > dst.len() {
                    break;
                }
                // SAFETY: cursor + n <= dst.len().
                let d = unsafe { dst.as_mut_ptr().add(cursor) };
                reqs.push((
                    ReadReq {
                        file: 0,
                        offset: off,
                        len: n,
                        dst: d,
                        tag: t,
                    },
                    cursor,
                ));
                cursor += n as usize + r.below(100) as usize;
            }
            let only: Vec<ReadReq> = reqs.iter().map(|x| x.0).collect();
            // SAFETY: disjoint ranges of dst, alive until reaped below.
            unsafe { rd.submit(&only).unwrap() };
            let mut done = Vec::new();
            while done.len() < only.len() {
                rd.reap(only.len() - done.len(), &mut done).unwrap();
            }
            assert_eq!(rd.pending(), 0);
            for d in &done {
                assert_eq!(d.err, 0);
            }
            let s = dst.as_slice();
            for (q, cur) in &reqs {
                for i in 0..q.len as usize {
                    assert_eq!(
                        s[cur + i],
                        pattern(q.offset + i as u64),
                        "{kind:?} round {round} req {} byte {i}",
                        q.tag
                    );
                }
            }
        }
        let st = match &rd {
            AnyReader::Uring(r) => r.stats,
            AnyReader::Pread(r) => r.stats,
        };
        eprintln!("{} {:?}: {:?}", rd.name(), rd.files().align, st);
        std::fs::remove_file(p).ok();
    }

    #[test]
    fn pread_reads_exact_bytes() {
        exercise(ReaderKind::Pread, None);
        exercise(
            ReaderKind::Pread,
            Some(DioAlign {
                offset: 512,
                mem: 4096,
            }),
        );
    }

    #[test]
    fn uring_reads_exact_bytes() {
        exercise(ReaderKind::Uring, None);
        exercise(
            ReaderKind::Uring,
            Some(DioAlign {
                offset: 4096,
                mem: 512,
            }),
        );
    }

    #[test]
    fn read_error_fails_closed() {
        let p = test_file("err", 8192);
        let fs = FileSet::open(&[&p], true).unwrap();
        let mut rd = open_best(fs, ReaderKind::Pread, 2, 4096).unwrap();
        let mut dst = AlignedBuf::new(1 << 16, 4096);
        // read far past EOF: short read with nothing needed delivered -> EIO
        let req = ReadReq {
            file: 0,
            offset: 1 << 20,
            len: 4096,
            dst: dst.as_mut_ptr(),
            tag: 9,
        };
        // SAFETY: dst outlives the request.
        unsafe { rd.submit(&[req]).unwrap() };
        let mut done = Vec::new();
        rd.reap(1, &mut done).unwrap();
        assert_eq!(
            done,
            vec![ReadDone {
                tag: 9,
                err: libc::EIO
            }]
        );
        std::fs::remove_file(p).ok();
    }
}
