//! Device↔host miss-ring protocol: host service + a mock device that mirrors what the HIP side will do.
//!
//! Shared memory (on gfx1151: one `hipHostMalloc(Mapped|Coherent)` block; here plain atomics):
//! * `slot_of[key]` ([`crate::store::SlotTable`]): written by the host only, read by the remap kernel.
//! * a record ring (SPSC, device→host): one record **per routed layer call**, hit or miss, carrying the layer's
//!   unique-expert bitmap (the host needs every touch for ARC recency, not just misses), the raw ids when there
//!   are at most [`MAX_IDS`] (decode windows), the lookahead router's ids for the next layer (prefetch), a
//!   `miss` flag and the call site.
//! * per call site: a gate word, `sids[MAX_IDS]` (patched by the host for decode) and `emap[n_expert]` (expert →
//!   slot for the layer's unique experts; prefill re-reads it in a second remap pass after the wait).
//!
//! Device sequence per routed layer (`tk_expert_remap`, then `hipStreamWaitValue32(gate, 1, EQ)`):
//! 1. `sids[i] = slot_of[eids[i]]`; any -1 → miss.
//! 2. `gate = miss ? 0 : 1` (system-scope store), then publish the record (system-scope release of `seq`).
//! 3. The stream waits for `gate == 1`: all-hit layers pass at once; a constant wait value, so the wait node is
//!    capturable in the decode graph (waitprobe: 8.3 µs p50 round trip inside a graph).
//! 4. After the wait: decode uses the host-patched `sids`; prefill runs `remap2` (`sids[i] = emap[eids[i]]`).
//!
//! Host sequence per record (in order): end the previous layer (its kernels finished: the device posted a
//! later record), issue lookahead prefetches into spare slots, run the store lookup (recency for every touch;
//! admission/eviction only for misses, while the device is blocked), read missing experts, publish `slot_of`,
//! write `emap`/`sids`, release the gate. A no-miss record must resolve to all hits on the host too; anything
//! else is a protocol violation and fails closed.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicI32, AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::layout::Layout;
use crate::reader::{AlignedBuf, ExpertReader, ReadDone, ReadReq};
use crate::store::{ExpertStore, LayerOut, Load, LoadKind, SlotTable};
use crate::{Result, StoreError};

pub const MAX_IDS: usize = 64;
pub const MAX_AHEAD: usize = 32;
pub const MAX_EXPERTS: usize = 512;
pub const RING_CAP: u32 = 256;

pub const PHASE_DECODE: u8 = 0;
pub const PHASE_PREFILL: u8 = 1;

/// One record (plain data; published by the slot's `seq`). `#[repr(C)]`: the HIP remap kernel writes the same
/// layout (src/kernels/cuda/xstore_remap.cu, `XsBody`, 272 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Body {
    pub layer: u16,
    pub site: u16,
    pub phase: u8,
    pub miss: u8,
    pub n_ids: u16,
    pub n_ahead: u16,
    pub ahead_layer: u16,
    pub _pad: u32,
    pub bitmap: [u64; MAX_EXPERTS / 64],
    pub ids: [u16; MAX_IDS],
    pub ahead: [u16; MAX_AHEAD],
}

impl Default for Body {
    fn default() -> Self {
        Body {
            layer: 0,
            site: 0,
            phase: 0,
            miss: 0,
            n_ids: 0,
            n_ahead: 0,
            ahead_layer: 0,
            _pad: 0,
            bitmap: [0; MAX_EXPERTS / 64],
            ids: [0; MAX_IDS],
            ahead: [0; MAX_AHEAD],
        }
    }
}

#[repr(C)]
struct RingSlot {
    seq: AtomicU32,
    _pad: u32,
    body: UnsafeCell<Body>,
}

/// Per call site words (`XsSite`, 2368 bytes). The gate sits on its own 64-byte line.
#[repr(C)]
pub struct Site {
    pub gate: AtomicU32,
    /// device: the last record at this site missed (the prefill remap2 pass then reads `emap`, else `slot_of`)
    pub miss: AtomicU32,
    _pad: [u32; 14],
    pub sids: [AtomicI32; MAX_IDS],
    pub emap: [AtomicI32; MAX_EXPERTS],
}

/// Block header (`XsHeader`, 192 bytes): host and device counters on separate lines.
#[repr(C)]
struct Header {
    /// host: records consumed (device flow control)
    tail: AtomicU32,
    _p0: [u32; 15],
    /// device: records produced (the HIP producer's counter; the mock keeps its own in [`DeviceTx`])
    head: AtomicU32,
    _p1: [u32; 15],
    stop: AtomicU32,
    /// host failed: gates are open and `sids`/`emap` point at slot 0; the device must not trust its output
    failed: AtomicU32,
    n_sites: u32,
    magic: u32,
    _p2: [u32; 12],
}

pub const BLOCK_MAGIC: u32 = 0x5853_5231; // "XSR1"
const HDR_BYTES: usize = 192;
const SLOT_BYTES: usize = 280;
const SITE_BYTES: usize = 2368;
const _: () = assert!(std::mem::size_of::<Body>() == 272);
const _: () = assert!(std::mem::size_of::<RingSlot>() == SLOT_BYTES);
const _: () = assert!(std::mem::size_of::<Site>() == SITE_BYTES);
const _: () = assert!(std::mem::size_of::<Header>() == HDR_BYTES);
const RING_OFF: usize = HDR_BYTES;
const SITES_OFF: usize = RING_OFF + RING_CAP as usize * SLOT_BYTES;

struct HeapBlock(#[allow(dead_code)] AlignedBuf);
// SAFETY: plain memory owned for the block's lifetime; access is through atomics / the SPSC protocol.
unsafe impl Send for HeapBlock {}
unsafe impl Sync for HeapBlock {}

/// The shared block: one contiguous `#[repr(C)]` region `[Header | RING_CAP × RingSlot | n_sites × Site]`, on the
/// heap ([`Shared::new`], CPU tests) or in caller memory ([`Shared::from_raw`], a host-coherent device-mapped
/// allocation the HIP kernels see at the same offsets).
pub struct Shared {
    base: *mut u8,
    n_sites: usize,
    _own: Arc<dyn Send + Sync>,
}

// SAFETY: ring bodies are written by the single producer before the Release store of `seq` and read by the single
// consumer after the Acquire load, and not rewritten before the consumer advances `tail` (SPSC protocol); everything
// else is atomics. The memory is kept alive by `_own`.
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

impl Shared {
    /// Bytes of a block with `n_sites` call sites.
    pub const fn block_bytes(n_sites: usize) -> usize {
        SITES_OFF + n_sites * SITE_BYTES
    }
    /// Byte offset of the ring slots (device-side layout check).
    pub const fn ring_offset() -> usize {
        RING_OFF
    }
    /// Byte offset of site 0.
    pub const fn sites_offset() -> usize {
        SITES_OFF
    }
    pub const fn site_bytes() -> usize {
        SITE_BYTES
    }
    /// Byte offset of `sids` inside a site.
    pub const fn site_sids_offset() -> usize {
        std::mem::offset_of!(Site, sids)
    }

    pub fn new(n_sites: usize) -> Arc<Self> {
        let mut buf = AlignedBuf::new(Self::block_bytes(n_sites), 4096);
        let p = buf.as_mut_ptr();
        // SAFETY: fresh zeroed allocation of the right size, kept alive by the owner.
        unsafe { Self::from_raw(p, buf.len(), n_sites, Arc::new(HeapBlock(buf))) }
    }

    /// A block over caller memory, initialised (gates open, sids/emap -1, counters 0).
    ///
    /// # Safety
    /// `ptr` must be 64-byte aligned, valid for `bytes` ≥ [`Shared::block_bytes`] for as long as `owner` lives,
    /// and only accessed through this protocol afterwards.
    pub unsafe fn from_raw(
        ptr: *mut u8,
        bytes: usize,
        n_sites: usize,
        owner: Arc<dyn Send + Sync>,
    ) -> Arc<Self> {
        assert!(bytes >= Self::block_bytes(n_sites) && (ptr as usize).is_multiple_of(64));
        // SAFETY: caller contract.
        unsafe { std::ptr::write_bytes(ptr, 0, Self::block_bytes(n_sites)) };
        // SAFETY: header at offset 0 of the zeroed block; no references exist yet.
        unsafe {
            let h = ptr as *mut Header;
            (*h).n_sites = n_sites as u32;
            (*h).magic = BLOCK_MAGIC;
        }
        let sh = Shared {
            base: ptr,
            n_sites,
            _own: owner,
        };
        for s in sh.sites() {
            s.gate.store(1, Ordering::Relaxed);
            for x in s.sids.iter().chain(s.emap.iter()) {
                x.store(-1, Ordering::Relaxed);
            }
        }
        std::sync::atomic::fence(Ordering::SeqCst);
        Arc::new(sh)
    }

    fn hdr(&self) -> &Header {
        // SAFETY: the header is at offset 0; its non-atomic fields are only written in `from_raw`.
        unsafe { &*(self.base as *const Header) }
    }
    fn slot(&self, i: u32) -> &RingSlot {
        // SAFETY: in bounds (i % RING_CAP).
        unsafe {
            &*(self
                .base
                .add(RING_OFF + (i % RING_CAP) as usize * SLOT_BYTES)
                as *const RingSlot)
        }
    }
    /// The call sites.
    pub fn sites(&self) -> &[Site] {
        // SAFETY: n_sites sites at SITES_OFF.
        unsafe { std::slice::from_raw_parts(self.base.add(SITES_OFF) as *const Site, self.n_sites) }
    }
    /// Host address of the block (the device sees the same layout at its mapped address).
    pub fn as_ptr(&self) -> *mut u8 {
        self.base
    }
    pub fn n_sites(&self) -> usize {
        self.n_sites
    }
    pub fn stop(&self) {
        self.hdr().stop.store(1, Ordering::Release);
    }
    pub fn stopped(&self) -> bool {
        self.hdr().stop.load(Ordering::Acquire) != 0
    }
    pub fn failed(&self) -> bool {
        self.hdr().failed.load(Ordering::Acquire) != 0
    }
    /// Records the device has produced (HIP producer only).
    pub fn device_head(&self) -> u32 {
        self.hdr().head.load(Ordering::Acquire)
    }
    /// Records the host has consumed.
    pub fn host_tail(&self) -> u32 {
        self.hdr().tail.load(Ordering::Acquire)
    }

    /// Host failure: never leave the device blocked. Every `sids`/`emap` entry is set to slot 0 (a valid address,
    /// garbage data), every gate opened, then `failed` raised; the remap kernel sees `failed` and stops posting
    /// and waiting. The engine must check [`Shared::failed`] after each step and discard the output (fail closed).
    pub fn fail_open(&self) {
        for s in self.sites() {
            for x in s.sids.iter().chain(s.emap.iter()) {
                x.store(0, Ordering::Relaxed);
            }
        }
        self.hdr().failed.store(1, Ordering::Release);
        for s in self.sites() {
            s.gate.store(1, Ordering::Release);
        }
    }

    /// Host side: take the next record if published.
    pub fn poll(&self) -> Option<Body> {
        let h = self.hdr();
        let t = h.tail.load(Ordering::Relaxed);
        let s = self.slot(t);
        if s.seq.load(Ordering::Acquire) != t.wrapping_add(1) {
            return None;
        }
        // SAFETY: published (Acquire above) and not overwritten until we advance tail.
        let b = unsafe { std::ptr::read_volatile(s.body.get()) };
        h.tail.store(t.wrapping_add(1), Ordering::Release);
        Some(b)
    }

    fn poll_empty(&self) -> bool {
        let t = self.hdr().tail.load(Ordering::Relaxed);
        self.slot(t).seq.load(Ordering::Acquire) != t.wrapping_add(1)
    }
}

/// Device producer state (the device keeps its record counter in device memory).
pub struct DeviceTx {
    head: u32,
}

impl DeviceTx {
    pub fn new() -> Self {
        DeviceTx { head: 0 }
    }
    /// Publish one record (blocks while the ring is full).
    pub fn post(&mut self, sh: &Shared, b: &Body) {
        let i = self.head;
        while i.wrapping_sub(sh.hdr().tail.load(Ordering::Acquire)) >= RING_CAP {
            std::hint::spin_loop();
        }
        let s = sh.slot(i);
        // SAFETY: the consumer finished with this slot (tail passed it); we are the only producer.
        unsafe { *s.body.get() = *b };
        s.seq.store(i.wrapping_add(1), Ordering::Release);
        self.head = i.wrapping_add(1);
    }
}

impl Default for DeviceTx {
    fn default() -> Self {
        Self::new()
    }
}

/// Executes loads: real reads into pool memory, or an instant simulation.
pub trait LoadExec: Send {
    fn start(&mut self, store: &ExpertStore, loads: &[Load]) -> Result<()>;
    /// Reap finished loads (`block`: wait for at least one if any is pending).
    fn reap(&mut self, block: bool, done: &mut Vec<(Load, i32)>) -> Result<()>;
    fn pending(&self) -> usize;
}

/// Completes every load at once (trace replay through the protocol).
#[derive(Default)]
pub struct InstantExec {
    q: Vec<Load>,
    pub started: u64,
}

impl LoadExec for InstantExec {
    fn start(&mut self, _: &ExpertStore, loads: &[Load]) -> Result<()> {
        self.started += loads.len() as u64;
        self.q.extend_from_slice(loads);
        Ok(())
    }
    fn reap(&mut self, _: bool, done: &mut Vec<(Load, i32)>) -> Result<()> {
        done.extend(self.q.drain(..).map(|l| (l, 0)));
        Ok(())
    }
    fn pending(&self) -> usize {
        self.q.len()
    }
}

/// Slot pool memory: per class, one buffer per part of `(slots + spares) × part_bytes` (the tensors the
/// unchanged expert kernels read). On gfx1151 these are GTT allocations ([`PoolMemory::from_raw`]); for CPU tests
/// page-aligned heap ([`PoolMemory::new`]).
pub struct PoolMemory {
    bufs: Vec<Vec<(*mut u8, usize)>>,
    part_bytes: Vec<Vec<u64>>,
    _own: Arc<dyn Send + Sync>,
}

struct HeapPool(#[allow(dead_code)] Vec<AlignedBuf>);
// SAFETY: plain memory owned for the pool's lifetime.
unsafe impl Send for HeapPool {}
unsafe impl Sync for HeapPool {}

// SAFETY: slots are disjoint byte ranges; the protocol hands each slot to one writer (the reader, while the device
// is blocked or the slot is a spare) and readers only after publication.
unsafe impl Send for PoolMemory {}
unsafe impl Sync for PoolMemory {}

impl PoolMemory {
    /// Bytes per (class, part) buffer: `(slots + spares) × part_bytes`.
    pub fn sizes(layout: &Layout, slots: &[u32], spares: &[u32]) -> Vec<Vec<usize>> {
        layout
            .classes()
            .iter()
            .enumerate()
            .map(|(ci, c)| {
                let n = (slots[ci] + spares[ci]) as usize;
                c.part_bytes.iter().map(|&b| n * b as usize).collect()
            })
            .collect()
    }

    pub fn new(layout: &Layout, slots: &[u32], spares: &[u32]) -> Self {
        let mut own = Vec::new();
        let mut bufs = Vec::new();
        for cs in Self::sizes(layout, slots, spares) {
            let mut v = Vec::new();
            for n in cs {
                let mut b = AlignedBuf::new(n, 4096);
                v.push((b.as_mut_ptr(), n));
                own.push(b);
            }
            bufs.push(v);
        }
        PoolMemory {
            bufs,
            part_bytes: layout
                .classes()
                .iter()
                .map(|c| c.part_bytes.clone())
                .collect(),
            _own: Arc::new(HeapPool(own)),
        }
    }

    /// A pool over caller buffers, `bufs[class][part]` of at least [`PoolMemory::sizes`] bytes.
    ///
    /// # Safety
    /// Every pointer must be valid for its size, host-writable (O_DIRECT reads land there) and alive as long as
    /// `owner`; reads must be 4096-aligned for the direct path (else the reader bounces).
    pub unsafe fn from_raw(
        layout: &Layout,
        slots: &[u32],
        spares: &[u32],
        bufs: Vec<Vec<*mut u8>>,
        owner: Arc<dyn Send + Sync>,
    ) -> Self {
        let sz = Self::sizes(layout, slots, spares);
        assert_eq!(sz.len(), bufs.len());
        let bufs = bufs
            .into_iter()
            .zip(sz)
            .map(|(b, s)| {
                assert_eq!(b.len(), s.len());
                b.into_iter().zip(s).collect()
            })
            .collect();
        PoolMemory {
            bufs,
            part_bytes: layout
                .classes()
                .iter()
                .map(|c| c.part_bytes.clone())
                .collect(),
            _own: owner,
        }
    }

    /// Base of the (class, part) buffer (the expert kernels' tensor base).
    pub fn base(&self, class: u16, part: usize) -> *mut u8 {
        self.bufs[class as usize][part].0
    }
    pub fn part_ptr(&self, class: u16, part: usize, sid: u32) -> *mut u8 {
        let (p, n) = self.bufs[class as usize][part];
        let off = sid as usize * self.part_bytes[class as usize][part] as usize;
        assert!(off < n);
        // SAFETY: in bounds (asserted); the pointer is used under the slot ownership protocol above.
        unsafe { p.add(off) }
    }
    pub fn n_parts(&self, class: u16) -> usize {
        self.part_bytes[class as usize].len()
    }
    /// # Safety
    /// The caller owns the slot (no device reader, no other writer) for the slice's lifetime.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn part_mut(&self, class: u16, part: usize, sid: u32) -> &mut [u8] {
        let n = self.part_bytes[class as usize][part] as usize;
        std::slice::from_raw_parts_mut(self.part_ptr(class, part, sid), n)
    }
    pub fn part_slice(&self, class: u16, part: usize, sid: u32) -> &[u8] {
        let n = self.part_bytes[class as usize][part] as usize;
        // SAFETY: in bounds; caller reads a published slot.
        unsafe { std::slice::from_raw_parts(self.part_ptr(class, part, sid), n) }
    }
}

/// In-place rewrite of one freshly read part before the load completes (and the slot is published), e.g. a
/// kernel-specific weight layout: `(layer index, part, bytes)`. Runs on the host service thread.
pub type PartTransform = Box<dyn FnMut(u16, usize, &mut [u8]) + Send>;

/// Real reads: one ReadReq per part, into the pool.
pub struct ReaderExec<R: ExpertReader> {
    pub reader: R,
    pub pool: Arc<PoolMemory>,
    transform: Option<PartTransform>,
    inflight: Vec<Option<(Load, u32)>>,
    free: Vec<u32>,
    reqs: Vec<ReadReq>,
    done: Vec<ReadDone>,
    errs: Vec<i32>,
}

impl<R: ExpertReader> ReaderExec<R> {
    pub fn new(reader: R, pool: Arc<PoolMemory>) -> Self {
        ReaderExec {
            reader,
            pool,
            transform: None,
            inflight: Vec::new(),
            free: Vec::new(),
            reqs: Vec::new(),
            done: Vec::new(),
            errs: Vec::new(),
        }
    }
}

impl<R: ExpertReader> ReaderExec<R> {
    /// Apply `f` to every part of every successful load before it is reported done.
    pub fn with_transform(mut self, f: PartTransform) -> Self {
        self.transform = Some(f);
        self
    }
}

impl<R: ExpertReader> LoadExec for ReaderExec<R> {
    fn start(&mut self, store: &ExpertStore, loads: &[Load]) -> Result<()> {
        self.reqs.clear();
        for l in loads {
            let spec = &store.layout().layers()[l.layer as usize];
            let id = match self.free.pop() {
                Some(i) => i,
                None => {
                    self.inflight.push(None);
                    self.errs.push(0);
                    (self.inflight.len() - 1) as u32
                }
            };
            self.inflight[id as usize] = Some((*l, spec.parts.len() as u32));
            self.errs[id as usize] = 0;
            for (j, p) in spec.parts.iter().enumerate() {
                self.reqs.push(ReadReq {
                    file: p.file,
                    offset: p.offset + l.expert as u64 * p.bytes,
                    len: p.bytes,
                    dst: self.pool.part_ptr(l.class, j, l.sid),
                    tag: id as u64,
                });
            }
        }
        // SAFETY: each destination is a slot owned by this load until it completes (store protocol).
        unsafe { self.reader.submit(&self.reqs)? };
        Ok(())
    }

    fn reap(&mut self, block: bool, done: &mut Vec<(Load, i32)>) -> Result<()> {
        self.done.clear();
        let min = usize::from(block && self.reader.pending() > 0);
        self.reader.reap(min, &mut self.done)?;
        for d in &self.done {
            let id = d.tag as usize;
            if d.err != 0 && self.errs[id] == 0 {
                self.errs[id] = d.err;
            }
            let e = self.inflight[id]
                .as_mut()
                .expect("completion for a live load");
            e.1 -= 1;
            if e.1 == 0 {
                let (l, _) = self.inflight[id].take().unwrap();
                if let (Some(f), 0) = (self.transform.as_mut(), self.errs[id]) {
                    for j in 0..self.pool.n_parts(l.class) {
                        // SAFETY: the slot belongs to this load until it is reported done (store protocol).
                        f(l.layer, j, unsafe { self.pool.part_mut(l.class, j, l.sid) });
                    }
                }
                done.push((l, self.errs[id]));
                self.free.push(id as u32);
            }
        }
        Ok(())
    }

    fn pending(&self) -> usize {
        self.inflight.len() - self.free.len()
    }
}

/// Host counters.
#[derive(Clone, Debug, Default)]
pub struct HostStats {
    pub records: u64,
    pub miss_records: u64,
    pub max_wait: Duration,
    pub total_wait: Duration,
}

/// The host I/O thread's state machine.
pub struct HostService<E: LoadExec> {
    pub store: ExpertStore,
    pub exec: E,
    shared: Arc<Shared>,
    prev: Option<u16>,
    out: LayerOut,
    uniq: Vec<u16>,
    loads: Vec<Load>,
    done: Vec<(Load, i32)>,
    need: Vec<u32>,
    pub prefetch_max: usize,
    pub stats: HostStats,
}

impl<E: LoadExec> HostService<E> {
    pub fn new(store: ExpertStore, exec: E, shared: Arc<Shared>, prefetch_max: usize) -> Self {
        HostService {
            store,
            exec,
            shared,
            prev: None,
            out: LayerOut::default(),
            uniq: Vec::new(),
            loads: Vec::new(),
            done: Vec::new(),
            need: Vec::new(),
            prefetch_max,
            stats: HostStats::default(),
        }
    }

    fn finish(&mut self, block: bool) -> Result<()> {
        self.done.clear();
        self.exec.reap(block, &mut self.done)?;
        let mut err = None;
        for &(l, e) in &self.done {
            if e == 0 {
                self.store.load_done(&l);
            } else {
                let se = self
                    .store
                    .load_failed(&l, std::io::Error::from_raw_os_error(e));
                if l.kind != LoadKind::Prefetch {
                    err = Some(se);
                }
            }
        }
        if let Some(e) = err {
            return Err(e);
        }
        Ok(())
    }

    /// Warm start before [`run`](Self::run): restore the ARC state saved by [`save_warm`](Self::save_warm) and read
    /// its resident set into the pool (blocking). Records the device posts meanwhile wait in the ring. Returns the
    /// number of experts loaded; a missing file is 0, a foreign or corrupt one an error (the caller may go cold).
    pub fn warm_start(&mut self, path: &std::path::Path) -> Result<u32> {
        if !path.exists() {
            return Ok(0);
        }
        let snap = crate::warm::load(path, self.store.layout())?;
        let mut loads = Vec::new();
        let n = self.store.restore(&snap, &mut loads)?;
        for chunk in loads.chunks(256) {
            self.exec.start(&self.store, chunk)?;
            while self.exec.pending() > 0 {
                self.finish(true)?;
            }
        }
        Ok(n)
    }

    /// Persist the ARC state (after [`run`](Self::run) returned).
    pub fn save_warm(&self, path: &std::path::Path) -> Result<()> {
        crate::warm::save(path, self.store.layout(), &self.store.snapshot())
    }

    /// Process one record if available. Ok(false) when the ring was empty.
    pub fn step(&mut self) -> Result<bool> {
        let Some(b) = self.shared.poll() else {
            if self.exec.pending() > 0 {
                self.finish(false)?;
            }
            return Ok(false);
        };
        self.stats.records += 1;
        let lay = self.store.layout();
        let li = lay.layer_index(b.layer).ok_or(StoreError::BadId {
            layer: b.layer,
            expert: 0,
        })?;
        if let Some(p) = self.prev.take() {
            self.store.end_layer(p);
        }
        if self.exec.pending() > 0 {
            self.finish(false)?;
        }
        if b.n_ahead > 0 && self.prefetch_max > 0 {
            if let Some(ali) = self.store.layout().layer_index(b.ahead_layer) {
                self.loads.clear();
                self.store.prefetch(
                    ali,
                    &b.ahead[..b.n_ahead as usize],
                    self.prefetch_max,
                    &mut self.loads,
                )?;
                self.exec.start(&self.store, &self.loads)?;
            }
        }
        self.uniq.clear();
        for (w, &bits) in b.bitmap.iter().enumerate() {
            let mut x = bits;
            while x != 0 {
                self.uniq
                    .push((w * 64 + x.trailing_zeros() as usize) as u16);
                x &= x - 1;
            }
        }
        let mut out = std::mem::take(&mut self.out);
        let r = if b.phase == PHASE_PREFILL {
            self.store.prefill_layer(li, &self.uniq, &mut out)
        } else {
            self.store.decode_layer(li, &self.uniq, &mut out)
        };
        self.prev = Some(li);
        if let Err(e) = r {
            self.out = out;
            return Err(e);
        }
        if b.miss == 0 {
            self.out = out;
            if !self.out.loads.is_empty() || !self.out.waits.is_empty() {
                return Err(StoreError::Config(format!(
                    "protocol violation: device saw all hits at layer {} but host needs {} reads",
                    b.layer,
                    self.out.loads.len() + self.out.waits.len()
                )));
            }
            return Ok(true);
        }
        self.stats.miss_records += 1;
        let t0 = Instant::now();
        self.exec.start(&self.store, &out.loads)?;
        self.need.clear();
        self.need.extend(out.loads.iter().map(|l| l.key));
        self.need.extend(out.waits.iter().copied());
        while !self.need.is_empty() {
            if self.exec.pending() == 0 {
                return Err(StoreError::Config(format!(
                    "protocol: layer {} waits on {} reads never issued",
                    b.layer,
                    self.need.len()
                )));
            }
            self.finish(true)?;
            let done = &self.done;
            self.need.retain(|k| !done.iter().any(|(l, _)| l.key == *k));
        }
        let dt = t0.elapsed();
        self.stats.total_wait += dt;
        self.stats.max_wait = self.stats.max_wait.max(dt);
        let site = &self.shared.sites()[b.site as usize];
        for (i, &e) in self.uniq.iter().enumerate() {
            site.emap[e as usize].store(out.sids[i], Ordering::Relaxed);
        }
        if (b.n_ids as usize) <= MAX_IDS {
            for i in 0..b.n_ids as usize {
                let e = b.ids[i] as usize;
                site.sids[i].store(site.emap[e].load(Ordering::Relaxed), Ordering::Relaxed);
            }
        }
        site.gate.store(1, Ordering::Release);
        self.out = out;
        Ok(true)
    }

    /// Serve until the device sets `stop` and the ring is drained.
    pub fn run(&mut self) -> Result<()> {
        loop {
            match self.step() {
                Ok(true) => {}
                Ok(false) => {
                    if self.shared.stopped() && self.shared.poll_empty() {
                        if let Some(p) = self.prev.take() {
                            self.store.end_layer(p);
                        }
                        while self.exec.pending() > 0 {
                            self.finish(true)?;
                        }
                        return Ok(());
                    }
                    std::hint::spin_loop();
                }
                Err(e) => {
                    self.shared.fail_open();
                    return Err(e);
                }
            }
        }
    }
}

/// One routed layer call as the device sees it.
#[derive(Clone, Debug)]
pub struct DeviceCall {
    pub layer: u16,
    pub site: u16,
    pub phase: u8,
    /// router output, rows × top-k
    pub ids: Vec<u16>,
    pub ahead_layer: u16,
    pub ahead: Vec<u16>,
}

/// Device-side counters.
#[derive(Clone, Debug, Default)]
pub struct DeviceStats {
    pub calls: u64,
    pub miss_calls: u64,
    pub waits_ns: u64,
}

/// Mock device: executes the remap → record → wait → (remap2) → "kernel" sequence of the HIP side on a thread.
pub struct MockDevice {
    pub shared: Arc<Shared>,
    pub table: SlotTable,
    pub layout: Layout,
    tx: DeviceTx,
    pub stats: DeviceStats,
    pub timeout: Duration,
}

impl MockDevice {
    pub fn new(shared: Arc<Shared>, table: SlotTable, layout: Layout) -> Self {
        MockDevice {
            shared,
            table,
            layout,
            tx: DeviceTx::new(),
            stats: DeviceStats::default(),
            timeout: Duration::from_secs(30),
        }
    }

    /// Run one routed layer; `kernel(layer_index, expert, sid)` stands in for the expert kernels and sees the slot
    /// each id resolved to. Returns whether the layer missed.
    pub fn call(
        &mut self,
        c: &DeviceCall,
        kernel: &mut impl FnMut(u16, u16, i32),
    ) -> std::result::Result<bool, String> {
        let li = self.layout.layer_index(c.layer).ok_or("unknown layer")?;
        let site = &self.shared.sites()[c.site as usize];
        let mut b = Body {
            layer: c.layer,
            site: c.site,
            phase: c.phase,
            ..Default::default()
        };
        let mut miss = false;
        let mut local: Vec<i32> = Vec::with_capacity(c.ids.len());
        for (i, &e) in c.ids.iter().enumerate() {
            let k = self.layout.key(li, e).map_err(|e| e.to_string())?;
            let s = self.table[k as usize].load(Ordering::Acquire);
            if i < MAX_IDS {
                site.sids[i].store(s, Ordering::Relaxed);
            }
            local.push(s);
            miss |= s < 0;
            b.bitmap[e as usize / 64] |= 1u64 << (e % 64);
        }
        if c.ids.len() <= MAX_IDS {
            b.n_ids = c.ids.len() as u16;
            b.ids[..c.ids.len()].copy_from_slice(&c.ids);
        } else {
            b.n_ids = u16::MAX;
        }
        let na = c.ahead.len().min(MAX_AHEAD);
        b.n_ahead = na as u16;
        b.ahead_layer = c.ahead_layer;
        b.ahead[..na].copy_from_slice(&c.ahead[..na]);
        b.miss = miss as u8;
        site.gate.store(if miss { 0 } else { 1 }, Ordering::Release);
        self.tx.post(&self.shared, &b);
        self.stats.calls += 1;
        if miss {
            self.stats.miss_calls += 1;
            let t0 = Instant::now();
            while site.gate.load(Ordering::Acquire) != 1 {
                if self.shared.failed() {
                    return Err("host failed".into());
                }
                if t0.elapsed() > self.timeout {
                    return Err(format!("gate timeout at layer {}", c.layer));
                }
                std::hint::spin_loop();
            }
            self.stats.waits_ns += t0.elapsed().as_nanos() as u64;
            for (i, &e) in c.ids.iter().enumerate() {
                local[i] = if c.ids.len() <= MAX_IDS {
                    site.sids[i].load(Ordering::Relaxed)
                } else {
                    site.emap[e as usize].load(Ordering::Relaxed) // remap2
                };
            }
        }
        for (i, &e) in c.ids.iter().enumerate() {
            if local[i] < 0 {
                return Err(format!("layer {} expert {e}: no slot after wait", c.layer));
            }
            kernel(li, e, local[i]);
        }
        Ok(miss)
    }

    pub fn stop(&self) {
        self.shared.stop();
    }
}

/// Run a device script against a host service on two threads; returns both sides' results.
pub fn run_pair<E: LoadExec + 'static>(
    mut host: HostService<E>,
    mut dev: MockDevice,
    calls: impl FnOnce(&mut MockDevice) -> std::result::Result<(), String> + Send + 'static,
) -> (
    Result<HostService<E>>,
    std::result::Result<MockDevice, String>,
) {
    let h = std::thread::spawn(move || host.run().map(|_| host));
    let d = std::thread::spawn(move || {
        let r = calls(&mut dev);
        dev.stop();
        r.map(|_| dev)
    });
    let dr = d
        .join()
        .unwrap_or_else(|_| Err("device thread panicked".into()));
    let hr = h
        .join()
        .unwrap_or_else(|_| Err(StoreError::Config("host thread panicked".into())));
    (hr, dr)
}

/// Monotonic counter shared by tests that need unique temp names.
pub static SEQ: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::{ClassGrouping, LayerSpec, PartSpec};
    use crate::reader::{open_best, FileSet, ReaderKind};
    use crate::store::StoreConfig;
    use crate::XorShift;
    use std::io::Write;

    fn pattern(x: u64) -> u8 {
        (x.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56) as u8
    }

    /// 4 layers in 2 classes, 3 parts each, tensors at 32-byte (not block) aligned offsets like GGUF.
    fn synth(ne: u16) -> (Layout, u64) {
        let mut off = 4096 + 32 * 7;
        let mut layers = Vec::new();
        for i in 0..4u16 {
            let pb = if i == 2 {
                [6144u64 + 64, 6144 + 64, 9216]
            } else {
                [4096u64 + 2048, 4096 + 2048, 12288 + 32]
            };
            let mut parts = Vec::new();
            for b in pb {
                parts.push(PartSpec {
                    file: 0,
                    offset: off,
                    bytes: b,
                });
                off += b * ne as u64 + 32 * 3;
            }
            layers.push(LayerSpec {
                layer: 10 + i,
                n_expert: ne,
                parts,
            });
        }
        (Layout::new(layers, ClassGrouping::ExactParts).unwrap(), off)
    }

    /// `xform`: the reader rewrites every part in place (byte ^ (layer index + part + 1)) before publishing.
    fn end_to_end(kind: ReaderKind, prefetch: usize, xform: bool) {
        let ne = 48u16;
        let (lay, size) = synth(ne);
        let dir = std::env::var_os("TMPDIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let path = dir.join(format!(
            "xstore-e2e-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        {
            let mut f = std::fs::File::create(&path).unwrap();
            let v: Vec<u8> = (0..size + 4096).map(pattern).collect();
            f.write_all(&v).unwrap();
            f.sync_all().unwrap();
        }
        let slots: Vec<u32> = lay.plan_slots(lay.total_bytes() * 3 / 10);
        let spares = vec![ne as u32 + 4; slots.len()];
        let pool = Arc::new(PoolMemory::new(&lay, &slots, &spares));
        let reader = match open_best(FileSet::open(&[&path], true).unwrap(), kind, 8, 8192) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("skip {kind:?}: {e}");
                return;
            }
        };
        let store = ExpertStore::new(
            lay.clone(),
            StoreConfig {
                slots,
                spares,
                prefetch_admit_now: false,
            },
        )
        .unwrap();
        let table = store.slot_table();
        let shared = Shared::new(8);
        let mut exec = ReaderExec::new(reader, pool.clone());
        if xform {
            exec = exec.with_transform(Box::new(|li, j, b: &mut [u8]| {
                for x in b.iter_mut() {
                    *x ^= (li as usize + j + 1) as u8;
                }
            }));
        }
        let key = move |li: u16, j: usize| {
            if xform {
                (li as usize + j + 1) as u8
            } else {
                0
            }
        };
        let host = HostService::new(store, exec, shared.clone(), prefetch);
        let dev = MockDevice::new(shared, table, lay.clone());
        let lay2 = lay.clone();
        let (hr, dr) = run_pair(host, dev, move |d| {
            let mut r = XorShift::new(11);
            let mut checked = 0u64;
            for w in 0..300 {
                let prefill = w % 25 == 0;
                let rows = if prefill { 40 } else { 1 + r.below(3) as usize };
                let hot = (w / 60) as u64 * 5;
                for (site, li) in (0..4u16).enumerate() {
                    let ids: Vec<u16> = (0..rows * 4)
                        .map(|_| {
                            if r.below(5) == 0 {
                                r.below(ne as u64) as u16
                            } else {
                                ((hot + r.below(12)) % ne as u64) as u16
                            }
                        })
                        .collect();
                    let ahead: Vec<u16> = if li < 3 {
                        (0..4)
                            .map(|_| ((hot + r.below(12)) % ne as u64) as u16)
                            .collect()
                    } else {
                        vec![]
                    };
                    let c = DeviceCall {
                        layer: 10 + li,
                        site: site as u16,
                        phase: if prefill { PHASE_PREFILL } else { PHASE_DECODE },
                        ids,
                        ahead_layer: 11 + li,
                        ahead,
                    };
                    let mut bad = None;
                    d.call(&c, &mut |li, e, sid| {
                        let spec = &lay2.layers()[li as usize];
                        let cls = lay2.class_of_layer(li);
                        for (j, p) in spec.parts.iter().enumerate() {
                            let s = pool.part_slice(cls, j, sid as u32);
                            let base = p.offset + e as u64 * p.bytes;
                            for (i, &x) in s.iter().enumerate().step_by(97) {
                                if x != pattern(base + i as u64) ^ key(li, j) {
                                    bad = Some(format!(
                                        "w {w} layer {li} expert {e} part {j} sid {sid} byte {i}"
                                    ));
                                }
                            }
                            checked += 1;
                        }
                    })?;
                    if let Some(b) = bad {
                        return Err(b);
                    }
                }
            }
            assert!(checked > 1000);
            Ok(())
        });
        let host = hr.unwrap();
        let dev = dr.unwrap();
        host.store.check().unwrap();
        assert!(host.store.is_quiescent());
        let st = host.store.stats();
        eprintln!(
            "{kind:?} pf={prefetch}: device calls {} miss {} | host records {} misses {} pf served {} wasted {} prefill cold {} | max wait {:?}",
            dev.stats.calls, dev.stats.miss_calls, host.stats.records, st.misses, st.pf_served, st.pf_wasted, st.prefill_cold, host.stats.max_wait
        );
        assert_eq!(dev.stats.calls, host.stats.records);
        assert_eq!(dev.stats.miss_calls, host.stats.miss_records);
        assert!(st.misses > 0 && st.prefill_cold > 0);

        // warm start: save, restore into a fresh store + pool through the same reader path, same bytes per resident
        let wpath = path.with_extension("warm");
        host.save_warm(&wpath).unwrap();
        let cfg = host.store.config().clone();
        let pool2 = Arc::new(PoolMemory::new(&lay, &cfg.slots, &cfg.spares));
        let reader = open_best(FileSet::open(&[&path], true).unwrap(), kind, 8, 8192).unwrap();
        let mut exec = ReaderExec::new(reader, pool2.clone());
        if xform {
            exec = exec.with_transform(Box::new(|li, j, b: &mut [u8]| {
                for x in b.iter_mut() {
                    *x ^= (li as usize + j + 1) as u8;
                }
            }));
        }
        let store2 = ExpertStore::new(lay.clone(), cfg).unwrap();
        let mut h2 = HostService::new(store2, exec, Shared::new(8), 0);
        let n = h2.warm_start(&wpath).unwrap();
        h2.store.check().unwrap();
        assert!(h2.store.is_quiescent());
        let mut resident = 0;
        for (li, spec) in lay.layers().iter().enumerate() {
            for e in 0..spec.n_expert {
                let k = lay.key(li as u16, e).unwrap();
                let (Some(_), Some(b)) = (host.store.resident_slot(k), h2.store.resident_slot(k))
                else {
                    assert_eq!(
                        host.store.resident_slot(k).is_some(),
                        h2.store.resident_slot(k).is_some()
                    );
                    continue;
                };
                resident += 1;
                let cls = lay.class_of_layer(li as u16);
                for (j, p) in spec.parts.iter().enumerate() {
                    let base = p.offset + e as u64 * p.bytes;
                    for (i, &x) in pool2.part_slice(cls, j, b).iter().enumerate().step_by(61) {
                        assert_eq!(
                            x,
                            pattern(base + i as u64) ^ key(li as u16, j),
                            "warm {li}/{e} part {j}"
                        );
                    }
                }
            }
        }
        assert!(
            resident > 0 && n == resident,
            "warm loaded {n}, resident {resident}"
        );
        assert_eq!(h2.warm_start(&path.with_extension("none")).unwrap(), 0);
        std::fs::remove_file(wpath).ok();
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn e2e_pread_bytes_verified() {
        end_to_end(ReaderKind::Pread, 0, false);
        end_to_end(ReaderKind::Pread, 2, true);
    }

    #[test]
    fn e2e_uring_bytes_verified() {
        end_to_end(ReaderKind::Uring, 1, true);
    }

    #[test]
    fn ring_wraps_and_flow_controls() {
        let sh = Shared::new(1);
        let mut tx = DeviceTx::new();
        let sh2 = sh.clone();
        let t = std::thread::spawn(move || {
            let mut got = 0u32;
            while got < 5000 {
                if let Some(b) = sh2.poll() {
                    assert_eq!(b.layer as u32, got % 1000);
                    got += 1;
                }
            }
        });
        for i in 0..5000u32 {
            tx.post(
                &sh,
                &Body {
                    layer: (i % 1000) as u16,
                    ..Default::default()
                },
            );
        }
        t.join().unwrap();
    }
}
