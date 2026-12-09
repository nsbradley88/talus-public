//! Expert store, GPU side (talus#103 M4, generic: no model assumptions; DeepSeek V4.1 first, GLM later).
//!
//! Binds the host store (`talus-xstore`: slot table, miss ring, reader service) to device memory and the
//! `talus_xs_*` kernels (src/kernels/cuda/xstore_remap.cu):
//! * [`XsDevice`] puts the protocol block, `slot_of` and the slot pool in pinned, device-mapped, coherent host memory
//!   (fine-grained on gfx1151: the remap kernel's system-scope atomics and the host's Release stores meet there;
//!   O_DIRECT reads land in the pool directly);
//! * [`XsLib`] resolves the kernels by dlsym like the model tables;
//! * per routed layer the engine issues [`XsDevice::remap`] then [`XsDevice::wait`] (both graph-capturable), and
//!   for windows above [`MAX_IDS`] ids [`XsDevice::remap2`]; expert kernels address
//!   `pool_base(class, part) + sid × part_bytes` with the site's sids ([`XsDevice::site_sids`]).
//!
//! Fail closed: if the host service fails it opens every gate ([`Shared::fail_open`]); the engine must check
//! [`Shared::failed`] after each step and discard that step's output.
//!
//! [`self_test`] (`talus xs-gpu-check`) runs the real host service and reader against the real kernels on a
//! synthetic expert file and checks every addressed byte range, eager and graph-captured.
#![allow(
    clippy::too_many_arguments,
    clippy::missing_safety_doc,
    clippy::missing_transmute_annotations
)]

use std::ffi::{c_int, c_void, CString};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use talus_core_api::Result;
use talus_xstore::ring::{PoolMemory, Shared, MAX_IDS, PHASE_DECODE, PHASE_PREFILL};
use talus_xstore::store::SlotTable;
use talus_xstore::{ExpertStore, Layout, StoreConfig};

use crate::glm::ffi::{
    ck, ckh, hipStream_t, host_alloc_mapped, host_free, kernel_lib_candidates, kerr,
};

type S = *mut c_void;

unsafe extern "C" {
    fn dlopen(filename: *const std::ffi::c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const std::ffi::c_char) -> *mut c_void;
}

/// `talus_xs_*` entry points (0 on success).
#[derive(Clone, Copy)]
pub struct XsLib {
    /// talus_xs_layout(out4): ring offset, sites offset, site bytes, sids offset
    pub layout: unsafe extern "C" fn(*mut i64) -> c_int,
    /// talus_xs_remap(eids, n, slot_of+key_base, n_expert, blk, site, layer, phase, ahead, n_ahead, ahead_layer, s)
    pub remap: unsafe extern "C" fn(
        *const i32,
        c_int,
        *const i32,
        c_int,
        *mut c_void,
        c_int,
        c_int,
        c_int,
        *const i32,
        c_int,
        c_int,
        S,
    ) -> c_int,
    /// talus_xs_remap2(eids, n, slot_of+key_base, n_expert, blk, site, sids_out, s)
    pub remap2: unsafe extern "C" fn(
        *const i32,
        c_int,
        *const i32,
        c_int,
        *const c_void,
        c_int,
        *mut i32,
        S,
    ) -> c_int,
    /// talus_xs_wait(gate, s)
    pub wait: unsafe extern "C" fn(*mut c_void, S) -> c_int,
    /// talus_xs_probe(sids, n, base, stride, bytes, out[2n], s): first/last u32 of each addressed part (tests)
    pub probe:
        unsafe extern "C" fn(*const i32, c_int, *const c_void, i64, i64, *mut u32, S) -> c_int,
    /// talus_xs_sum(p, bytes, out, s): *out += wrapping u32 sum of p (memory-kind probe)
    pub sum: unsafe extern "C" fn(*const c_void, i64, *mut u32, S) -> c_int,
}

impl XsLib {
    pub fn load(explicit: Option<&Path>) -> Result<Self> {
        let mut cands: Vec<PathBuf> = explicit.map(Path::to_path_buf).into_iter().collect();
        cands.extend(kernel_lib_candidates());
        let mut last = String::from("no candidate");
        for p in cands {
            if !p.exists() && p.components().count() > 1 {
                continue;
            }
            let c =
                CString::new(p.to_string_lossy().as_bytes()).map_err(|e| kerr(e.to_string()))?;
            // SAFETY: valid NUL-terminated path.
            let h = unsafe { dlopen(c.as_ptr(), 2) };
            if h.is_null() {
                last = format!("{}: dlopen failed", p.display());
                continue;
            }
            let sym = |n: &str| -> std::result::Result<*mut c_void, String> {
                let cn = CString::new(n).unwrap();
                // SAFETY: handle valid, name NUL-terminated.
                let f = unsafe { dlsym(h, cn.as_ptr()) };
                if f.is_null() {
                    Err(format!("{}: missing {n}", p.display()))
                } else {
                    Ok(f)
                }
            };
            let r = (|| {
                // SAFETY: the symbols are the C functions declared above (xstore_remap.cu).
                Ok::<_, String>(unsafe {
                    XsLib {
                        layout: std::mem::transmute::<*mut c_void, _>(sym("talus_xs_layout")?),
                        remap: std::mem::transmute::<*mut c_void, _>(sym("talus_xs_remap")?),
                        remap2: std::mem::transmute::<*mut c_void, _>(sym("talus_xs_remap2")?),
                        wait: std::mem::transmute::<*mut c_void, _>(sym("talus_xs_wait")?),
                        probe: std::mem::transmute::<*mut c_void, _>(sym("talus_xs_probe")?),
                        sum: std::mem::transmute::<*mut c_void, _>(sym("talus_xs_sum")?),
                    }
                })
            })();
            match r {
                Ok(l) => {
                    l.check_layout()?;
                    return Ok(l);
                }
                Err(e) => last = e,
            }
        }
        Err(kerr(format!("cannot load the talus_xs_* kernels ({last})")))
    }

    /// The C structs must match `talus_xstore::ring` byte for byte.
    fn check_layout(&self) -> Result<()> {
        let mut o = [0i64; 4];
        // SAFETY: writes 4 values.
        ck(unsafe { (self.layout)(o.as_mut_ptr()) }, "talus_xs_layout")?;
        let want = [
            Shared::ring_offset() as i64,
            Shared::sites_offset() as i64,
            Shared::site_bytes() as i64,
            Shared::site_sids_offset() as i64,
        ];
        if o != want {
            return Err(kerr(format!(
                "xstore block layout mismatch: kernels {o:?}, host {want:?}"
            )));
        }
        Ok(())
    }
}

/// Pinned, mapped, coherent host buffers freed together.
struct Mapped(Vec<*mut c_void>);
// SAFETY: plain memory, freed once on drop.
unsafe impl Send for Mapped {}
unsafe impl Sync for Mapped {}
impl Drop for Mapped {
    fn drop(&mut self) {
        for &p in &self.0 {
            host_free(p);
        }
    }
}

fn dev_ptr(h: *mut c_void) -> Result<*mut c_void> {
    let mut d = std::ptr::null_mut();
    // SAFETY: h from hipHostMalloc(Mapped).
    ckh(
        unsafe { hip_sys::hipHostGetDevicePointer(&mut d, h, 0) },
        "hipHostGetDevicePointer",
    )?;
    Ok(d)
}

/// Device mirror of a store: protocol block, `slot_of` and pool, all in mapped host memory.
pub struct XsDevice {
    pub lib: XsLib,
    pub shared: Arc<Shared>,
    pub pool: Arc<PoolMemory>,
    slot_table: Option<SlotTable>,
    blk_dev: *mut c_void,
    slot_dev: *const i32,
    pool_dev: Vec<Vec<*mut u8>>,
    key_base: Vec<u32>,
    n_expert: Vec<u16>,
}

impl XsDevice {
    /// Allocate everything for `layout` / `cfg` with `n_sites` call sites. Take the store with [`Self::store`].
    pub fn new(lib: XsLib, layout: &Layout, cfg: &StoreConfig, n_sites: usize) -> Result<Self> {
        let mut own = Mapped(Vec::new());
        let mut alloc = |n: usize| -> Result<(*mut c_void, *mut c_void)> {
            let h = host_alloc_mapped(n)?;
            own.0.push(h);
            Ok((h, dev_ptr(h)?))
        };
        let bb = Shared::block_bytes(n_sites);
        let (blk, blk_dev) = alloc(bb)?;
        let nk = layout.n_keys() as usize;
        let (slot, slot_dev) = alloc(nk * 4)?;
        let mut bufs = Vec::new();
        let mut pool_dev = Vec::new();
        for cs in PoolMemory::sizes(layout, &cfg.slots, &cfg.spares) {
            let (mut hv, mut dv) = (Vec::new(), Vec::new());
            for n in cs {
                let (h, d) = alloc(n)?;
                hv.push(h as *mut u8);
                dv.push(d as *mut u8);
            }
            bufs.push(hv);
            pool_dev.push(dv);
        }
        let own: Arc<dyn Send + Sync> = Arc::new(own);
        // SAFETY: the buffers are sized above, page-aligned (hipHostMalloc) and live as long as `own`.
        let (shared, table, pool) = unsafe {
            (
                Shared::from_raw(blk as *mut u8, bb, n_sites, own.clone()),
                SlotTable::from_raw(slot as *mut i32, nk, own.clone()),
                PoolMemory::from_raw(layout, &cfg.slots, &cfg.spares, bufs, own),
            )
        };
        let nl = layout.layers().len();
        let mut key_base = Vec::with_capacity(nl);
        for li in 0..nl as u16 {
            key_base.push(layout.key(li, 0).map_err(|e| kerr(e.to_string()))?);
        }
        Ok(XsDevice {
            lib,
            shared,
            pool: Arc::new(pool),
            slot_table: Some(table),
            blk_dev,
            slot_dev: slot_dev as *const i32,
            pool_dev,
            key_base,
            n_expert: layout.layers().iter().map(|l| l.n_expert).collect(),
        })
    }

    /// The host store over the device-visible slot table (once).
    pub fn store(&mut self, layout: Layout, cfg: StoreConfig) -> Result<ExpertStore> {
        let t = self
            .slot_table
            .take()
            .ok_or_else(|| kerr("xstore: store already taken"))?;
        ExpertStore::with_slot_table(layout, cfg, t).map_err(|e| kerr(e.to_string()))
    }

    /// Device base of pool tensor (class, part).
    pub fn pool_base(&self, class: u16, part: usize) -> *mut u8 {
        self.pool_dev[class as usize][part]
    }
    /// Device address of a site's `sids[MAX_IDS]` (patched by the host on a decode miss).
    pub fn site_sids(&self, site: usize) -> *const i32 {
        assert!(site < self.shared.n_sites());
        // SAFETY: inside the mapped block.
        unsafe {
            (self.blk_dev as *const u8).add(
                Shared::sites_offset() + site * Shared::site_bytes() + Shared::site_sids_offset(),
            ) as *const i32
        }
    }
    fn gate(&self, site: usize) -> *mut c_void {
        // SAFETY: inside the mapped block (the gate is the site's first word).
        unsafe {
            (self.blk_dev as *mut u8).add(Shared::sites_offset() + site * Shared::site_bytes())
                as *mut c_void
        }
    }

    /// Remap and post layer `li`'s record: `eids` device i32[n] (rows × top-k).
    pub unsafe fn remap(
        &self,
        li: u16,
        layer_id: u16,
        site: usize,
        phase: u8,
        eids: *const i32,
        n: usize,
        ahead: Option<(u16, *const i32, usize)>,
        s: hipStream_t,
    ) -> Result<()> {
        assert!(site < self.shared.n_sites());
        let (al, ap, an) = ahead.unwrap_or((0, std::ptr::null(), 0));
        ck(
            (self.lib.remap)(
                eids,
                n as c_int,
                self.slot_dev.add(self.key_base[li as usize] as usize),
                self.n_expert[li as usize] as c_int,
                self.blk_dev,
                site as c_int,
                layer_id as c_int,
                phase as c_int,
                ap,
                an as c_int,
                al as c_int,
                s as S,
            ),
            "talus_xs_remap",
        )
    }
    /// Stream waits on the site's gate (1 = served).
    pub unsafe fn wait(&self, site: usize, s: hipStream_t) -> Result<()> {
        ck((self.lib.wait)(self.gate(site), s as S), "talus_xs_wait")
    }
    /// After the wait, for windows above [`MAX_IDS`] ids: `sids[i]` for `eids[i]` (device i32[n]).
    pub unsafe fn remap2(
        &self,
        li: u16,
        site: usize,
        eids: *const i32,
        n: usize,
        sids: *mut i32,
        s: hipStream_t,
    ) -> Result<()> {
        ck(
            (self.lib.remap2)(
                eids,
                n as c_int,
                self.slot_dev.add(self.key_base[li as usize] as usize),
                self.n_expert[li as usize] as c_int,
                self.blk_dev,
                site as c_int,
                sids,
                s as S,
            ),
            "talus_xs_remap2",
        )
    }
}

// SAFETY: raw device addresses of memory owned through `shared` / `pool`.
unsafe impl Send for XsDevice {}
unsafe impl Sync for XsDevice {}

// ---------------------------------------------------------------------------------------------------------------
// self test

fn word(i: u64) -> u32 {
    let x = i.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (i >> 7);
    (x >> 29) as u32
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// Zipf-ish expert pick (a hot head so the pool hits and misses).
    fn expert(&mut self, n: u16) -> u16 {
        let u = (self.next() >> 11) as f64 / (1u64 << 53) as f64;
        ((u * u * u) * n as f64) as u16 % n
    }
}

/// `talus xs-gpu-check [--dir D] [--steps N] [--slots N] [--lib P]`: real host service + reader + kernels.
pub fn self_test(argv: &[String]) -> i32 {
    let mut dir = std::env::temp_dir();
    let mut steps = 64usize;
    let mut slots = 40u32;
    let mut lib = None;
    let mut it = argv.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--dir" => dir = PathBuf::from(it.next().cloned().unwrap_or_default()),
            "--steps" => steps = it.next().and_then(|v| v.parse().ok()).unwrap_or(steps),
            "--slots" => slots = it.next().and_then(|v| v.parse().ok()).unwrap_or(slots),
            "--lib" => lib = it.next().map(PathBuf::from),
            _ => {}
        }
    }
    match run_self_test(&dir, steps, slots, lib.as_deref()) {
        Ok(true) => {
            println!("xs-gpu-check: PASS");
            0
        }
        Ok(false) => {
            println!("xs-gpu-check: FAIL");
            1
        }
        Err(e) => {
            eprintln!("xs-gpu-check: error: {e}");
            1
        }
    }
}

const L: usize = 8;
const NE: u16 = 256;
const K: usize = 6;
const PREFILL_ROWS: usize = 24;

fn test_layout(path: &Path) -> std::io::Result<Layout> {
    use talus_xstore::{ClassGrouping, LayerSpec, PartSpec};
    // two classes (even / odd layers), three parts each; experts of a part contiguous like a GGUF tensor
    let sizes = |li: usize| -> [u64; 3] {
        if li % 2 == 0 {
            [12288, 12288, 8192]
        } else {
            [16384, 16384, 9216]
        }
    };
    let mut off = 0u64;
    let mut layers = Vec::new();
    for li in 0..L {
        let mut parts = Vec::new();
        for b in sizes(li) {
            parts.push(PartSpec {
                file: 0,
                offset: off,
                bytes: b,
            });
            off += b * NE as u64;
        }
        layers.push(LayerSpec {
            layer: li as u16,
            n_expert: NE,
            parts,
        });
    }
    if std::fs::metadata(path).map(|m| m.len()).ok() != Some(off) {
        use std::io::Write;
        let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
        let mut buf = Vec::with_capacity(1 << 20);
        for w in 0..off / 4 {
            buf.extend_from_slice(&word(w).to_le_bytes());
            if buf.len() >= 1 << 20 {
                f.write_all(&buf)?;
                buf.clear();
            }
        }
        f.write_all(&buf)?;
        f.flush()?;
    }
    Layout::new(layers, ClassGrouping::ExactParts).map_err(|e| std::io::Error::other(e.to_string()))
}

fn run_self_test(dir: &Path, steps: usize, slots: u32, lib: Option<&Path>) -> Result<bool> {
    use crate::glm::ffi::{capture, graph_destroy, graph_launch, stream_create, sync};
    use std::time::Instant;
    use talus_xstore::reader::{open_best, FileSet, ReaderKind};
    use talus_xstore::ring::{HostService, ReaderExec};

    let lib = XsLib::load(lib)?;
    let path = dir.join("talus-xs-gpu-check.bin");
    let layout = test_layout(&path).map_err(|e| kerr(format!("{}: {e}", path.display())))?;
    let nc = layout.classes().len();
    let mut ok = true;
    let s = stream_create()?;

    // one mapped buffer for ids and probe output (written by the host before each launch / read after sync)
    let ids_n = L * (PREFILL_ROWS * K + 32);
    let out_n = L * 3 * PREFILL_ROWS * K * 2;
    let io_h = host_alloc_mapped(ids_n * 4 + out_n * 4 + L * PREFILL_ROWS * K * 4)?;
    let io_guard = Mapped(vec![io_h]);
    let io_d = dev_ptr(io_h)?;
    let ids_h = io_h as *mut i32;
    let out_h = unsafe { (io_h as *mut u8).add(ids_n * 4) } as *mut u32;
    let (ids_d, out_d, sids2_d) = unsafe {
        (
            io_d as *const i32,
            (io_d as *mut u8).add(ids_n * 4) as *mut u32,
            (io_d as *mut u8).add(ids_n * 4 + out_n * 4) as *mut i32,
        )
    };
    let ids_at = |li: usize| li * (PREFILL_ROWS * K + 32);

    for (mode, slots_c, n_steps) in [
        ("decode-miss", slots, steps),
        ("decode-allhit", NE as u32 * (L as u32 / 2), steps),
        ("prefill", slots, steps / 4),
    ] {
        let cfg = StoreConfig {
            slots: vec![slots_c; nc],
            spares: vec![(PREFILL_ROWS * K) as u32 + 16; nc],
            prefetch_admit_now: false,
        };
        let mut dev = XsDevice::new(lib, &layout, &cfg, L)?;
        let store = dev.store(layout.clone(), cfg.clone())?;
        let files = FileSet::open(&[&path], true).map_err(|e| kerr(e.to_string()))?;
        let reader =
            open_best(files, ReaderKind::Auto, 32, 1 << 20).map_err(|e| kerr(e.to_string()))?;
        let exec = ReaderExec::new(reader, dev.pool.clone());
        let shared = dev.shared.clone();
        let host = std::thread::spawn(move || {
            let mut hs = HostService::new(store, exec, shared, 4);
            let r = hs.run();
            (
                r.map_err(|e| e.to_string()),
                hs.stats.clone(),
                hs.store.stats().clone(),
            )
        });

        let prefill = mode == "prefill";
        let rows = if prefill { PREFILL_ROWS } else { 1 };
        let n = rows * K;
        let seed = 0x1234_5678 ^ slots_c as u64;
        let mut rng = Rng(seed);
        // all-hit: the same ids every step (misses only on the first)
        let fixed = mode == "decode-allhit";
        let gen = |rng: &mut Rng| -> Vec<Vec<u16>> {
            (0..L)
                .map(|_| {
                    let mut v = Vec::with_capacity(n);
                    for _ in 0..rows {
                        let mut row: Vec<u16> = Vec::new();
                        while row.len() < K {
                            let e = rng.expert(NE);
                            if !row.contains(&e) {
                                row.push(e);
                            }
                        }
                        v.extend(row);
                    }
                    v
                })
                .collect()
        };
        let issue = |dev: &XsDevice| -> Result<()> {
            for li in 0..L {
                let ahead = (li + 1 < L)
                    .then(|| unsafe { ((li + 1) as u16, ids_d.add(ids_at(li + 1)), K.min(32)) });
                unsafe {
                    dev.remap(
                        li as u16,
                        li as u16,
                        li,
                        if prefill { PHASE_PREFILL } else { PHASE_DECODE },
                        ids_d.add(ids_at(li)),
                        n,
                        ahead,
                        s,
                    )?;
                    dev.wait(li, s)?;
                    let sids = if n > MAX_IDS {
                        let p = sids2_d.add(li * PREFILL_ROWS * K);
                        dev.remap2(li as u16, li, ids_d.add(ids_at(li)), n, p, s)?;
                        p as *const i32
                    } else {
                        dev.site_sids(li)
                    };
                    let c = layout.class_of_layer(li as u16);
                    for (j, &pb) in layout.classes()[c as usize].part_bytes.iter().enumerate() {
                        ck(
                            (dev.lib.probe)(
                                sids,
                                n as c_int,
                                dev.pool_base(c, j) as *const c_void,
                                pb as i64,
                                pb as i64,
                                out_d.add(((li * 3 + j) * PREFILL_ROWS * K) * 2),
                                s as S,
                            ),
                            "talus_xs_probe",
                        )?;
                    }
                }
            }
            Ok(())
        };
        let check = |ids: &[Vec<u16>]| -> usize {
            let mut bad = 0;
            for (li, v) in ids.iter().enumerate() {
                let spec = &layout.layers()[li];
                for (j, p) in spec.parts.iter().enumerate() {
                    for (i, &e) in v.iter().enumerate() {
                        let off = p.offset + e as u64 * p.bytes;
                        let want = (word(off / 4), word((off + p.bytes - 4) / 4));
                        let o = ((li * 3 + j) * PREFILL_ROWS * K + i) * 2;
                        // SAFETY: inside the mapped io buffer; the stream is synchronised.
                        let got = unsafe {
                            (
                                out_h.add(o).read_volatile(),
                                out_h.add(o + 1).read_volatile(),
                            )
                        };
                        if got != want {
                            if bad < 5 {
                                eprintln!(
                                    "  {mode}: layer {li} part {j} id {i} expert {e}: got {got:x?} want {want:x?}"
                                );
                            }
                            bad += 1;
                        }
                    }
                }
            }
            bad
        };
        let write_ids = |ids: &[Vec<u16>]| {
            for (li, v) in ids.iter().enumerate() {
                for (i, &e) in v.iter().enumerate() {
                    // SAFETY: inside the mapped io buffer; no launch in flight.
                    unsafe { ids_h.add(ids_at(li) + i).write_volatile(e as i32) };
                }
            }
        };

        // warm-up / eager pass
        let mut bad = 0usize;
        let half = n_steps / 2;
        let t0 = Instant::now();
        for _ in 0..half {
            if fixed {
                rng = Rng(seed);
            }
            let ids = gen(&mut rng);
            write_ids(&ids);
            issue(&dev)?;
            sync(s)?;
            bad += check(&ids);
        }
        let eager = t0.elapsed();
        // graph-captured pass (the captured nodes read ids from the mapped buffer)
        let g = capture(s, || issue(&dev))?;
        let t1 = Instant::now();
        for _ in half..n_steps {
            if fixed {
                rng = Rng(seed);
            }
            let ids = gen(&mut rng);
            write_ids(&ids);
            graph_launch(g, s)?;
            sync(s)?;
            bad += check(&ids);
        }
        let graph = t1.elapsed();
        graph_destroy(g);
        let mut base_us = f64::NAN;
        if fixed {
            // same probes on the (now static) site sids, no remap / wait: the store's per-layer cost is the difference
            let gb = capture(s, || {
                for li in 0..L {
                    let c = layout.class_of_layer(li as u16);
                    for (j, &pb) in layout.classes()[c as usize].part_bytes.iter().enumerate() {
                        // SAFETY: as in `issue`.
                        ck(
                            unsafe {
                                (dev.lib.probe)(
                                    dev.site_sids(li),
                                    n as c_int,
                                    dev.pool_base(c, j) as *const c_void,
                                    pb as i64,
                                    pb as i64,
                                    out_d.add(((li * 3 + j) * PREFILL_ROWS * K) * 2),
                                    s as S,
                                )
                            },
                            "talus_xs_probe",
                        )?;
                    }
                }
                Ok(())
            })?;
            let reps = (n_steps - half).max(1);
            let tb = Instant::now();
            for _ in 0..reps {
                graph_launch(gb, s)?;
                sync(s)?;
            }
            base_us = tb.elapsed().as_secs_f64() * 1e6 / (reps * L) as f64;
            graph_destroy(gb);
        }
        dev.shared.stop();
        let (r, hst, sst) = host.join().map_err(|_| kerr("host thread panicked"))?;
        let failed = dev.shared.failed();
        let per = |d: std::time::Duration, k: usize| d.as_secs_f64() * 1e6 / (k.max(1) * L) as f64;
        println!(
            "{mode}: steps {n_steps} ids/layer {n} bad {bad} host {:?} failed {failed} | records {} miss_records {} \
             avg_miss_wait_us {:.1} max_wait_us {:.1} | eager {:.1} us/layer graph {:.1} us/layer probe-only {:.1} us/layer | store {:?}",
            r.as_ref().err(),
            hst.records,
            hst.miss_records,
            hst.total_wait.as_secs_f64() * 1e6 / hst.miss_records.max(1) as f64,
            hst.max_wait.as_secs_f64() * 1e6,
            per(eager, half),
            per(graph, n_steps - half),
            base_us,
            sst
        );
        let want_records = (n_steps * L) as u64;
        if bad != 0 || r.is_err() || failed || hst.records != want_records {
            println!("{mode}: FAIL (records {} want {want_records})", hst.records);
            ok = false;
        }
        if fixed && hst.miss_records as usize > L {
            println!("{mode}: FAIL (misses after warm-up)");
            ok = false;
        }

        // fail-open: the device must not block once the host has failed
        if mode == "decode-miss" {
            dev.shared.fail_open();
            let ids = gen(&mut rng);
            write_ids(&ids);
            let t = Instant::now();
            issue(&dev)?;
            sync(s)?;
            let ok_fo = dev.shared.failed() && dev.shared.device_head() == want_records as u32;
            println!(
                "fail-open: returned in {:.1} us, posted none after failure: {ok_fo}",
                t.elapsed().as_secs_f64() * 1e6
            );
            ok &= ok_fo;
        }
    }
    drop(io_guard);
    Ok(ok)
}

/// `talus xs-gpu-mem [--mb N] [--lib P]`: pool memory kinds on this device. For hipMalloc, mapped coherent and mapped
/// non-coherent host memory: GPU read bandwidth (u32 sum kernel), and staleness across a host rewrite (a) after a
/// stream sync and (b) behind a gate wait only (the store protocol: the host writes a slot while the stream waits).
pub fn mem_test(argv: &[String]) -> i32 {
    let mut mb = 1024usize;
    let mut lib = None;
    let mut it = argv.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--mb" => mb = it.next().and_then(|v| v.parse().ok()).unwrap_or(mb),
            "--lib" => lib = it.next().map(PathBuf::from),
            _ => {}
        }
    }
    match run_mem_test(mb, lib.as_deref()) {
        Ok(true) => {
            println!("xs-gpu-mem: PASS");
            0
        }
        Ok(false) => {
            println!("xs-gpu-mem: FAIL");
            1
        }
        Err(e) => {
            eprintln!("xs-gpu-mem: error: {e}");
            1
        }
    }
}

fn host_alloc_flags(bytes: usize, flags: u32) -> Result<*mut c_void> {
    let mut p = std::ptr::null_mut();
    // SAFETY: out-pointer valid.
    ckh(
        unsafe { hip_sys::hipHostMalloc(&mut p, bytes, flags) },
        "hipHostMalloc",
    )?;
    Ok(p)
}

fn run_mem_test(mb: usize, lib: Option<&Path>) -> Result<bool> {
    use crate::glm::ffi::{dev_alloc, dev_free, h2d, stream_create, sync};
    use std::time::Instant;
    let lib = XsLib::load(lib)?;
    let s = stream_create()?;
    let bytes = mb << 20;
    let small = 1usize << 20;
    let ctl_h = host_alloc_mapped(4096)?;
    let _ctl_guard = Mapped(vec![ctl_h]);
    let ctl_d = dev_ptr(ctl_h)?;
    let (gate_h, out_h) = (ctl_h as *mut u32, unsafe { (ctl_h as *mut u32).add(16) });
    let (gate_d, out_d) = (ctl_d, unsafe { (ctl_d as *mut u32).add(16) });
    let fill = |p: *mut u32, words: usize, salt: u32| -> u32 {
        let mut acc = 0u32;
        for i in 0..words {
            let v = word(i as u64 ^ ((salt as u64) << 40));
            // SAFETY: inside the buffer.
            unsafe { p.add(i).write_volatile(v) };
            acc = acc.wrapping_add(v);
        }
        acc
    };
    let mut ok = true;
    let kinds: [(&str, u32); 3] = [
        ("hipMalloc", 0),
        (
            "mapped-coherent",
            hip_sys::hipHostMallocMapped | hip_sys::hipHostMallocCoherent,
        ),
        (
            "mapped-noncoherent",
            hip_sys::hipHostMallocMapped | hip_sys::hipHostMallocNonCoherent,
        ),
    ];
    for (name, flags) in kinds {
        let (host, dev, is_dev) = if flags == 0 {
            let d = dev_alloc(bytes)?;
            (std::ptr::null_mut(), d, true)
        } else {
            let h = host_alloc_flags(bytes, flags)?;
            (h, dev_ptr(h)?, false)
        };
        let words = bytes / 4;
        // fill (device kind: through a host staging copy)
        let want_big = if is_dev {
            let v: Vec<u32> = (0..words).map(|i| word(i as u64 ^ (1u64 << 40))).collect();
            h2d(dev, v.as_ptr().cast(), bytes)?;
            v.iter().fold(0u32, |a, &x| a.wrapping_add(x))
        } else {
            fill(host as *mut u32, words, 1)
        };
        let run_sum = |p: *const c_void, n: usize| -> Result<u32> {
            // SAFETY: out is a mapped word; p valid for n bytes.
            unsafe { out_h.write_volatile(0) };
            ck(
                unsafe { (lib.sum)(p, n as i64, out_d, s as S) },
                "talus_xs_sum",
            )?;
            sync(s)?;
            Ok(unsafe { out_h.read_volatile() })
        };
        let got = run_sum(dev, bytes)?;
        let reps = 8;
        let t = Instant::now();
        for _ in 0..reps {
            run_sum(dev, bytes)?;
        }
        let gbs = (bytes * reps) as f64 / t.elapsed().as_secs_f64() / 1e9;
        let sum_ok = got == want_big;
        // staleness on a 1 MiB "slot" the GPU has just read (cache-resident), host kinds only
        let (mut stale_sync, mut stale_gate) = (0, 0);
        if !is_dev {
            for it in 0..20u32 {
                run_sum(dev, small)?; // warm the caches with the old contents
                let w = fill(host as *mut u32, small / 4, 100 + it);
                if run_sum(dev, small)? != w {
                    stale_sync += 1;
                }
                run_sum(dev, small)?;
                // protocol order: the stream waits on the gate, the host rewrites the slot, then opens the gate
                // SAFETY: mapped control words.
                unsafe {
                    gate_h.write_volatile(0);
                    out_h.write_volatile(0);
                }
                std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                ck(unsafe { (lib.wait)(gate_d, s as S) }, "talus_xs_wait")?;
                ck(
                    unsafe { (lib.sum)(dev, small as i64, out_d, s as S) },
                    "talus_xs_sum",
                )?;
                std::thread::sleep(std::time::Duration::from_micros(200));
                let w = fill(host as *mut u32, small / 4, 1000 + it);
                std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                // SAFETY: as above (Release via the fence).
                unsafe { gate_h.write_volatile(1) };
                sync(s)?;
                if unsafe { out_h.read_volatile() } != w {
                    stale_gate += 1;
                }
            }
        }
        println!(
            "{name}: {mb} MiB read {gbs:.1} GB/s sum_ok {sum_ok} | stale after rewrite: sync {stale_sync}/20 gate {stale_gate}/20"
        );
        ok &= sum_ok
            && (is_dev || name == "mapped-noncoherent" || (stale_sync == 0 && stale_gate == 0));
        if is_dev {
            dev_free(dev);
        } else {
            host_free(host);
        }
    }
    Ok(ok)
}
