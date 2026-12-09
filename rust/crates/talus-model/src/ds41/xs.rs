//! DeepSeek V4.1 routed experts through the expert store (talus#103 M4). DS-specific glue only: the catalogue's
//! `ffn_{gate,up,down}_exps` of the store layers become a generic [`talus_xstore::Layout`] (three parts per expert,
//! slot classes by part size), IQ1_S down is rewritten to the R4 layout as it streams in (a post-read transform; host
//! `repack_r4_host`, bitwise the loader's device repack), and the host service runs on its own thread. The store,
//! ring, reader and GPU pieces (`crate::xsgpu`) know nothing about DeepSeek.

use std::ffi::c_int;
use std::path::Path;
use std::thread::JoinHandle;

use talus_core_api::{CoreError, Result};
use talus_xstore::reader::{open_best, FileSet, ReaderKind};
use talus_xstore::ring::{HostService, HostStats, ReaderExec};
use talus_xstore::{ClassGrouping, LayerSpec, Layout, PartSpec, StoreConfig, StoreStats};

use super::hparams::Ds41Hparams;
use super::upload::{expert_layout, ids_ver, repack_r4_host, ExpLayout};
use super::weights::{Ds41Catalog, Role, TensorLoc};
use crate::xsgpu::{XsDevice, XsLib};

fn bad(m: String) -> CoreError {
    CoreError::KernelError {
        code: -1,
        message: m,
    }
}

type HostResult = (std::result::Result<(), String>, HostStats, StoreStats);

/// The store of the routed experts of layers `layers` (`first..n_layer`, or a Mode 2 stage's `first..hi`).
pub struct DsStore {
    pub dev: XsDevice,
    host: Option<JoinHandle<HostResult>>,
    /// model layer -> layout index (None: resident / not stored)
    li_of: Vec<Option<u16>>,
    /// per class: (class, talus_ds_mmvq_ids `ver` of the down part)
    class_of: Vec<u16>,
    down_ver: Vec<c_int>,
    pub pool_bytes: u64,
    pub slots: Vec<u32>,
}

/// One store layer as the FFN sees it.
pub struct StoreLayer {
    pub li: u16,
    pub class: u16,
    pub down_ver: c_int,
}

impl DsStore {
    /// Store layers `layers`; `budget` bytes of pool incl. spares, at least `2k` ARC slots per class.
    pub fn open(
        cat: &Ds41Catalog,
        hp: &Ds41Hparams,
        layers: std::ops::Range<usize>,
        budget: u64,
        spares: u32,
        kernels: Option<&Path>,
        warm: Option<&Path>,
    ) -> Result<Self> {
        let (n, ff, k) = (hp.n_embd, hp.n_ff_exp, hp.n_expert_used);
        let mut specs = Vec::new();
        let mut r4 = Vec::new();
        for il in layers {
            let l = &cat.layers[il];
            let get = |t: &Option<TensorLoc>, w: &str| {
                t.clone().ok_or_else(|| bad(format!("layer {il}: no {w}")))
            };
            let (g, u, d) = (
                get(&l.exp_gate, "exp_gate")?,
                get(&l.exp_up, "exp_up")?,
                get(&l.exp_down, "exp_down")?,
            );
            let part = |t: &TensorLoc| PartSpec {
                file: t.shard as u32,
                offset: t.file_off,
                bytes: t.expert_bytes(),
            };
            specs.push(LayerSpec {
                layer: il as u16,
                n_expert: hp.n_expert as u16,
                parts: vec![part(&g), part(&u), part(&d)],
            });
            r4.push((
                expert_layout(Role::ExpDown, d.ggml_type(), n, ff) == ExpLayout::R4,
                [g.ggml_type(), u.ggml_type(), d.ggml_type()],
            ));
        }
        let layout =
            Layout::new(specs, ClassGrouping::ExactParts).map_err(|e| bad(e.to_string()))?;
        // a class shares one kernel type / layout per part (the kernels take one ggml type per call)
        let nc = layout.classes().len();
        let mut class_ty: Vec<Option<(bool, [u32; 3])>> = vec![None; nc];
        let mut class_of = Vec::new();
        for (li, &x) in r4.iter().enumerate() {
            let c = layout.class_of_layer(li as u16);
            class_of.push(c);
            match class_ty[c as usize] {
                None => class_ty[c as usize] = Some(x),
                Some(y) if y == x => {}
                Some(_) => {
                    return Err(bad(format!(
                        "store class {c}: layers of equal part sizes but different types"
                    )))
                }
            }
        }
        let down_ver: Vec<c_int> = class_ty
            .iter()
            .map(|t| {
                ids_ver(if t.unwrap().0 {
                    ExpLayout::R4
                } else {
                    ExpLayout::Plain
                })
            })
            .collect();
        // the budget includes the spares
        let spare_bytes: u64 = layout
            .classes()
            .iter()
            .map(|c| spares as u64 * c.expert_bytes)
            .sum();
        let mut slots = layout.plan_slots(budget.saturating_sub(spare_bytes));
        for (c, s) in slots.iter_mut().enumerate() {
            *s = (*s).max((2 * k as u32).min(layout.classes()[c].items));
        }
        let cfg = StoreConfig {
            slots: slots.clone(),
            spares: vec![spares; nc],
            prefetch_admit_now: false,
        };
        let pool_bytes: u64 = layout
            .classes()
            .iter()
            .enumerate()
            .map(|(c, cs)| (slots[c] + spares) as u64 * cs.expert_bytes)
            .sum();
        let lib = XsLib::load(kernels)?;
        let mut dev = XsDevice::new(lib, &layout, &cfg, layout.layers().len())?;
        let store = dev.store(layout.clone(), cfg)?;
        let paths: Vec<_> = (0..cat.paths.len()).map(|i| cat.file_path(i)).collect();
        let files = FileSet::open(&paths, true).map_err(|e| bad(format!("expert files: {e}")))?;
        let reader = open_best(files, ReaderKind::Auto, 64, 1 << 20)
            .map_err(|e| bad(format!("reader: {e}")))?;
        let r4_li: Vec<bool> = r4.iter().map(|x| x.0).collect();
        let exec = ReaderExec::new(reader, dev.pool.clone()).with_transform(Box::new(
            move |li, part, b: &mut [u8]| {
                if part == 2 && r4_li[li as usize] {
                    let r = repack_r4_host(b, b.len(), 1, n, ff);
                    b.copy_from_slice(&r);
                }
            },
        ));
        let shared = dev.shared.clone();
        let warm = warm.map(Path::to_path_buf);
        let host = std::thread::Builder::new()
            .name("ds41-xstore".into())
            .spawn(move || {
                let mut hs = HostService::new(store, exec, shared.clone(), 0);
                if let Some(w) = &warm {
                    // a foreign / corrupt file only costs the warm start
                    let t = std::time::Instant::now();
                    match hs.warm_start(w) {
                        Ok(n) => eprintln!(
                            "ds41 xstore: warm start {n} experts in {:.2} s",
                            t.elapsed().as_secs_f64()
                        ),
                        Err(e) => {
                            eprintln!("ds41 xstore: warm start failed ({e}), cold");
                            if hs.store.check().is_err() {
                                shared.fail_open();
                                return (
                                    Err(format!("warm start: {e}")),
                                    hs.stats.clone(),
                                    hs.store.stats().clone(),
                                );
                            }
                        }
                    }
                }
                let mut r = hs.run().map_err(|e| e.to_string());
                if let (Some(w), true) = (&warm, r.is_ok()) {
                    r = hs.save_warm(w).map_err(|e| format!("save warm: {e}"));
                }
                (r, hs.stats.clone(), hs.store.stats().clone())
            })
            .map_err(|e| bad(format!("xstore thread: {e}")))?;
        let mut li_of = vec![None; hp.n_layer];
        for (li, l) in layout.layers().iter().enumerate() {
            li_of[l.layer as usize] = Some(li as u16);
        }
        Ok(DsStore {
            dev,
            host: Some(host),
            li_of,
            class_of,
            down_ver,
            pool_bytes,
            slots,
        })
    }

    pub fn layer(&self, il: usize) -> Option<StoreLayer> {
        self.li_of[il].map(|li| {
            let class = self.class_of[li as usize];
            StoreLayer {
                li,
                class,
                down_ver: self.down_ver[class as usize],
            }
        })
    }

    /// Fail closed: true once the host service failed (the step that saw it must be discarded).
    pub fn failed(&self) -> bool {
        self.dev.shared.failed()
    }

    /// Stop the host service (the device must be idle) and return its summary.
    pub fn stop(&mut self) -> Option<String> {
        let h = self.host.take()?;
        self.dev.shared.stop();
        let (r, hs, ss) = h.join().ok()?;
        Some(format!(
            "xstore: {} | records {} miss {} avg miss wait {:.1} us max {:.1} us | {ss:?}",
            r.err().unwrap_or_else(|| "ok".into()),
            hs.records,
            hs.miss_records,
            hs.total_wait.as_secs_f64() * 1e6 / hs.miss_records.max(1) as f64,
            hs.max_wait.as_secs_f64() * 1e6
        ))
    }
}

impl Drop for DsStore {
    fn drop(&mut self) {
        if let Some(s) = self.stop() {
            eprintln!("ds41 {s}");
        }
    }
}
