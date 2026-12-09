//! The host-side expert store: slot pool per class, `slot_of` (the device remap table), ARC admission,
//! the prefill bypass, staging for prefill streaming and spare-slot prefetch.
//!
//! Slot ids are class-local: class `c`'s pool holds `slots[c] + spares[c]` slots per part, and the expert kernels
//! read part `j` of slot `s` at `pool_base[c][j] + s * part_bytes[c][j]`. A slot is either ARC-owned (resident or
//! loading), free (ARC capacity not in use), or a spare (staging for prefill / prefetch target). Promotion of a
//! prefetched expert swaps roles (the spare becomes the resident slot, a freed slot becomes a spare): no copy.
//!
//! Safety rule of the protocol ([`crate::ring`]): **evictions only happen while the device is blocked on the
//! layer being resolved** (a decode miss). The device's earlier layers are complete then (in-order stream) and
//! later layers have not read `slot_of` yet, so only the current layer's experts need pins. Prefetch therefore
//! never evicts: it reads into spare slots and is admitted when the demand arrives.

use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::Arc;

use crate::arc::ArcPolicy;
use crate::layout::Layout;
use crate::{Result, StoreError, NIL};

/// Pool sizes and options.
#[derive(Clone, Debug)]
pub struct StoreConfig {
    /// ARC-owned slots per class (the resident budget).
    pub slots: Vec<u32>,
    /// Spare slots per class: prefill staging (double buffer) + prefetch targets.
    pub spares: Vec<u32>,
    /// Python-simulator prefetch model: admit prefetched experts into ARC immediately (may evict while the device
    /// runs, so **simulation only**; the protocol uses spare-slot prefetch).
    pub prefetch_admit_now: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadKind {
    /// Demand miss: read into an ARC slot; publish `slot_of` when done.
    Demand,
    /// Prefetch into a spare slot (or, with `prefetch_admit_now`, into an ARC slot).
    Prefetch,
    /// Prefill staging: read into a spare slot, used for one layer of one chunk, never admitted.
    Stage,
    /// Warm start: read into an ARC slot before serving.
    Warm,
}

/// One expert read the caller must perform (all parts) into `sid` of `class`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Load {
    pub key: u32,
    pub layer: u16,
    pub expert: u16,
    pub class: u16,
    pub sid: u32,
    pub kind: LoadKind,
}

/// Result of one layer lookup.
#[derive(Clone, Debug, Default)]
pub struct LayerOut {
    /// Slot id for every input id (same order); valid once `loads` and `waits` complete.
    pub sids: Vec<i32>,
    /// Reads to issue now.
    pub loads: Vec<Load>,
    /// Keys whose earlier read (prefetch / stream-ahead) is still in flight: wait for them.
    pub waits: Vec<u32>,
    pub hits: u32,
    /// Demand misses that need a read now.
    pub misses: u32,
    /// Misses served by a completed or in-flight prefetch.
    pub pf_served: u32,
    /// Prefill: cold experts staged for this layer (read now or streamed ahead).
    pub staged: u32,
}

impl LayerOut {
    fn reset(&mut self, n: usize) {
        self.sids.clear();
        self.sids.resize(n, -1);
        self.loads.clear();
        self.waits.clear();
        self.hits = 0;
        self.misses = 0;
        self.pf_served = 0;
        self.staged = 0;
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StoreStats {
    pub lookups: u64,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub pf_issued: u64,
    pub pf_served: u64,
    pub pf_wasted: u64,
    pub pf_no_spare: u64,
    pub prefill_lookups: u64,
    pub prefill_hits: u64,
    pub prefill_cold: u64,
    pub staging_peak: Vec<u32>,
}

// per-key state bits
const LOADING: u8 = 1; // ARC slot read in flight
const PF_LOADING: u8 = 2; // spare-slot prefetch read in flight
const ST_LOADING: u8 = 4; // staging read in flight
const RECYCLE: u8 = 8; // recycle the spare when its read completes

/// The device-visible remap table: `slot_of[key]` = class-local slot id, or -1 (cold / loading).
/// On gfx1151 this lives in host-coherent (fine-grained) memory ([`SlotTable::from_raw`]); for CPU tests it is a
/// heap atomic array the mock device shares ([`SlotTable::heap`]). Only the store writes it (Release); the device
/// reads it (Acquire / system-scope loads).
#[derive(Clone)]
pub struct SlotTable {
    ptr: *const AtomicI32,
    len: usize,
    _own: Arc<dyn Send + Sync>,
}

// SAFETY: the table is an array of atomics kept alive by `_own`.
unsafe impl Send for SlotTable {}
unsafe impl Sync for SlotTable {}

impl SlotTable {
    /// `n` entries on the heap, all -1.
    pub fn heap(n: usize) -> Self {
        let v: Arc<[AtomicI32]> = (0..n)
            .map(|_| AtomicI32::new(-1))
            .collect::<Vec<_>>()
            .into();
        SlotTable {
            ptr: v.as_ptr(),
            len: n,
            _own: Arc::new(v),
        }
    }
    /// A table over caller memory (e.g. a host-coherent device-mapped block); every entry is set to -1.
    ///
    /// # Safety
    /// `ptr` must be valid, 4-byte aligned and writable for `len` i32 for as long as `owner` lives, and must not be
    /// written by anyone but the store afterwards.
    pub unsafe fn from_raw(ptr: *mut i32, len: usize, owner: Arc<dyn Send + Sync>) -> Self {
        let t = SlotTable {
            ptr: ptr as *const AtomicI32,
            len,
            _own: owner,
        };
        for a in t.iter() {
            a.store(-1, Ordering::Relaxed);
        }
        t
    }
    /// Host address of entry 0 (the device mirror's base).
    pub fn as_ptr(&self) -> *const i32 {
        self.ptr as *const i32
    }
}

impl std::ops::Deref for SlotTable {
    type Target = [AtomicI32];
    fn deref(&self) -> &[AtomicI32] {
        // SAFETY: see the type invariants.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

pub struct ExpertStore {
    layout: Layout,
    cfg: StoreConfig,
    arc: ArcPolicy,
    slot_of: SlotTable,
    sid_of: Vec<u32>,
    pf_of: Vec<u32>,
    stage_of: Vec<u32>,
    state: Vec<u8>,
    pin: Vec<u16>,
    pinned_now: Vec<u32>,
    staged_now: Vec<(u16, u32)>,
    pf_live: Vec<(u16, u32)>,
    free: Vec<Vec<u32>>,
    free_cnt: Vec<u32>,
    spare: Vec<Vec<u32>>,
    staging_used: Vec<u32>,
    evicted: Vec<u32>,
    uniq: Vec<u16>,
    stats: StoreStats,
    sim_no_pins: bool,
}

impl ExpertStore {
    pub fn new(layout: Layout, cfg: StoreConfig) -> Result<Self> {
        let n = layout.n_keys() as usize;
        Self::with_slot_table(layout, cfg, SlotTable::heap(n))
    }

    /// Like [`ExpertStore::new`] with the remap table in caller memory (`table.len()` = `layout.n_keys()`).
    pub fn with_slot_table(layout: Layout, cfg: StoreConfig, slot_of: SlotTable) -> Result<Self> {
        let nc = layout.classes().len();
        if cfg.slots.len() != nc || cfg.spares.len() != nc {
            return Err(StoreError::Config(format!(
                "{nc} classes, slots/spares given for {}/{}",
                cfg.slots.len(),
                cfg.spares.len()
            )));
        }
        for (ci, c) in layout.classes().iter().enumerate() {
            if cfg.slots[ci] > c.items {
                return Err(StoreError::Config(format!(
                    "class {ci}: {} slots > {} items",
                    cfg.slots[ci], c.items
                )));
            }
            if (cfg.slots[ci] as u64 + cfg.spares[ci] as u64) > i32::MAX as u64 {
                return Err(StoreError::Config("slot ids overflow i32".into()));
            }
        }
        let n = layout.n_keys() as usize;
        if slot_of.len() != n {
            return Err(StoreError::Config(format!(
                "slot table has {} entries, layout {n} keys",
                slot_of.len()
            )));
        }
        for a in slot_of.iter() {
            a.store(-1, Ordering::Relaxed);
        }
        let c: usize = cfg.slots.iter().map(|&s| s as usize).sum();
        let arc = ArcPolicy::new(c, layout.key_classes());
        // free lists pop from the end: push in reverse so slot 0 is used first
        let free = cfg.slots.iter().map(|&s| (0..s).rev().collect()).collect();
        let spare = cfg
            .slots
            .iter()
            .zip(&cfg.spares)
            .map(|(&s, &p)| (s..s + p).rev().collect())
            .collect();
        Ok(ExpertStore {
            free_cnt: cfg.slots.clone(),
            staging_used: vec![0; nc],
            stats: StoreStats {
                staging_peak: vec![0; nc],
                ..Default::default()
            },
            layout,
            cfg,
            arc,
            slot_of,
            sid_of: vec![NIL; n],
            pf_of: vec![NIL; n],
            stage_of: vec![NIL; n],
            state: vec![0; n],
            pin: vec![0; n],
            pinned_now: Vec::new(),
            staged_now: Vec::new(),
            pf_live: Vec::new(),
            free,
            spare,
            evicted: Vec::new(),
            uniq: Vec::new(),
            sim_no_pins: false,
        })
    }

    pub fn layout(&self) -> &Layout {
        &self.layout
    }
    pub fn config(&self) -> &StoreConfig {
        &self.cfg
    }
    pub fn stats(&self) -> &StoreStats {
        &self.stats
    }
    pub fn arc(&self) -> &ArcPolicy {
        &self.arc
    }
    /// The shared remap table (device mirror).
    pub fn slot_table(&self) -> SlotTable {
        self.slot_of.clone()
    }
    /// Resident and loaded: the slot the device would see.
    pub fn resident_slot(&self, k: u32) -> Option<u32> {
        let s = self.slot_of[k as usize].load(Ordering::Relaxed);
        (s >= 0).then_some(s as u32)
    }

    fn uniq_sorted(&mut self, li: u16, ids: &[u16]) -> Result<()> {
        let ne = self
            .layout
            .layers()
            .get(li as usize)
            .ok_or(StoreError::BadId {
                layer: li,
                expert: 0,
            })?
            .n_expert;
        self.uniq.clear();
        self.uniq.extend_from_slice(ids);
        self.uniq.sort_unstable();
        self.uniq.dedup();
        if let Some(&e) = self.uniq.last() {
            if e >= ne {
                return Err(StoreError::BadId {
                    layer: li,
                    expert: e,
                });
            }
        }
        Ok(())
    }

    fn pin_key(&mut self, k: u32) {
        self.pin[k as usize] += 1;
        self.pinned_now.push(k);
    }

    fn evict_victims(&mut self) {
        for i in 0..self.evicted.len() {
            let v = self.evicted[i];
            let sid = std::mem::replace(&mut self.sid_of[v as usize], NIL);
            debug_assert!(
                sid != NIL && self.pin[v as usize] == 0 && self.state[v as usize] & LOADING == 0
            );
            self.slot_of[v as usize].store(-1, Ordering::Release);
            self.free[self.arc.class_of(v) as usize].push(sid);
            self.stats.evictions += 1;
        }
        self.evicted.clear();
    }

    /// ARC-admit `k` and give it a slot from the class free list.
    fn admit(&mut self, k: u32) -> Result<u32> {
        let pin = &self.pin;
        let state = &self.state;
        let nop = self.sim_no_pins;
        let pinned = |v: u32| {
            !nop && (pin[v as usize] > 0 || state[v as usize] & (LOADING | PF_LOADING) != 0)
        };
        self.arc
            .admit(k, &mut self.free_cnt, &pinned, &mut self.evicted)?;
        self.evict_victims();
        let cls = self.arc.class_of(k) as usize;
        let sid = self.free[cls]
            .pop()
            .expect("ARC accounting: class has no free slot");
        debug_assert_eq!(self.free[cls].len() as u32, self.free_cnt[cls]);
        self.sid_of[k as usize] = sid;
        Ok(sid)
    }

    fn load(&self, k: u32, sid: u32, kind: LoadKind) -> Load {
        let (li, e) = self.layout.split_key(k);
        Load {
            key: k,
            layer: li,
            expert: e,
            class: self.arc.class_of(k),
            sid,
            kind,
        }
    }

    fn sids_for(&self, li: u16, ids: &[u16], out: &mut LayerOut, from_stage: bool) {
        for (i, &e) in ids.iter().enumerate() {
            let k = self.layout.key(li, e).expect("validated") as usize;
            let s = if from_stage && self.sid_of[k] == NIL {
                self.stage_of[k]
            } else {
                self.sid_of[k]
            };
            out.sids[i] = s as i32;
        }
    }

    /// Decode / verify / MTP layer: hits refresh ARC recency, misses are admitted (evicting while the device is
    /// blocked on this layer). The layer's experts stay pinned until [`Self::end_layer`].
    pub fn decode_layer(&mut self, li: u16, ids: &[u16], out: &mut LayerOut) -> Result<()> {
        out.reset(ids.len());
        self.uniq_sorted(li, ids)?;
        for i in 0..self.uniq.len() {
            let e = self.uniq[i];
            let k = self.layout.key(li, e)?;
            self.stats.lookups += 1;
            if self.arc.contains(k) {
                self.arc.hit(k);
                self.stats.hits += 1;
                out.hits += 1;
                if self.state[k as usize] & (LOADING | PF_LOADING) != 0 {
                    out.waits.push(k);
                }
            } else if self.pf_of[k as usize] != NIL {
                // promote a spare-slot prefetch: ARC-admit, the spare becomes the slot, the freed slot a spare
                let p = std::mem::replace(&mut self.pf_of[k as usize], NIL);
                let sid = self.admit(k)?;
                self.put_spare(self.arc.class_of(k) as usize, sid);
                self.sid_of[k as usize] = p;
                self.state[k as usize] &= !RECYCLE;
                self.pf_live.retain(|&(_, x)| x != k);
                self.stats.pf_served += 1;
                out.pf_served += 1;
                if self.state[k as usize] & PF_LOADING != 0 {
                    out.waits.push(k);
                } else {
                    self.slot_of[k as usize].store(p as i32, Ordering::Release);
                }
            } else {
                let sid = self.admit(k)?;
                self.state[k as usize] |= LOADING;
                self.stats.misses += 1;
                out.misses += 1;
                out.loads.push(self.load(k, sid, LoadKind::Demand));
            }
            self.pin_key(k);
        }
        self.sids_for(li, ids, out, false);
        Ok(())
    }

    fn take_spare(&mut self, cls: usize) -> Option<u32> {
        let s = self.spare[cls].pop()?;
        self.staging_used[cls] += 1;
        self.stats.staging_peak[cls] = self.stats.staging_peak[cls].max(self.staging_used[cls]);
        Some(s)
    }

    fn put_spare(&mut self, cls: usize, s: u32) {
        self.staging_used[cls] -= 1;
        self.spare[cls].push(s);
    }

    /// Stage cold experts of layer `li` into spare slots (prefill streamer, ahead of the layer). Returns how many
    /// were staged; stops with `StagingFull` when the class runs out of spares.
    pub fn stage(&mut self, li: u16, ids: &[u16], loads: &mut Vec<Load>) -> Result<u32> {
        self.uniq_sorted(li, ids)?;
        let mut n = 0;
        for i in 0..self.uniq.len() {
            let k = self.layout.key(li, self.uniq[i])?;
            if self.arc.contains(k) {
                continue;
            }
            let ku = k as usize;
            if self.stage_of[ku] != NIL {
                // staged earlier and released while its read was in flight: take it back for this layer
                if self.state[ku] & RECYCLE != 0 {
                    self.state[ku] &= !RECYCLE;
                    self.staged_now.push((li, k));
                }
                continue;
            }
            if self.pf_of[ku] != NIL {
                // a prefetch for this expert: use its spare as the staging slot
                self.stage_of[ku] = std::mem::replace(&mut self.pf_of[ku], NIL);
                if self.state[ku] & PF_LOADING != 0 {
                    self.state[ku] = (self.state[ku] & !PF_LOADING) | ST_LOADING;
                }
                self.state[ku] &= !RECYCLE;
                self.pf_live.retain(|&(_, x)| x != k);
                self.staged_now.push((li, k));
                continue;
            }
            let cls = self.arc.class_of(k);
            let s = self
                .take_spare(cls as usize)
                .ok_or(StoreError::StagingFull { class: cls })?;
            self.stage_of[k as usize] = s;
            self.state[k as usize] |= ST_LOADING;
            self.staged_now.push((li, k));
            loads.push(self.load(k, s, LoadKind::Stage));
            n += 1;
        }
        Ok(n)
    }

    /// Prefill layer: **bypass** (no admission, no recency refresh). Resident experts are used in place (pinned),
    /// cold ones come from staging (streamed ahead with [`Self::stage`], or read now).
    pub fn prefill_layer(&mut self, li: u16, ids: &[u16], out: &mut LayerOut) -> Result<()> {
        out.reset(ids.len());
        let mut loads = std::mem::take(&mut out.loads);
        self.stage(li, ids, &mut loads)?;
        out.loads = loads;
        // stage() left the unique ids in self.uniq
        for i in 0..self.uniq.len() {
            let k = self.layout.key(li, self.uniq[i])?;
            self.stats.prefill_lookups += 1;
            if self.arc.contains(k) {
                self.stats.prefill_hits += 1;
                out.hits += 1;
                if self.state[k as usize] & (LOADING | PF_LOADING) != 0 {
                    out.waits.push(k);
                }
                self.pin_key(k);
            } else {
                debug_assert_ne!(self.stage_of[k as usize], NIL);
                self.stats.prefill_cold += 1;
                out.staged += 1;
                if self.state[k as usize] & ST_LOADING != 0 && !out.loads.iter().any(|l| l.key == k)
                {
                    out.waits.push(k);
                }
            }
        }
        for (i, &e) in ids.iter().enumerate() {
            let k = self.layout.key(li, e)? as usize;
            let s = if self.sid_of[k] != NIL {
                self.sid_of[k]
            } else {
                self.stage_of[k]
            };
            out.sids[i] = s as i32;
        }
        Ok(())
    }

    /// Prefetch up to `max` cold experts of layer `li` from a lookahead prediction (in rank order).
    pub fn prefetch(
        &mut self,
        li: u16,
        cands: &[u16],
        max: usize,
        loads: &mut Vec<Load>,
    ) -> Result<u32> {
        let mut n = 0u32;
        for &e in cands {
            let k = self.layout.key(li, e)?;
            if self.arc.contains(k)
                || self.pf_of[k as usize] != NIL
                || self.stage_of[k as usize] != NIL
            {
                continue;
            }
            if n as usize >= max {
                break;
            }
            if self.cfg.prefetch_admit_now {
                let sid = self.admit(k)?;
                self.state[k as usize] |= LOADING;
                loads.push(self.load(k, sid, LoadKind::Prefetch));
            } else {
                let cls = self.arc.class_of(k) as usize;
                let Some(s) = self.take_spare(cls) else {
                    self.stats.pf_no_spare += 1;
                    break;
                };
                self.pf_of[k as usize] = s;
                self.state[k as usize] |= PF_LOADING;
                self.pf_live.push((li, k));
                loads.push(self.load(k, s, LoadKind::Prefetch));
            }
            self.stats.pf_issued += 1;
            n += 1;
        }
        Ok(n)
    }

    /// A read finished. Publishes `slot_of` for resident slots, recycles spares whose owner went away.
    /// Matched by slot identity (a prefetch may have become a staging slot or been promoted meanwhile).
    pub fn load_done(&mut self, l: &Load) {
        let k = l.key as usize;
        let cls = l.class as usize;
        if self.sid_of[k] == l.sid {
            self.state[k] &= !(LOADING | PF_LOADING);
            self.slot_of[k].store(l.sid as i32, Ordering::Release);
        } else if self.stage_of[k] == l.sid {
            self.state[k] &= !(ST_LOADING | PF_LOADING);
            if self.state[k] & RECYCLE != 0 {
                self.state[k] &= !RECYCLE;
                self.stage_of[k] = NIL;
                self.put_spare(cls, l.sid);
            }
        } else if self.pf_of[k] == l.sid {
            self.state[k] &= !PF_LOADING;
            if self.state[k] & RECYCLE != 0 {
                self.state[k] &= !RECYCLE;
                self.pf_of[k] = NIL;
                self.put_spare(cls, l.sid);
            }
        }
    }

    /// A read failed: the store fails closed. The key is dropped (cold again) and the error returned for the
    /// engine to abort the request.
    pub fn load_failed(&mut self, l: &Load, err: std::io::Error) -> StoreError {
        let k = l.key as usize;
        let cls = l.class as usize;
        if self.sid_of[k] == l.sid {
            // an ARC slot (demand, warm, admit-now prefetch, or a promoted prefetch): drop the key, free the slot
            self.state[k] &= !(LOADING | PF_LOADING | RECYCLE);
            self.arc.forget(l.key, &mut self.free_cnt);
            self.sid_of[k] = NIL;
            self.slot_of[k].store(-1, Ordering::Release);
            self.free[cls].push(l.sid);
        } else if self.pf_of[k] == l.sid {
            self.state[k] &= !(PF_LOADING | RECYCLE);
            self.pf_of[k] = NIL;
            self.pf_live.retain(|&(_, x)| x as usize != k);
            self.put_spare(cls, l.sid);
        } else if self.stage_of[k] == l.sid {
            self.state[k] &= !(ST_LOADING | RECYCLE);
            self.stage_of[k] = NIL;
            self.staged_now.retain(|&(_, x)| x as usize != k);
            self.put_spare(cls, l.sid);
        }
        StoreError::Io(err)
    }

    /// The device finished layer `li` (its kernels are done): unpin, recycle its staging and unused prefetches.
    pub fn end_layer(&mut self, li: u16) {
        for k in std::mem::take(&mut self.pinned_now) {
            self.pin[k as usize] -= 1;
        }
        let mut i = 0;
        while i < self.staged_now.len() {
            let (l, k) = self.staged_now[i];
            if l != li {
                i += 1;
                continue;
            }
            self.staged_now.swap_remove(i);
            let cls = self.arc.class_of(k) as usize;
            if self.state[k as usize] & ST_LOADING != 0 {
                self.state[k as usize] |= RECYCLE;
            } else {
                let s = std::mem::replace(&mut self.stage_of[k as usize], NIL);
                self.put_spare(cls, s);
            }
        }
        let mut i = 0;
        while i < self.pf_live.len() {
            let (l, k) = self.pf_live[i];
            if l != li {
                i += 1;
                continue;
            }
            self.pf_live.swap_remove(i);
            self.stats.pf_wasted += 1;
            let cls = self.arc.class_of(k) as usize;
            if self.state[k as usize] & PF_LOADING != 0 {
                self.state[k as usize] |= RECYCLE;
            } else {
                let s = std::mem::replace(&mut self.pf_of[k as usize], NIL);
                self.put_spare(cls, s);
            }
        }
    }

    /// Fill the pool at startup from a priority list (most important first: a frequency prior). Per class only
    /// as many items as there are free slots are taken (warm loads are never evicted for other warm loads); they
    /// are admitted least-important first, so the most important end at the MRU end of T1 (sim2.py `warm`).
    pub fn warm_admit(&mut self, items: &[(u16, u16)], loads: &mut Vec<Load>) -> Result<u32> {
        let mut room = self.free_cnt.clone();
        let mut take = Vec::new();
        let mut seen = vec![false; self.layout.n_keys() as usize];
        for &(li, e) in items {
            let k = self.layout.key(li, e)?;
            let c = self.arc.class_of(k) as usize;
            if self.arc.contains(k) || seen[k as usize] || room[c] == 0 {
                continue;
            }
            seen[k as usize] = true;
            room[c] -= 1;
            take.push(k);
        }
        for &k in take.iter().rev() {
            let sid = self.admit(k)?;
            self.state[k as usize] |= LOADING;
            loads.push(self.load(k, sid, LoadKind::Warm));
        }
        Ok(take.len() as u32)
    }

    /// Simulation only: disable pins (the Python simulators have none). Unsafe with a device: an in-flight
    /// layer's slot could be evicted.
    pub fn set_sim_no_pins(&mut self, on: bool) {
        self.sim_no_pins = on;
    }

    /// Export the ARC state for warm start.
    pub fn snapshot(&self) -> crate::ArcSnapshot {
        self.arc.snapshot()
    }

    /// Restore an ARC snapshot into a fresh store; returns the loads that fill the resident set.
    pub fn restore(&mut self, s: &crate::ArcSnapshot, loads: &mut Vec<Load>) -> Result<u32> {
        if !self.arc.is_empty() {
            return Err(StoreError::Warm("store is not empty".into()));
        }
        let res = self.arc.restore(s, &mut self.free_cnt);
        for &k in &res {
            let cls = self.arc.class_of(k) as usize;
            let sid = self.free[cls].pop().expect("restore accounting");
            self.sid_of[k as usize] = sid;
            self.state[k as usize] |= LOADING;
            loads.push(self.load(k, sid, LoadKind::Warm));
        }
        Ok(res.len() as u32)
    }

    /// Full consistency check (tests): no slot leaks or duplicates, remap table consistent with ARC, pins sane.
    pub fn check(&self) -> std::result::Result<(), String> {
        self.arc.check()?;
        let nc = self.layout.classes().len();
        let mut seen: Vec<Vec<u8>> = (0..nc)
            .map(|c| vec![0u8; (self.cfg.slots[c] + self.cfg.spares[c]) as usize])
            .collect();
        let mut mark = |c: usize, s: u32, what: &str| -> std::result::Result<(), String> {
            let v = seen[c]
                .get_mut(s as usize)
                .ok_or(format!("class {c}: {what} slot {s} out of range"))?;
            if *v != 0 {
                return Err(format!("class {c}: slot {s} used twice ({what})"));
            }
            *v = 1;
            Ok(())
        };
        for c in 0..nc {
            if self.free[c].len() as u32 != self.free_cnt[c] {
                return Err(format!(
                    "class {c}: free list {} != count {}",
                    self.free[c].len(),
                    self.free_cnt[c]
                ));
            }
            if self.arc.resident_in_class(c as u16) as u32 + self.free_cnt[c] != self.cfg.slots[c] {
                return Err(format!("class {c}: residents + free != slots"));
            }
            for &s in &self.free[c] {
                mark(c, s, "free")?;
            }
            for &s in &self.spare[c] {
                mark(c, s, "spare")?;
            }
        }
        for k in 0..self.layout.n_keys() {
            let ku = k as usize;
            let c = self.arc.class_of(k) as usize;
            let so = self.slot_of[ku].load(Ordering::Relaxed);
            if self.arc.contains(k) {
                if self.sid_of[ku] == NIL {
                    return Err(format!("resident key {k} without slot"));
                }
                mark(c, self.sid_of[ku], "resident")?;
                let loading = self.state[ku] & (LOADING | PF_LOADING) != 0;
                if !loading && so != self.sid_of[ku] as i32 {
                    return Err(format!("key {k}: slot_of {so} != sid {}", self.sid_of[ku]));
                }
                if loading && so != -1 {
                    return Err(format!("key {k}: loading but visible"));
                }
            } else if self.sid_of[ku] != NIL || so != -1 {
                return Err(format!(
                    "cold key {k} has slot {} / slot_of {so}",
                    self.sid_of[ku]
                ));
            }
            if self.pf_of[ku] != NIL {
                mark(c, self.pf_of[ku], "prefetch")?;
            }
            if self.stage_of[ku] != NIL {
                mark(c, self.stage_of[ku], "staged")?;
            }
        }
        for (c, s) in seen.iter().enumerate() {
            if let Some(i) = s.iter().position(|&v| v == 0) {
                return Err(format!("class {c}: slot {i} leaked"));
            }
        }
        Ok(())
    }

    /// No pins and no staging outstanding (between windows).
    pub fn is_quiescent(&self) -> bool {
        self.pinned_now.is_empty()
            && self.staged_now.is_empty()
            && self.pf_live.is_empty()
            && self.pin.iter().all(|&p| p == 0)
            && self.staging_used.iter().all(|&u| u == 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::{ClassGrouping, LayerSpec, PartSpec};
    use crate::XorShift;

    fn layout(nl: u16, ne: u16, two_classes: bool) -> Layout {
        let layers = (0..nl)
            .map(|i| LayerSpec {
                layer: i + 3,
                n_expert: ne,
                parts: vec![PartSpec {
                    file: 0,
                    offset: 0,
                    bytes: if two_classes && i % 3 == 0 { 300 } else { 200 },
                }],
            })
            .collect();
        Layout::new(layers, ClassGrouping::ExactParts).unwrap()
    }

    fn complete(st: &mut ExpertStore, out: &LayerOut) {
        for l in &out.loads {
            st.load_done(l);
        }
    }

    #[test]
    fn decode_hits_misses_and_remap() {
        let lay = layout(2, 16, false);
        let mut st = ExpertStore::new(
            lay,
            StoreConfig {
                slots: vec![8],
                spares: vec![2],
                prefetch_admit_now: false,
            },
        )
        .unwrap();
        let mut out = LayerOut::default();
        st.decode_layer(0, &[3, 1, 3, 7], &mut out).unwrap();
        assert_eq!((out.hits, out.misses, out.loads.len()), (0, 3, 3));
        assert!(
            st.slot_table()[st.layout().key(0, 3).unwrap() as usize].load(Ordering::Relaxed) < 0
        );
        complete(&mut st, &out);
        st.end_layer(0);
        assert_eq!(out.sids[0], out.sids[2]);
        for (i, &e) in [3u16, 1, 3, 7].iter().enumerate() {
            let k = st.layout().key(0, e).unwrap();
            assert_eq!(st.resident_slot(k), Some(out.sids[i] as u32));
        }
        st.decode_layer(0, &[1, 7], &mut out).unwrap();
        assert_eq!((out.hits, out.misses), (2, 0));
        st.end_layer(0);
        st.check().unwrap();
        assert!(st.is_quiescent());
    }

    #[test]
    fn prefill_bypasses_pool() {
        let lay = layout(1, 32, false);
        let mut st = ExpertStore::new(
            lay,
            StoreConfig {
                slots: vec![4],
                spares: vec![8],
                prefetch_admit_now: false,
            },
        )
        .unwrap();
        let mut out = LayerOut::default();
        st.decode_layer(0, &[0, 1], &mut out).unwrap();
        complete(&mut st, &out);
        st.end_layer(0);
        let before = st.snapshot();
        st.prefill_layer(0, &[0, 1, 2, 3, 4, 5], &mut out).unwrap();
        assert_eq!(out.hits, 2);
        assert_eq!(out.staged, 4);
        assert_eq!(out.loads.len(), 4);
        assert!(out
            .loads
            .iter()
            .all(|l| l.kind == LoadKind::Stage && l.sid >= 4));
        complete(&mut st, &out);
        st.end_layer(0);
        assert_eq!(st.snapshot(), before, "prefill must not touch ARC");
        st.check().unwrap();
        assert!(st.is_quiescent());
        // staging overflow is reported, not silently admitted
        let r = st.prefill_layer(0, &(2..20).collect::<Vec<u16>>(), &mut out);
        assert!(matches!(r, Err(StoreError::StagingFull { .. })));
    }

    #[test]
    fn spare_prefetch_promotes_without_copy() {
        let lay = layout(2, 16, false);
        let mut st = ExpertStore::new(
            lay,
            StoreConfig {
                slots: vec![4],
                spares: vec![2],
                prefetch_admit_now: false,
            },
        )
        .unwrap();
        let mut out = LayerOut::default();
        for e in 0..4u16 {
            st.decode_layer(0, &[e], &mut out).unwrap();
            complete(&mut st, &out);
            st.end_layer(0);
        }
        let mut loads = Vec::new();
        assert_eq!(st.prefetch(1, &[9, 10, 11], 1, &mut loads).unwrap(), 1);
        let pf_sid = loads[0].sid;
        assert!(pf_sid >= 4);
        st.check().unwrap();
        st.load_done(&loads[0]);
        st.decode_layer(1, &[9], &mut out).unwrap();
        assert_eq!((out.misses, out.pf_served, out.loads.len()), (0, 1, 0));
        assert_eq!(out.sids[0], pf_sid as i32);
        st.end_layer(1);
        st.check().unwrap();
        // unused prefetch is recycled at its layer's end
        loads.clear();
        st.prefetch(1, &[12], 1, &mut loads).unwrap();
        st.decode_layer(1, &[9], &mut out).unwrap();
        st.end_layer(1);
        assert_eq!(st.stats().pf_wasted, 1);
        st.load_done(&loads[0]);
        st.check().unwrap();
        assert!(st.is_quiescent());
    }

    #[test]
    fn property_random_protocol() {
        // random mixes of decode / prefill / prefetch / stage / failures over multi-class layouts:
        // after every step: no slot leaks, remap consistent, pinned never evicted
        for seed in 0..30u64 {
            let mut r = XorShift::new(seed);
            let nl = 2 + r.below(5) as u16;
            let ne = 8 + r.below(40) as u16;
            let lay = layout(nl, ne, true);
            let slots = lay
                .plan_slots(lay.total_bytes() * (2 + r.below(6)) / 10)
                .iter()
                .map(|&s| s.max(8))
                .collect::<Vec<_>>();
            let nc = slots.len();
            let mut st = ExpertStore::new(
                lay,
                StoreConfig {
                    slots,
                    spares: vec![12; nc],
                    prefetch_admit_now: r.below(4) == 0,
                },
            )
            .unwrap();
            let mut out = LayerOut::default();
            let mut pending: Vec<Load> = Vec::new();
            for step in 0..800 {
                let li = r.below(nl as u64) as u16;
                let ids: Vec<u16> = (0..1 + r.below(6))
                    .map(|_| r.below(ne as u64) as u16)
                    .collect();
                if r.below(3) == 0 {
                    let cands: Vec<u16> = (0..3).map(|_| r.below(ne as u64) as u16).collect();
                    st.prefetch(li, &cands, 1 + r.below(2) as usize, &mut pending)
                        .unwrap();
                }
                let res = if r.below(5) == 0 {
                    st.prefill_layer(li, &ids, &mut out)
                } else {
                    st.decode_layer(li, &ids, &mut out)
                };
                match res {
                    Ok(()) => {
                        // pinned experts of this layer are resident or staged, and their sids are distinct per key
                        pending.extend(out.loads.iter().copied());
                        // complete everything the layer needs (in random order), maybe fail one
                        let mut v: Vec<Load> = std::mem::take(&mut pending);
                        let n = v.len();
                        for i in 0..n {
                            let j = i + r.below((n - i) as u64) as usize;
                            v.swap(i, j);
                        }
                        let keep = if r.below(2) == 0 {
                            r.below(n as u64 + 1) as usize
                        } else {
                            0
                        };
                        for l in &v[keep..] {
                            if r.below(50) == 0 && l.kind != LoadKind::Demand {
                                let _ = st.load_failed(l, std::io::Error::other("injected"));
                            } else {
                                st.load_done(l);
                            }
                        }
                        // loads the layer itself needs must complete before end_layer; carry the rest
                        let needed: Vec<u32> = out
                            .loads
                            .iter()
                            .map(|l| l.key)
                            .chain(out.waits.iter().copied())
                            .collect();
                        for l in &v[..keep] {
                            if needed.contains(&l.key) {
                                st.load_done(l);
                            } else {
                                pending.push(*l);
                            }
                        }
                        for (i, &e) in ids.iter().enumerate() {
                            let k = st.layout().key(li, e).unwrap();
                            assert!(out.sids[i] >= 0, "seed {seed} step {step}: no sid");
                            if st.arc().contains(k) {
                                assert_eq!(
                                    st.resident_slot(k),
                                    Some(out.sids[i] as u32),
                                    "seed {seed} step {step}"
                                );
                            }
                        }
                        st.end_layer(li);
                    }
                    Err(StoreError::StagingFull { .. }) | Err(StoreError::AllPinned { .. }) => {
                        for l in std::mem::take(&mut pending).iter().chain(out.loads.iter()) {
                            st.load_done(l);
                        }
                        st.end_layer(li);
                    }
                    Err(e) => panic!("seed {seed} step {step}: {e}"),
                }
                st.check()
                    .unwrap_or_else(|e| panic!("seed {seed} step {step}: {e}"));
            }
            for l in std::mem::take(&mut pending) {
                st.load_done(&l);
            }
            for li in 0..nl {
                st.end_layer(li);
            }
            st.check().unwrap();
            assert!(st.is_quiescent(), "seed {seed}: pins/staging leaked");
        }
    }

    #[test]
    fn warm_restore_matches() {
        let lay = layout(3, 16, true);
        let slots = lay.plan_slots(lay.total_bytes() / 2);
        let nc = slots.len();
        let cfg = StoreConfig {
            slots,
            spares: vec![2; nc],
            prefetch_admit_now: false,
        };
        let mut st = ExpertStore::new(lay.clone(), cfg.clone()).unwrap();
        let mut r = XorShift::new(5);
        let mut out = LayerOut::default();
        for _ in 0..500 {
            let li = r.below(3) as u16;
            st.decode_layer(li, &[r.below(16) as u16, r.below(6) as u16], &mut out)
                .unwrap();
            complete(&mut st, &out);
            st.end_layer(li);
        }
        let snap = st.snapshot();
        let mut st2 = ExpertStore::new(lay, cfg).unwrap();
        let mut loads = Vec::new();
        st2.restore(&snap, &mut loads).unwrap();
        for l in &loads {
            st2.load_done(l);
        }
        assert_eq!(st2.snapshot(), snap);
        st2.check().unwrap();
    }
}
