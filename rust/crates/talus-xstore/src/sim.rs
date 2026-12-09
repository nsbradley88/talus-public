//! Trace replay through the real store, with a simulated device and NVMe latency model.
//!
//! Two drivers:
//! * [`replay`]: direct calls in trace order (fast; the policy numbers). With a one-class layout and
//!   `prefetch_admit_now` it reproduces `rd-nvx/tools/sim2.py` / `ds_sim.py` decision for decision.
//! * [`replay_protocol`]: the same windows as device calls through the miss ring ([`crate::ring`]) on two
//!   threads (mock device + host service). Used to show the protocol yields the identical store history.
//!
//! Latency model (the laptop, measured in wave 1, design §1.1/§5.3):
//! * Python model (`sim2.py`): per window with misses, `max(1.63 ms, n × 8.98 MB / 6.7 GB/s)`.
//! * Per-layer model (what the protocol does): every layer with misses blocks once: wake (8.3 µs, waitprobe
//!   graph p50) + `max(lat1(B), n × B / bw)`, `lat1(B) = 0.45 ms + B / 7.4 GB/s` (fit of rd-nvx io.out QD1:
//!   2.69 MB 0.81 ms, 7.45 MB 1.47 ms, 8.98 MB 1.63 ms, 16.8 MB 2.71 ms). Misses in different layers of one
//!   window cannot overlap (layer L+1's routing is unknown until L ran), so this is the honest one.

use std::sync::Arc;

use crate::layout::{ClassGrouping, LayerSpec, Layout, PartSpec};
use crate::ring::{
    run_pair, DeviceCall, HostService, InstantExec, MockDevice, Shared, PHASE_DECODE, PHASE_PREFILL,
};
use crate::store::{ExpertStore, LayerOut, LoadKind};
use crate::trace::{Request, WinKind};
use crate::Result;

pub const GIB: f64 = (1u64 << 30) as f64;

#[derive(Clone, Debug)]
pub struct Latency {
    pub lat1_ms_python: f64,
    pub bytes_python: f64,
    pub bw: f64,
    pub lat_a_ms: f64,
    pub lat_bw: f64,
    pub wake_ms: f64,
}

impl Default for Latency {
    fn default() -> Self {
        Latency {
            lat1_ms_python: 1.63,
            bytes_python: 8.98e6,
            bw: 6.7e9,
            lat_a_ms: 0.45,
            lat_bw: 7.4e9,
            wake_ms: 0.0083,
        }
    }
}

impl Latency {
    pub fn desktop() -> Self {
        // the desktop: 2.63 ms at 8.56 MiB QD1, 4.5 GB/s plateau (wave 1 io-the desktop.out)
        Latency {
            lat1_ms_python: 2.63,
            bytes_python: 8.98e6,
            bw: 4.5e9,
            lat_a_ms: 0.63,
            lat_bw: 4.5e9,
            wake_ms: 0.0083,
        }
    }
    /// One layer's stall for `n` misses of `b` bytes each (all reads in flight together).
    pub fn layer_ms(&self, n: u32, b: f64) -> f64 {
        if n == 0 {
            return 0.0;
        }
        let lat1 = self.lat_a_ms + b / self.lat_bw * 1e3;
        self.wake_ms + lat1.max(n as f64 * b / self.bw * 1e3)
    }
    pub fn window_ms_python(&self, n: u32) -> f64 {
        if n == 0 {
            0.0
        } else {
            self.lat1_ms_python
                .max(n as f64 * self.bytes_python / self.bw * 1e3)
        }
    }
}

#[derive(Clone, Debug)]
pub struct ReplayCfg {
    /// Prefetch slots per layer from the d=1 lookahead (GLM decode windows only), 0 = off.
    pub prefetch: usize,
    /// Run prefill windows through `prefill_layer` (bypass + staging) instead of skipping them.
    pub prefill: bool,
    /// Decode windows (non-prefill) used only to warm the pool before measuring (ds_sim WARM).
    pub warm_windows: usize,
    pub latency: Latency,
    /// Prefill compute rate for the streaming TTFT model (tok/s), 0 = skip.
    pub prefill_tps: f64,
    /// Bytes per expert by layer index for the byte/TTFT accounting (default: the layout's).
    pub layer_bytes: Option<Vec<f64>>,
}

#[derive(Clone, Debug, Default)]
pub struct ReplayResult {
    pub decode_rounds: u64,
    pub measured_windows: u64,
    pub lookups: u64,
    pub misses: u64,
    pub pf_useful: u64,
    pub pf_wasted: u64,
    pub layer_events: u64,
    pub stall_ms_python: f64,
    pub stall_ms_layer: f64,
    pub prefill_windows: u64,
    pub prefill_cold: u64,
    pub prefill_cold_bytes: f64,
    pub prefill_max_cold_per_layer: u32,
    /// per request with a prompt: extra TTFT (s) of layer-pipelined streaming at `bw` vs compute at prefill_tps
    pub ttft_extra_s: Vec<f64>,
    pub per_window: Vec<u32>,
}

impl ReplayResult {
    pub fn miss_per_token(&self, tokens: u64) -> f64 {
        self.misses as f64 / tokens.max(1) as f64
    }
}

/// Replay `reqs` through `store`. Loads complete immediately (the latency is accounted, not slept).
pub fn replay(store: &mut ExpertStore, reqs: &[Request], cfg: &ReplayCfg) -> Result<ReplayResult> {
    let mut res = ReplayResult::default();
    let mut out = LayerOut::default();
    let mut loads = Vec::new();
    let mut di = 0usize;
    let lay_bytes: Vec<f64> = match &cfg.layer_bytes {
        Some(b) => b.clone(),
        None => store
            .layout()
            .layers()
            .iter()
            .map(|l| l.expert_bytes() as f64)
            .collect(),
    };
    for q in reqs {
        let mut chunks: Vec<(u32, f64)> = Vec::new();
        for w in &q.windows {
            if w.kind == WinKind::Prefill {
                if !cfg.prefill {
                    continue;
                }
                res.prefill_windows += 1;
                let mut bytes = 0.0;
                for (il, ids) in &w.demand {
                    let Some(li) = store.layout().layer_index(*il) else {
                        continue;
                    };
                    store.prefill_layer(li, ids, &mut out)?;
                    for l in &out.loads {
                        store.load_done(l);
                    }
                    res.prefill_cold += out.staged as u64;
                    res.prefill_max_cold_per_layer = res.prefill_max_cold_per_layer.max(out.staged);
                    bytes += out.staged as f64 * lay_bytes[li as usize];
                    store.end_layer(li);
                }
                res.prefill_cold_bytes += bytes;
                chunks.push((w.rows, bytes));
                continue;
            }
            if w.kind == WinKind::Decode {
                res.decode_rounds += 1;
            }
            di += 1;
            let meas = di > cfg.warm_windows;
            let mut n_win = 0u32;
            for (il, ids) in &w.demand {
                let Some(li) = store.layout().layer_index(*il) else {
                    continue;
                };
                if cfg.prefetch > 0 && w.kind == WinKind::Decode {
                    if let Some(a) = w.ahead_for(*il) {
                        loads.clear();
                        store.prefetch(li, a, cfg.prefetch, &mut loads)?;
                        for l in &loads {
                            if meas {
                                if ids.binary_search(&l.expert).is_ok() {
                                    res.pf_useful += 1;
                                } else {
                                    res.pf_wasted += 1;
                                }
                            }
                            store.load_done(l);
                        }
                    }
                }
                store.decode_layer(li, ids, &mut out)?;
                for l in &out.loads {
                    debug_assert_eq!(l.kind, LoadKind::Demand);
                    store.load_done(l);
                }
                store.end_layer(li);
                if meas {
                    res.lookups += ids.len() as u64;
                    n_win += out.misses;
                    if out.misses > 0 {
                        res.layer_events += 1;
                        res.stall_ms_layer +=
                            cfg.latency.layer_ms(out.misses, lay_bytes[li as usize]);
                    }
                }
            }
            if meas {
                res.measured_windows += 1;
                res.misses += n_win as u64;
                res.stall_ms_python += cfg.latency.window_ms_python(n_win);
                res.per_window.push(n_win);
            }
        }
        if cfg.prefill_tps > 0.0 && !chunks.is_empty() {
            let ex: f64 = chunks
                .iter()
                .map(|&(r, b)| (b / cfg.latency.bw - r as f64 / cfg.prefill_tps).max(0.0))
                .sum();
            res.ttft_extra_s.push(ex);
        }
    }
    Ok(res)
}

/// Device script for a trace: one call per (window, layer), prefill windows as PHASE_PREFILL, lookahead ids of
/// layer L+1 carried by layer L's call (decode windows) when `prefetch`.
pub fn device_calls(layout: &Layout, reqs: &[Request], prefetch: bool) -> Vec<Vec<DeviceCall>> {
    let mut out = Vec::new();
    for q in reqs {
        for w in &q.windows {
            let layers: Vec<&(u16, Vec<u16>)> = w
                .demand
                .iter()
                .filter(|(il, _)| layout.layer_index(*il).is_some())
                .collect();
            let mut calls = Vec::with_capacity(layers.len());
            for (i, (il, ids)) in layers.iter().enumerate() {
                let next = layers.get(i + 1).map(|x| x.0);
                let ahead = match (prefetch && w.kind == WinKind::Decode, next) {
                    (true, Some(n)) => w.ahead_for(n).map(|a| a.to_vec()).unwrap_or_default(),
                    _ => Vec::new(),
                };
                calls.push(DeviceCall {
                    layer: *il,
                    site: i as u16,
                    phase: if w.kind == WinKind::Prefill {
                        PHASE_PREFILL
                    } else {
                        PHASE_DECODE
                    },
                    ids: ids.clone(),
                    ahead_layer: next.unwrap_or(0),
                    ahead,
                });
            }
            out.push(calls);
        }
    }
    out
}

/// Protocol replay result: per-window device miss counts and the host's store after the run.
pub struct ProtocolRun {
    pub store: ExpertStore,
    pub device_calls: u64,
    pub device_miss_calls: u64,
    pub host_records: u64,
    pub wall_s: f64,
    pub mean_wait_us: f64,
}

pub fn replay_protocol(
    store: ExpertStore,
    reqs: &[Request],
    prefetch: usize,
) -> std::result::Result<ProtocolRun, String> {
    let layout = store.layout().clone();
    let calls = device_calls(&layout, reqs, prefetch > 0);
    let nsites = calls.iter().map(|c| c.len()).max().unwrap_or(1).max(1);
    let shared = Shared::new(nsites);
    let table = store.slot_table();
    let host = HostService::new(store, InstantExec::default(), shared.clone(), prefetch);
    let dev = MockDevice::new(shared, table, layout);
    let t0 = std::time::Instant::now();
    let calls = Arc::new(calls);
    let c2 = calls.clone();
    let (hr, dr) = run_pair(host, dev, move |d| {
        for w in c2.iter() {
            for c in w {
                d.call(c, &mut |_, _, _| {})?;
            }
        }
        Ok(())
    });
    let wall = t0.elapsed().as_secs_f64();
    let host = hr.map_err(|e| e.to_string())?;
    let dev = dr?;
    Ok(ProtocolRun {
        device_calls: dev.stats.calls,
        device_miss_calls: dev.stats.miss_calls,
        host_records: host.stats.records,
        wall_s: wall,
        mean_wait_us: dev.stats.waits_ns as f64 / 1e3 / dev.stats.miss_calls.max(1) as f64,
        store: host.store,
    })
}

/// GLM-4.x routed experts as rd-nvx models them (sim.py `exp_bytes`): layers 3..=44 + MTP 45, 288 experts;
/// 8,978,432 B per expert, layer 11 10,813,440 B, MTP 9,109,504 B (one part each: classes by size).
pub fn glm_layout(grouping: ClassGrouping, include_mtp: bool) -> Layout {
    let eb = |il: u16| -> u64 {
        let mib: u64 = match il {
            11 => 2970,
            45 => 2502,
            _ => 2466,
        };
        (mib << 20) / 288
    };
    let mut off = 0u64;
    let mut layers = Vec::new();
    for il in (3..=44).chain(include_mtp.then_some(45)) {
        let b = eb(il);
        layers.push(LayerSpec {
            layer: il,
            n_expert: 288,
            parts: vec![PartSpec {
                file: 0,
                offset: off,
                bytes: b,
            }],
        });
        off += b * 288;
    }
    Layout::new(layers, grouping).expect("glm layout")
}

/// DeepSeek V4.1 routed experts from a GGUF tensor table (`ds_*_tensors.json`: name, bytes), 384 experts,
/// parts = gate/up/down in name order. Also returns ds_sim.py's float per-layer bytes (sum of bytes/384 per
/// tensor in file order), which the Python-compatible capacity uses.
pub fn ds_layout(
    tensors_json: &str,
    grouping: ClassGrouping,
) -> std::io::Result<(Layout, Vec<(u16, f64)>)> {
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(tensors_json)?)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    let arr = v
        .as_array()
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "tensor list"))?;
    let mut parts: std::collections::BTreeMap<u16, Vec<(String, u64)>> = Default::default();
    let mut fl: Vec<(u16, f64)> = Vec::new();
    for t in arr {
        let name = t["name"].as_str().unwrap_or("");
        if !name.contains("_exps") {
            continue;
        }
        let il: u16 = name
            .split('.')
            .nth(1)
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let b = t["bytes"].as_u64().unwrap_or(0);
        parts.entry(il).or_default().push((name.to_string(), b));
        match fl.iter_mut().find(|(l, _)| *l == il) {
            Some(x) => x.1 += b as f64 / 384.0,
            None => fl.push((il, b as f64 / 384.0)),
        }
    }
    let mut off = 0u64;
    let mut layers = Vec::new();
    for (il, mut ps) in parts {
        ps.sort();
        let specs = ps
            .iter()
            .enumerate()
            .map(|(i, (_, b))| {
                let p = PartSpec {
                    file: 0,
                    offset: off,
                    bytes: b / 384,
                };
                off += b + 32 * (i as u64 + 1);
                p
            })
            .collect();
        layers.push(LayerSpec {
            layer: il,
            n_expert: 384,
            parts: specs,
        });
    }
    Ok((
        Layout::new(layers, grouping).map_err(|e| std::io::Error::other(e.to_string()))?,
        fl,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::StoreConfig;
    use crate::trace::Window;
    use crate::XorShift;

    fn synth_reqs(seed: u64, n_win: usize, layers: &[u16], ne: u16) -> Vec<Request> {
        let mut r = XorShift::new(seed);
        let mut windows = Vec::new();
        for w in 0..n_win {
            let kind = if w % 50 == 0 {
                WinKind::Prefill
            } else if w % 3 == 0 {
                WinKind::Mtp
            } else {
                WinKind::Decode
            };
            let rows = if kind == WinKind::Prefill { 64 } else { 2 };
            let hot = (w / 200) as u64 * 9;
            let demand = layers
                .iter()
                .map(|&il| {
                    let mut v: Vec<u16> = (0..rows * 4)
                        .map(|_| {
                            if r.below(6) == 0 {
                                r.below(ne as u64) as u16
                            } else {
                                ((hot + r.below(20)) % ne as u64) as u16
                            }
                        })
                        .collect();
                    v.sort_unstable();
                    v.dedup();
                    (il, v)
                })
                .collect();
            let ahead1 = layers
                .iter()
                .map(|&il| {
                    (
                        il,
                        (0..6)
                            .map(|_| ((hot + r.below(20)) % ne as u64) as u16)
                            .collect(),
                    )
                })
                .collect();
            windows.push(Window {
                kind,
                pos0: w as u32,
                rows: rows as u32,
                demand,
                ahead1,
            });
        }
        vec![Request {
            kind: "synth".into(),
            prompt_tokens: 0,
            completion_tokens: n_win as u64,
            windows,
        }]
    }

    #[test]
    fn protocol_replay_matches_direct() {
        let layers: Vec<LayerSpec> = (0..6u16)
            .map(|i| LayerSpec {
                layer: 3 + i,
                n_expert: 64,
                parts: vec![PartSpec {
                    file: 0,
                    offset: 0,
                    bytes: if i == 2 { 3000 } else { 2000 },
                }],
            })
            .collect();
        let lay = Layout::new(layers, ClassGrouping::ExactParts).unwrap();
        let reqs = synth_reqs(3, 1500, &(3..9).collect::<Vec<_>>(), 64);
        let slots = lay.plan_slots(lay.total_bytes() * 4 / 10);
        let cfg = StoreConfig {
            slots: slots.clone(),
            spares: vec![80; slots.len()],
            prefetch_admit_now: false,
        };
        let mut direct = ExpertStore::new(lay.clone(), cfg.clone()).unwrap();
        let rc = ReplayCfg {
            prefetch: 0,
            prefill: true,
            warm_windows: 0,
            latency: Latency::default(),
            prefill_tps: 0.0,
            layer_bytes: None,
        };
        let r = replay(&mut direct, &reqs, &rc).unwrap();
        let proto = replay_protocol(ExpertStore::new(lay, cfg).unwrap(), &reqs, 0).unwrap();
        assert_eq!(
            proto.store.snapshot(),
            direct.snapshot(),
            "ARC state differs"
        );
        assert_eq!(proto.store.stats(), direct.stats());
        assert_eq!(proto.device_calls, proto.host_records);
        assert!(r.misses > 0 && proto.device_miss_calls > 0);
        proto.store.check().unwrap();
    }
}
