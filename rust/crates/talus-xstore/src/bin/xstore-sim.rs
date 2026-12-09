//! xstore-sim: replay the recorded GLM / DeepSeek routing traces through the real expert-store code.
//!
//!   xstore-sim glm  --data DIR --prior FILE [--out JSON]   (DIR = rd-nvx/data; FILE = pyref's glm_prior.txt)
//!   xstore-sim ds   --data DIR [--out JSON]                (DIR = rd-nvx/data/ds)
//!
//! glm: (1) Python-compatible runs (one class, item-count ARC, imatrix warm prior, prefetch admitted at once)
//! to compare with sim2.py; (2) the real pool (exact size classes, byte budget, spare-slot prefetch,
//! MTP in the pool or resident) with the per-layer stall model; (3) protocol replay (mock device + host thread
//! through the miss ring) checked identical to the direct replay; (4) warm-start persistence.
//! ds: Python-compatible ds_sim.py rows (WARM 0.3) and ds_prefill.py TTFT, then the real IQ1_M / IQ2_XXS /
//! IQ2_XS tensor tables with prefill bypass + staging and the warm-start TTFT effect.

use std::collections::BTreeMap;
use std::time::Instant;

use serde_json::{json, Value};
use talus_xstore::layout::ClassGrouping;
use talus_xstore::sim::{
    ds_layout, glm_layout, replay, replay_protocol, Latency, ReplayCfg, ReplayResult, GIB,
};
use talus_xstore::trace::{load_ds, load_glm, Request, WinKind};
use talus_xstore::{warm, ExpertStore, Layout, StoreConfig};

fn arg(args: &[String], k: &str) -> Option<String> {
    args.iter()
        .position(|a| a == k)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn die(m: &str) -> ! {
    eprintln!("xstore-sim: {m}");
    std::process::exit(2)
}

fn store(lay: &Layout, slots: Vec<u32>, spares: u32, admit_now: bool) -> ExpertStore {
    let n = slots.len();
    ExpertStore::new(
        lay.clone(),
        StoreConfig {
            slots,
            spares: vec![spares; n],
            prefetch_admit_now: admit_now,
        },
    )
    .unwrap_or_else(|e| die(&e.to_string()))
}

fn warm_prior(st: &mut ExpertStore, prior: &[(u16, u16)], cap: f64, eb: &dyn Fn(u16) -> f64) {
    let mut used = 0.0;
    let mut n = 0;
    for &(il, _) in prior {
        if used + eb(il) > cap * 0.999 {
            break;
        }
        used += eb(il);
        n += 1;
    }
    let items: Vec<(u16, u16)> = prior[..n]
        .iter()
        .filter_map(|&(il, e)| st.layout().layer_index(il).map(|li| (li, e)))
        .collect();
    let mut loads = Vec::new();
    st.warm_admit(&items, &mut loads)
        .unwrap_or_else(|e| die(&e.to_string()));
    for l in &loads {
        st.load_done(l);
    }
}

fn row(r: &ReplayResult, gen: u64, rounds: u64, round_ms: f64, base_tps: f64) -> Value {
    let py_round = r.stall_ms_python / rounds.max(1) as f64;
    let ly_round = r.stall_ms_layer / rounds.max(1) as f64;
    json!({
        "misses": r.misses, "lookups": r.lookups,
        "miss_per_token": (r.misses as f64 / gen.max(1) as f64 * 1000.0).round() / 1000.0,
        "hit_rate": 1.0 - r.misses as f64 / r.lookups.max(1) as f64,
        "pf_useful": r.pf_useful, "pf_wasted": r.pf_wasted,
        "stall_ms_per_round_python": (py_round * 100.0).round() / 100.0,
        "stall_ms_per_round_layer": (ly_round * 100.0).round() / 100.0,
        "layer_events_per_round": r.layer_events as f64 / rounds.max(1) as f64,
        "tps_python_model": base_tps / (1.0 + py_round / round_ms),
        "tps_layer_model": base_tps / (1.0 + ly_round / round_ms),
    })
}

/// Decompose the real-pool penalty vs the Python model at one budget:
/// (a) `single_bytes`: one global class with the byte-accurate slot count (an ideal elastic pool);
/// (b) `exact_prop`: exact size classes, slots split proportionally to class bytes (what plan_slots does);
/// (c) `exact_arc_split`: exact classes, slots split by where a global ARC kept experts after the calibration
///     requests (what a warm-start file of the previous run provides).
fn decomp(
    exact: &Layout,
    single: &Layout,
    reqs: &[Request],
    calib: &[Request],
    budget: f64,
    cfg: &ReplayCfg,
    warm: &dyn Fn(&mut ExpertStore),
) -> Value {
    let prop = exact.plan_slots(budget as u64);
    let c: u32 = prop.iter().sum();
    let one = |lay: &Layout, slots: Vec<u32>, rq: &[Request]| -> (ExpertStore, ReplayResult) {
        let mut st = store(lay, slots, 400, false);
        warm(&mut st);
        let r = replay(&mut st, rq, cfg).unwrap_or_else(|e| die(&e.to_string()));
        (st, r)
    };
    let (_, a) = one(single, vec![c], reqs);
    let (_, b) = one(exact, prop.clone(), reqs);
    let (cal, _) = one(single, vec![c], calib);
    let snap = cal.snapshot();
    let nc = exact.classes().len();
    let mut res_c = vec![0f64; nc];
    for &k in snap.t1.iter().chain(&snap.t2) {
        let (li, _) = exact.split_key(k);
        res_c[exact.class_of_layer(li) as usize] += 1.0;
    }
    let bytes: Vec<f64> = exact
        .classes()
        .iter()
        .map(|c| c.expert_bytes as f64)
        .collect();
    let scale = budget
        / res_c
            .iter()
            .zip(&bytes)
            .map(|(r, b)| r * b)
            .sum::<f64>()
            .max(1.0);
    let split: Vec<u32> = (0..nc)
        .map(|i| ((res_c[i] * scale).floor() as u32).min(exact.classes()[i].items))
        .collect();
    let (_, d) = one(exact, split.clone(), reqs);
    let f = |r: &ReplayResult| {
        json!({"misses": r.misses, "windows": r.measured_windows, "stall_ms_layer": r.stall_ms_layer,
               "layer_events": r.layer_events})
    };
    json!({"budget_gib": budget / GIB, "slots_single": c, "slots_prop": prop, "slots_arc_split": split,
           "single_bytes": f(&a), "exact_prop": f(&b), "exact_arc_split": f(&d)})
}

fn glm(args: &[String]) -> Value {
    let data = arg(args, "--data").unwrap_or_else(|| die("--data"));
    let prior_path = arg(args, "--prior").unwrap_or_else(|| die("--prior"));
    let t0 = Instant::now();
    let mut reqs: Vec<Request> = Vec::new();
    for p in ["nvx-trA", "nvx-trB", "nvx-trC"] {
        reqs.extend(load_glm(&format!("{data}/{p}")).unwrap_or_else(|e| die(&format!("{p}: {e}"))));
    }
    let prior: Vec<(u16, u16)> = std::fs::read_to_string(&prior_path)
        .unwrap_or_else(|e| die(&e.to_string()))
        .lines()
        .filter_map(|l| {
            let mut it = l.split_whitespace().map(|x| x.parse::<u16>());
            Some((it.next()?.ok()?, it.next()?.ok()?))
        })
        .collect();
    let gen: u64 = reqs.iter().map(|q| q.completion_tokens).sum();
    let mut kinds: BTreeMap<String, u64> = BTreeMap::new();
    for q in &reqs {
        for w in &q.windows {
            *kinds.entry(format!("{:?}", w.kind)).or_default() += 1;
        }
    }
    let rounds = kinds.get("Decode").copied().unwrap_or(0);
    eprintln!(
        "glm: {} requests, windows {kinds:?}, gen {gen}, load {:.1}s",
        reqs.len(),
        t0.elapsed().as_secs_f64()
    );
    let eb = |il: u16| -> f64 {
        (match il {
            11 => 2970u64 << 20,
            45 => 2502 << 20,
            _ => 2466 << 20,
        } / 288) as f64
    };
    let all: f64 = (3..=45).map(|il| eb(il) * 288.0).sum();
    let trunk: f64 = (3..=44).map(|il| eb(il) * 288.0).sum();
    let frees = [2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 20.0, 30.0];
    let lat = Latency::default();
    let base = |pf: usize, prefill: bool| ReplayCfg {
        prefetch: pf,
        prefill,
        warm_windows: 0,
        latency: lat.clone(),
        prefill_tps: 0.0,
        layer_bytes: None,
    };
    let mut res = json!({"gen_tokens": gen, "decode_rounds": rounds, "windows": kinds});
    // (1) Python-compatible
    let single = glm_layout(ClassGrouping::Single, true);
    let mut py = Vec::new();
    for &free in &frees {
        for pf in [0usize, 1] {
            let cap = all - free * GIB;
            let c = (cap / eb(3)).floor() as u32;
            let mut st = store(&single, vec![c], 64, true);
            st.set_sim_no_pins(true);
            warm_prior(&mut st, &prior, cap, &eb);
            let t = Instant::now();
            let r =
                replay(&mut st, &reqs, &base(pf, false)).unwrap_or_else(|e| die(&e.to_string()));
            let mut pinned = store(&single, vec![c], 64, true);
            warm_prior(&mut pinned, &prior, cap, &eb);
            let rp = replay(&mut pinned, &reqs, &base(pf, false))
                .unwrap_or_else(|e| die(&e.to_string()));
            let mut v = row(&r, gen, rounds, 83.0, 30.0);
            v["misses_with_layer_pins"] = json!(rp.misses);
            v["free_gib"] = json!(free);
            v["prefetch"] = json!(pf);
            v["arc_c"] = json!(c);
            v["secs"] = json!(t.elapsed().as_secs_f64());
            eprintln!("py-compat free {free} pf {pf}: {v}");
            py.push(v);
        }
    }
    res["python_compat"] = json!(py);
    // (2) real pool: exact classes, byte budget, spare-slot prefetch, prefill bypass on; MTP in pool or resident
    let exact = glm_layout(ClassGrouping::ExactParts, true);
    let exact_nomtp = glm_layout(ClassGrouping::ExactParts, false);
    let mut real = Vec::new();
    for &free in &frees {
        for (name, lay, budget, pf) in [
            ("exact_mtp_in_pool", &exact, all - free * GIB, 0usize),
            ("exact_mtp_in_pool_pf1_spare", &exact, all - free * GIB, 1),
            ("exact_mtp_resident", &exact_nomtp, trunk - free * GIB, 0),
            (
                "exact_mtp_resident_pf1_spare",
                &exact_nomtp,
                trunk - free * GIB,
                1,
            ),
        ] {
            let slots = lay.plan_slots(budget as u64);
            let mut st = store(lay, slots.clone(), 300, false);
            warm_prior(&mut st, &prior, budget, &eb);
            let r = replay(&mut st, &reqs, &base(pf, true)).unwrap_or_else(|e| die(&e.to_string()));
            st.check().unwrap_or_else(|e| die(&format!("{name}: {e}")));
            let mut v = row(&r, gen, rounds, 83.0, 30.0);
            v["mode"] = json!(name);
            v["free_gib"] = json!(free);
            v["slots"] = json!(slots);
            v["prefill_max_cold_per_layer"] = json!(r.prefill_max_cold_per_layer);
            v["staging_peak"] = json!(st.stats().staging_peak);
            v["pf_served"] = json!(st.stats().pf_served);
            v["pf_issued"] = json!(st.stats().pf_issued);
            eprintln!("real {name} free {free}: {v}");
            real.push(v);
        }
    }
    res["real"] = json!(real);
    let single_nomtp = glm_layout(ClassGrouping::Single, false);
    let half = reqs.len() / 2;
    let mut dec = Vec::new();
    for &free in &frees {
        for (name, ex, si, budget) in [
            ("mtp_in_pool", &exact, &single, all - free * GIB),
            (
                "mtp_resident",
                &exact_nomtp,
                &single_nomtp,
                trunk - free * GIB,
            ),
        ] {
            let w = |st: &mut ExpertStore| warm_prior(st, &prior, budget, &eb);
            let mut v = decomp(ex, si, &reqs, &reqs[..half], budget, &base(0, true), &w);
            v["mode"] = json!(name);
            v["free_gib"] = json!(free);
            eprintln!("decomp {v}");
            dec.push(v);
        }
    }
    res["decomp"] = json!(dec);
    // (3) protocol replay == direct replay (pf 0), plus pf 1 through the ring
    let mut proto = Vec::new();
    for (free, pf) in [(4.0, 0usize), (8.0, 0), (8.0, 1)] {
        let budget = all - free * GIB;
        let slots = exact.plan_slots(budget as u64);
        let mut a = store(&exact, slots.clone(), 300, false);
        warm_prior(&mut a, &prior, budget, &eb);
        let mut b = store(&exact, slots.clone(), 300, false);
        warm_prior(&mut b, &prior, budget, &eb);
        let r = replay(&mut a, &reqs, &base(pf, true)).unwrap_or_else(|e| die(&e.to_string()));
        let p = replay_protocol(b, &reqs, pf).unwrap_or_else(|e| die(&e));
        p.store.check().unwrap_or_else(|e| die(&e));
        let same_arc = p.store.snapshot() == a.snapshot();
        let same_stats = p.store.stats() == a.stats();
        let v = json!({
            "free_gib": free, "prefetch": pf, "direct_misses": a.stats().misses, "protocol_misses": p.store.stats().misses,
            "direct_pf_served": a.stats().pf_served, "protocol_pf_served": p.store.stats().pf_served,
            "identical_arc_state": same_arc, "identical_stats": same_stats,
            "device_calls": p.device_calls, "device_miss_calls": p.device_miss_calls, "host_records": p.host_records,
            "wall_s": p.wall_s, "mean_gate_wait_us_instant_io": p.mean_wait_us, "measured_direct": r.misses,
        });
        eprintln!("protocol: {v}");
        proto.push(v);
    }
    res["protocol"] = json!(proto);
    // (4) warm start: first half, persist, restore, second half
    let half = reqs.len() / 2;
    let (h1, h2) = reqs.split_at(half);
    let gen2: u64 = h2.iter().map(|q| q.completion_tokens).sum();
    let mut ws = Vec::new();
    for free in [4.0, 8.0] {
        let budget = all - free * GIB;
        let slots = exact.plan_slots(budget as u64);
        let cfg = base(0, true);
        let mut a = store(&exact, slots.clone(), 300, false);
        warm_prior(&mut a, &prior, budget, &eb);
        replay(&mut a, h1, &cfg).unwrap_or_else(|e| die(&e.to_string()));
        let path = std::env::temp_dir().join(format!("xstore-sim-warm-{}", std::process::id()));
        warm::save(&path, &exact, &a.snapshot()).unwrap_or_else(|e| die(&e.to_string()));
        let snap = warm::load(&path, &exact).unwrap_or_else(|e| die(&e.to_string()));
        let bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        std::fs::remove_file(&path).ok();
        let cont = replay(&mut a, h2, &cfg).unwrap_or_else(|e| die(&e.to_string()));
        let mut b = store(&exact, slots.clone(), 300, false);
        let mut loads = Vec::new();
        b.restore(&snap, &mut loads)
            .unwrap_or_else(|e| die(&e.to_string()));
        for l in &loads {
            b.load_done(l);
        }
        let restored = replay(&mut b, h2, &cfg).unwrap_or_else(|e| die(&e.to_string()));
        let mut c = store(&exact, slots.clone(), 300, false);
        let cold = replay(&mut c, h2, &cfg).unwrap_or_else(|e| die(&e.to_string()));
        let mut d = store(&exact, slots.clone(), 300, false);
        warm_prior(&mut d, &prior, budget, &eb);
        let pri = replay(&mut d, h2, &cfg).unwrap_or_else(|e| die(&e.to_string()));
        let v = json!({
            "free_gib": free, "second_half_gen_tokens": gen2, "warm_file_bytes": bytes, "restored_loads": loads.len(),
            "misses_continuous": cont.misses, "misses_restored": restored.misses,
            "misses_cold_empty": cold.misses, "misses_imatrix_prior": pri.misses,
            "prefill_cold_restored": restored.prefill_cold, "prefill_cold_empty": cold.prefill_cold,
        });
        eprintln!("warm: {v}");
        ws.push(v);
    }
    res["warm_start"] = json!(ws);
    res
}

fn ds(args: &[String]) -> Value {
    let data = arg(args, "--data").unwrap_or_else(|| die("--data"));
    let mut reqs: Vec<Request> = Vec::new();
    for p in ["ds-trA", "ds-trB", "ds-trC"] {
        reqs.extend(load_ds(&format!("{data}/{p}")).unwrap_or_else(|e| die(&format!("{p}: {e}"))));
    }
    let nr = reqs
        .iter()
        .flat_map(|q| &q.windows)
        .filter(|w| w.kind != WinKind::Prefill)
        .count();
    let gen: u64 = reqs.iter().map(|q| q.completion_tokens).sum();
    let warmn = (nr as f64 * 0.3) as usize;
    eprintln!(
        "ds: {} requests, {nr} decode windows, warm {warmn}",
        reqs.len()
    );
    let mut res = json!({"decode_tokens": nr, "gen_tokens": gen, "warm_tokens": warmn});
    let (lay1, fl) = ds_layout(
        &format!("{data}/ds_iq1m_tensors.json"),
        ClassGrouping::Single,
    )
    .unwrap_or_else(|e| die(&e.to_string()));
    let lat = Latency::default();
    // (1) Python-compatible (ds_sim.py, ds_prefill.py)
    let mut py = Vec::new();
    for (name, scale) in [("IQ1_M", 1.0f64), ("IQ2_XS", 141.0 / 106.69)] {
        let ebs: Vec<(u16, f64)> = fl.iter().map(|&(l, b)| (l, b * scale)).collect();
        let tot: f64 = ebs.iter().map(|x| x.1).sum::<f64>() * 384.0;
        let eb3 = ebs.iter().find(|x| x.0 == 3).map(|x| x.1).unwrap();
        let lb: Vec<f64> = lay1
            .layers()
            .iter()
            .map(|l| ebs.iter().find(|x| x.0 == l.layer).unwrap().1)
            .collect();
        for cold in [12.0, 16.0, 20.0, 30.0, 40.0, 60.0] {
            let c = (((tot - cold * GIB) / eb3).floor() as u32).min(lay1.n_keys());
            let mut st = store(&lay1, vec![c], 400, true);
            st.set_sim_no_pins(true);
            let cfg = ReplayCfg {
                prefetch: 0,
                prefill: false,
                warm_windows: warmn,
                latency: lat.clone(),
                prefill_tps: 0.0,
                layer_bytes: Some(lb.clone()),
            };
            let r = replay(&mut st, &reqs, &cfg).unwrap_or_else(|e| die(&e.to_string()));
            let v = json!({"recipe": name, "cold_gib": cold, "arc_c": c, "misses": r.misses, "lookups": r.lookups,
                "miss_per_token": r.misses as f64 / r.measured_windows.max(1) as f64});
            eprintln!("ds py-compat {v}");
            py.push(v);
        }
        for cold in [4.6, 12.0, 34.3] {
            if name == "IQ1_M" && cold > 30.0 || name == "IQ2_XS" && cold < 30.0 {
                continue;
            }
            let c = (((tot - cold * GIB) / eb3).floor() as u32).min(lay1.n_keys());
            for bw in [6.7e9, 4.5e9] {
                let mut st = store(&lay1, vec![c], 400, true);
                let mut l2 = lat.clone();
                l2.bw = bw;
                let cfg = ReplayCfg {
                    prefetch: 0,
                    prefill: true,
                    warm_windows: 0,
                    latency: l2,
                    prefill_tps: 703.0,
                    layer_bytes: Some(lb.clone()),
                };
                let r = replay(&mut st, &reqs, &cfg).unwrap_or_else(|e| die(&e.to_string()));
                let mean = r.ttft_extra_s.iter().sum::<f64>() / r.ttft_extra_s.len().max(1) as f64;
                let max = r.ttft_extra_s.iter().cloned().fold(0.0, f64::max);
                let v = json!({"recipe": name, "cold_gib": cold, "bw_gbs": bw / 1e9, "requests": r.ttft_extra_s.len(),
                    "mean_extra_s": mean, "max_extra_s": max, "total_cold_bytes": r.prefill_cold_bytes,
                    "max_cold_experts_per_layer_chunk": r.prefill_max_cold_per_layer});
                eprintln!("ds prefill py-compat {v}");
                py.push(v);
            }
        }
    }
    res["python_compat"] = json!(py);
    // (2) real tensor tables: exact classes, byte budgets, prefill bypass + staging, cold vs warm start
    let mut real = Vec::new();
    for (name, file, colds) in [
        ("IQ1_M", "ds_iq1m_tensors.json", vec![4.6, 12.0, 20.0]),
        ("IQ2_XXS", "ds_iq2_xxs_tensors.json", vec![18.3]),
        ("IQ2_XS", "ds_iq2_xs_tensors.json", vec![20.0, 34.3]),
    ] {
        let (lay, _) = ds_layout(&format!("{data}/{file}"), ClassGrouping::ExactParts)
            .unwrap_or_else(|e| die(&e.to_string()));
        let tot = lay.total_bytes() as f64;
        for cold in colds {
            let slots = lay.plan_slots((tot - cold * GIB) as u64);
            let mut st = store(&lay, slots.clone(), 400, false);
            let cfg = ReplayCfg {
                prefetch: 0,
                prefill: true,
                warm_windows: warmn,
                latency: lat.clone(),
                prefill_tps: 703.0,
                layer_bytes: None,
            };
            let r = replay(&mut st, &reqs, &cfg).unwrap_or_else(|e| die(&e.to_string()));
            st.check().unwrap_or_else(|e| die(&e));
            // warm start: replay again from a store restored from the end state (a restarted server)
            let snap = st.snapshot();
            let mut w = store(&lay, slots.clone(), 400, false);
            let mut loads = Vec::new();
            w.restore(&snap, &mut loads)
                .unwrap_or_else(|e| die(&e.to_string()));
            for l in &loads {
                w.load_done(l);
            }
            let cfgw = ReplayCfg {
                warm_windows: 0,
                ..cfg.clone()
            };
            let rw = replay(&mut w, &reqs, &cfgw).unwrap_or_else(|e| die(&e.to_string()));
            let mean = |v: &Vec<f64>| v.iter().sum::<f64>() / v.len().max(1) as f64;
            let max = |v: &Vec<f64>| v.iter().cloned().fold(0.0, f64::max);
            let mean_b = tot / lay.n_keys() as f64;
            let mpt = r.misses as f64 / r.measured_windows.max(1) as f64;
            // decode: one blocking read per layer with misses (per-layer model), 42.4 ms/token at IQ1_M scaled by bytes
            let tok_ms = 42.4 * (4.7e9 + 0.45e9 + 240.0 * mean_b) / 6.94e9;
            let stall = r.stall_ms_layer / r.measured_windows.max(1) as f64;
            let v = json!({
                "recipe": name, "routed_gib": tot / GIB, "cold_gib": cold, "classes": lay.classes().len(), "slots": slots,
                "misses_per_token": mpt, "layer_events_per_token": r.layer_events as f64 / r.measured_windows.max(1) as f64,
                "stall_ms_per_token": stall, "est_decode_tps": 1000.0 / (tok_ms + stall), "bytes_bound_tps": 1000.0 / tok_ms,
                "prefill_mean_extra_s_cold_start": mean(&r.ttft_extra_s), "prefill_max_extra_s_cold_start": max(&r.ttft_extra_s),
                "prefill_mean_extra_s_warm_start": mean(&rw.ttft_extra_s), "prefill_max_extra_s_warm_start": max(&rw.ttft_extra_s),
                "staging_peak": st.stats().staging_peak, "prefill_max_cold_per_layer": r.prefill_max_cold_per_layer,
                "warm_misses_all_tokens": rw.misses, "warm_restored_experts": loads.len(),
            });
            eprintln!("ds real {v}");
            real.push(v);
        }
    }
    res["real"] = json!(real);
    let half = reqs.len() / 2;
    let mut dec = Vec::new();
    for (name, file, colds) in [
        ("IQ1_M", "ds_iq1m_tensors.json", vec![4.6, 12.0, 20.0]),
        ("IQ2_XS", "ds_iq2_xs_tensors.json", vec![20.0, 34.3]),
    ] {
        let path = format!("{data}/{file}");
        let (ex, _) =
            ds_layout(&path, ClassGrouping::ExactParts).unwrap_or_else(|e| die(&e.to_string()));
        let (si, _) =
            ds_layout(&path, ClassGrouping::Single).unwrap_or_else(|e| die(&e.to_string()));
        for cold in colds {
            let budget = ex.total_bytes() as f64 - cold * GIB;
            let cfg = ReplayCfg {
                prefetch: 0,
                prefill: true,
                warm_windows: warmn,
                latency: lat.clone(),
                prefill_tps: 0.0,
                layer_bytes: None,
            };
            let mut v = decomp(&ex, &si, &reqs, &reqs[..half], budget, &cfg, &|_| {});
            v["recipe"] = json!(name);
            v["cold_gib"] = json!(cold);
            eprintln!("ds decomp {v}");
            dec.push(v);
        }
    }
    res["decomp"] = json!(dec);
    // (3) protocol identity on DS (prefill windows exercise the >64-id remap2 path)
    let (lay, _) = ds_layout(
        &format!("{data}/ds_iq2_xs_tensors.json"),
        ClassGrouping::ExactParts,
    )
    .unwrap_or_else(|e| die(&e.to_string()));
    let slots = lay.plan_slots((lay.total_bytes() as f64 - 34.3 * GIB) as u64);
    let mut a = store(&lay, slots.clone(), 400, false);
    let cfg = ReplayCfg {
        prefetch: 0,
        prefill: true,
        warm_windows: 0,
        latency: lat.clone(),
        prefill_tps: 0.0,
        layer_bytes: None,
    };
    replay(&mut a, &reqs, &cfg).unwrap_or_else(|e| die(&e.to_string()));
    let p = replay_protocol(store(&lay, slots, 400, false), &reqs, 0).unwrap_or_else(|e| die(&e));
    res["protocol"] = json!({"identical_arc_state": p.store.snapshot() == a.snapshot(), "identical_stats": p.store.stats() == a.stats(),
        "device_calls": p.device_calls, "device_miss_calls": p.device_miss_calls, "host_records": p.host_records, "wall_s": p.wall_s});
    eprintln!("ds protocol {}", res["protocol"]);
    res
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let out = match args.get(1).map(|s| s.as_str()) {
        Some("glm") => glm(&args),
        Some("ds") => ds(&args),
        _ => die("usage: xstore-sim glm --data DIR --prior FILE [--out JSON] | ds --data DIR [--out JSON]"),
    };
    let s = serde_json::to_string_pretty(&out).unwrap_or_default();
    match arg(&args, "--out") {
        Some(p) => std::fs::write(&p, s).unwrap_or_else(|e| die(&e.to_string())),
        None => println!("{s}"),
    }
}
