//! CPU unit & integration tests for multi-slot batch serving (`T21-U50` Milestone 1).
//!
//! Uses a lightweight Python stdio mock engine speaking the exact Strata/Talus `--batch` protocol
//! (`INFO batch_slots=N slot_cache=1`, `GEN`, `BGEN`, `BADM`, `BT`, `BDONE`, `BSTOP`, `STOP`, `QUIT`)
//! so concurrency, solo↔batch promotion/demotion, per-slot cancellation, nonfinite isolation,
//! solo fallback, and `/slots` + `/props` HTTP endpoints are all verified without a GPU.
#![cfg(feature = "mixed_batch")]

use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use talus_server::config::{ServerConfig, MAX_N_PARALLEL};
use talus_server::engine::{
    Engine, EngineError, GenerateRequest, SamplingParams, StdioSubprocessEngine,
};
use talus_server::json::JsonValue;
use talus_server::server::{ServiceState, TalusServer};
use talus_server::tokenizer::ByteTokenizer;

/// Python stdio mock engine supporting `INFO batch_slots=N slot_cache=1`, solo `GEN`,
/// concurrent `BGEN`/`BADM`/`BT`/`BDONE`/`BSTOP`, and `NONFINITE` trigger via prompt token 9999.
const BATCH_MOCK_PY: &str = r#"
import sys, time, threading, queue

N_SLOTS = int(sys.argv[1]) if len(sys.argv) > 1 else 4
STEP_MS = float(sys.argv[2]) if len(sys.argv) > 2 else 15.0
LOG_FILE = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] != "-" else None

out_lock = threading.Lock()
def emit(line):
    with out_lock:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()

def log_cmd(line):
    if LOG_FILE:
        with open(LOG_FILE, "a") as f:
            f.write(line + "\n")

emit(f"INFO batch_slots={N_SLOTS} slot_cache=1 logprobs=1 grammar=json_schema")
emit("READY 32768 2")

# Shared state between stdin reader thread and batch decode worker
state_lock = threading.Lock()
slots = {}  # slot_id -> dict(left, produced, tag, stop, nonfinite)
solo_stop = threading.Event()
cmd_q = queue.Queue()

def reader():
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        log_cmd(line)
        if line == "STOP":
            solo_stop.set()
        elif line.startswith("BSTOP "):
            b = int(line.split()[1])
            with state_lock:
                if b in slots:
                    slots[b]["stop"] = True
        elif line == "QUIT":
            cmd_q.put(None)
            return
        else:
            cmd_q.put(line)
    cmd_q.put(None)

threading.Thread(target=reader, daemon=True).start()

def batch_stepper():
    while True:
        time.sleep(STEP_MS / 1000.0)
        to_emit = []
        with state_lock:
            for b in sorted(list(slots.keys())):
                st = slots[b]
                if st["stop"]:
                    to_emit.append(f"BDONE {b} {st['produced']} cancel 10.0")
                    del slots[b]
                    continue
                if st["nonfinite"] and st["produced"] >= 2:
                    to_emit.append(f"BDONE {b} {st['produced']} nonfinite 10.0")
                    del slots[b]
                    continue
                tok = st["tag"] + st["produced"]
                st["produced"] += 1
                to_emit.append(f"BT {b} {tok}")
                if st["produced"] >= st["max_new"]:
                    to_emit.append(f"BDONE {b} {st['produced']} length 10.0")
                    del slots[b]
        for line in to_emit:
            emit(line)

threading.Thread(target=batch_stepper, daemon=True).start()

while True:
    line = cmd_q.get()
    if line is None:
        break
    parts = line.split()
    if parts[0] == "GEN":
        solo_stop.clear()
        max_new = int(parts[1])
        ids = [int(x) for x in parts[-1].split(",") if x]
        tag = ids[0] if ids else 100
        emit(f"PP {len(ids)} {len(ids)}")
        produced = 0
        finish = "length"
        for i in range(max_new):
            if solo_stop.is_set():
                finish = "cancel"
                break
            time.sleep(STEP_MS / 1000.0)
            if solo_stop.is_set():
                finish = "cancel"
                break
            emit(f"T {tag + produced}")
            produced += 1
        emit(f"DONE {produced} {len(ids)} 2.0 10.0 {finish} 0 0 0")
    elif parts[0] == "BGEN":
        slot = int(parts[1])
        max_new = int(parts[2])
        ids = [int(x) for x in parts[-1].split(",") if x]
        tag = ids[0] if ids else 100
        nonfinite = (9999 in ids)
        with state_lock:
            if slot in slots:
                emit(f"ERR BGEN: slot {slot} busy")
                continue
        emit(f"PP {len(ids)} {len(ids)}")
        if max_new <= 0:
            emit(f"DONE 0 {len(ids)} 2.0 0.0 length 0 0 0")
            emit(f"BADM {slot} 0")
            continue
        # First token during admission
        emit(f"T {tag}")
        emit(f"DONE 1 {len(ids)} 2.0 1.0 length 0 0 0")
        cont = 1 if max_new > 1 else 0
        if cont:
            with state_lock:
                slots[slot] = {
                    "max_new": max_new,
                    "produced": 1,
                    "tag": tag,
                    "stop": False,
                    "nonfinite": nonfinite,
                }
        emit(f"BADM {slot} {cont}")
"#;

fn spawn_batch_mock(
    n_slots: usize,
    step_ms: f64,
    log_file: Option<&str>,
) -> Arc<StdioSubprocessEngine> {
    let args = vec![
        "-u".to_string(),
        "-c".to_string(),
        BATCH_MOCK_PY.to_string(),
        n_slots.to_string(),
        format!("{step_ms}"),
        log_file.unwrap_or("-").to_string(),
    ];
    Arc::new(
        StdioSubprocessEngine::spawn("python3", &args, &[], 32768)
            .expect("spawn batch mock engine"),
    )
}

fn make_req(prompt: Vec<u32>, max_new: usize) -> GenerateRequest {
    GenerateRequest {
        prompt_ids: prompt,
        images: None,
        max_new_tokens: max_new,
        sampling: SamplingParams::default(),
        stop_tokens: Vec::new(),
        stop_strings: Vec::new(),
    }
}

#[test]
fn n_parallel_alone_keeps_the_single_slot_engine() {
    // a llama.cpp-style run config with n_parallel and no experimental_batch: engine started exactly as before T21-U50
    let mut cfg = ServerConfig::from_json(
        &JsonValue::parse(r#"{"n_parallel": 4, "batch_mtp": true, "batch_prefill_slice": 512}"#)
            .unwrap(),
    )
    .expect("config");
    cfg.engine_args = vec!["--pack".to_string(), "/p".to_string()];
    assert!(!cfg.experimental_batch);
    let (args, env) = talus_server::engine_launch(&cfg);
    assert_eq!(args, vec!["--pack".to_string(), "/p".to_string()]);
    assert!(env.is_empty());

    cfg.experimental_batch = true;
    let (args, env) = talus_server::engine_launch(&cfg);
    assert_eq!(
        args,
        ["--pack", "/p", "--batch", "4", "--batch-mtp"]
            .map(String::from)
            .to_vec()
    );
    assert_eq!(
        env,
        vec![("STRATA_BATCH_PREFILL_SLICE".to_string(), "512".to_string())]
    );

    let on = ServerConfig::from_json(
        &JsonValue::parse(r#"{"n_parallel": 2, "experimental_batch": true}"#).unwrap(),
    )
    .expect("config");
    assert!(on.experimental_batch);
    let cli = ServerConfig::parse_cli_args(["--parallel", "2"]).expect("cli");
    assert!(
        cli.experimental_batch,
        "a batch flag on the command line is an explicit opt-in"
    );
    assert!(
        !ServerConfig::parse_cli_args(Vec::<&str>::new())
            .expect("cli")
            .experimental_batch
    );
}

#[test]
fn config_n_parallel_and_batch_options() {
    let cfg = ServerConfig::parse_cli_args([
        "--parallel",
        "4",
        "--batch-mtp",
        "--batch-prefill-slice",
        "1024",
    ])
    .expect("parse batch flags");
    assert_eq!(cfg.n_parallel, 4);
    assert!(cfg.batch_mtp);
    assert_eq!(cfg.batch_prefill_slice, Some(1024));

    let clamped = ServerConfig::parse_cli_args(["--batch", "32"]).expect("clamp high n_parallel");
    assert_eq!(clamped.n_parallel, MAX_N_PARALLEL);

    let min_clamped = ServerConfig::parse_cli_args(["--parallel", "0"]).expect("clamp 0");
    assert_eq!(min_clamped.n_parallel, 1);
}

#[test]
fn batch_concurrent_4c_overlap_and_exact_routing() {
    let engine = spawn_batch_mock(4, 20.0, None);
    assert_eq!(engine.total_slots(), 4);

    let peak_in_flight = Arc::new(AtomicUsize::new(0));
    let t0 = Instant::now();
    let mut handles = Vec::new();
    for i in 0..4u32 {
        let eng = Arc::clone(&engine);
        let peak = Arc::clone(&peak_in_flight);
        handles.push(thread::spawn(move || {
            let tag = 1000 + i * 100;
            let req = make_req(vec![tag, 1, 2], 10);
            let cancel = Arc::new(AtomicBool::new(false));
            let mut toks = Vec::new();
            let res = eng
                .generate(
                    &req,
                    cancel,
                    &mut |t| {
                        if let Some(inf) = eng.in_flight() {
                            peak.fetch_max(inf, Ordering::SeqCst);
                        }
                        toks.push(t);
                        true
                    },
                    &mut |_, _| {},
                )
                .expect("generation ok");
            (tag, toks, res)
        }));
    }

    for h in handles {
        let (tag, toks, res) = h.join().unwrap();
        assert_eq!(toks.len(), 10, "expected 10 tokens for tag {tag}");
        assert_eq!(res.predicted_n, 10);
        let expected: Vec<u32> = (0..10).map(|k| tag + k).collect();
        assert_eq!(toks, expected, "token routing mismatch for tag {tag}");
    }
    let elapsed = t0.elapsed();
    // 4 serial requests of 10 steps * 20ms = 800ms+; concurrent should finish well under 600ms
    assert!(
        peak_in_flight.load(Ordering::SeqCst) >= 2,
        "expected concurrent in_flight >= 2, got {}",
        peak_in_flight.load(Ordering::SeqCst)
    );
    assert!(
        elapsed < Duration::from_millis(650),
        "expected concurrent speedup, elapsed = {elapsed:?}"
    );
    assert_eq!(engine.in_flight(), Some(0));
}

#[test]
fn solo_to_batch_promotion_and_demotion() {
    let tmp = std::env::temp_dir().join(format!("talus_batch_promo_{}.log", std::process::id()));
    let _ = std::fs::remove_file(&tmp);
    let log_str = tmp.to_string_lossy().to_string();

    let engine = spawn_batch_mock(2, 15.0, Some(&log_str));
    let eng1 = Arc::clone(&engine);
    let eng2 = Arc::clone(&engine);

    // Request 1 starts alone with 45 tokens (enough left after req 2 finishes to demote back to solo!)
    let h1 = thread::spawn(move || {
        let req = make_req(vec![200, 1], 45);
        let mut toks = Vec::new();
        eng1.generate(
            &req,
            Arc::new(AtomicBool::new(false)),
            &mut |t| {
                toks.push(t);
                true
            },
            &mut |_, _| {},
        )
        .expect("req1 ok");
        toks
    });

    // Wait briefly so req 1 enters solo GEN, then send req 2 (short: 4 tokens)
    thread::sleep(Duration::from_millis(40));
    let h2 = thread::spawn(move || {
        let req = make_req(vec![500, 1], 4);
        let mut toks = Vec::new();
        eng2.generate(
            &req,
            Arc::new(AtomicBool::new(false)),
            &mut |t| {
                toks.push(t);
                true
            },
            &mut |_, _| {},
        )
        .expect("req2 ok");
        toks
    });

    let toks1 = h1.join().unwrap();
    let toks2 = h2.join().unwrap();
    assert_eq!(toks1.len(), 45);
    assert_eq!(toks2.len(), 4);

    let log = std::fs::read_to_string(&tmp).unwrap_or_default();
    let _ = std::fs::remove_file(&tmp);
    let gen_count = log.lines().filter(|l| l.starts_with("GEN ")).count();
    let bgen_count = log.lines().filter(|l| l.starts_with("BGEN ")).count();
    assert!(
        gen_count >= 1,
        "expected req1 to start on solo GEN, log:\n{log}"
    );
    assert!(
        bgen_count >= 2,
        "expected promotion to BGEN for both reqs, log:\n{log}"
    );
    assert!(
        log.lines().any(|l| l == "STOP"),
        "expected STOP to promote solo req1, log:\n{log}"
    );
    assert!(
        log.lines().any(|l| l.starts_with("BSTOP ")),
        "expected BSTOP to demote lone req1 back to solo, log:\n{log}"
    );
}

#[test]
fn per_slot_bstop_cancellation_isolates_peers() {
    let engine = spawn_batch_mock(2, 20.0, None);
    let eng0 = Arc::clone(&engine);
    let eng1 = Arc::clone(&engine);

    let cancel0 = Arc::new(AtomicBool::new(false));
    let cancel0_clone = Arc::clone(&cancel0);

    let h0 = thread::spawn(move || {
        let req = make_req(vec![300, 1], 30);
        let mut toks = Vec::new();
        let _ = eng0.generate(
            &req,
            cancel0_clone,
            &mut |t| {
                toks.push(t);
                if toks.len() >= 3 {
                    // Signal cancellation after 3 tokens
                    return false;
                }
                true
            },
            &mut |_, _| {},
        );
        toks
    });

    let h1 = thread::spawn(move || {
        let req = make_req(vec![400, 1], 12);
        let mut toks = Vec::new();
        eng1.generate(
            &req,
            Arc::new(AtomicBool::new(false)),
            &mut |t| {
                toks.push(t);
                true
            },
            &mut |_, _| {},
        )
        .expect("peer req1 must succeed unaffected");
        toks
    });

    let toks0 = h0.join().unwrap();
    let toks1 = h1.join().unwrap();
    assert!(
        toks0.len() <= 4,
        "cancelled req0 should stop early, got {}",
        toks0.len()
    );
    assert_eq!(toks1.len(), 12, "peer req1 must receive all 12 tokens");
    assert_eq!(engine.in_flight(), Some(0));
}

#[test]
fn bdone_nonfinite_isolates_peer_slot_and_recovers() {
    let engine = spawn_batch_mock(2, 15.0, None);
    let eng0 = Arc::clone(&engine);
    let eng1 = Arc::clone(&engine);

    // Prompt containing 9999 triggers `BDONE <slot> ... nonfinite` in mock engine
    let h0 = thread::spawn(move || {
        let req = make_req(vec![700, 9999], 10);
        eng0.generate(
            &req,
            Arc::new(AtomicBool::new(false)),
            &mut |_| true,
            &mut |_, _| {},
        )
    });
    let h1 = thread::spawn(move || {
        let req = make_req(vec![800, 1], 10);
        let mut toks = Vec::new();
        let res = eng1.generate(
            &req,
            Arc::new(AtomicBool::new(false)),
            &mut |t| {
                toks.push(t);
                true
            },
            &mut |_, _| {},
        );
        (res, toks)
    });

    let res0 = h0.join().unwrap();
    let (res1, toks1) = h1.join().unwrap();
    assert!(
        matches!(res0, Err(EngineError::NonFinite(_))),
        "expected NonFinite error for bad slot, got {res0:?}"
    );
    assert!(
        res1.is_ok(),
        "peer slot must complete cleanly, got {res1:?}"
    );
    assert_eq!(toks1.len(), 10);

    // Verify all slots are freed and reusable after nonfinite
    let reuse = engine.generate(
        &make_req(vec![900, 1], 4),
        Arc::new(AtomicBool::new(false)),
        &mut |_| true,
        &mut |_, _| {},
    );
    assert!(reuse.is_ok(), "slots must be reusable after nonfinite");
}

#[test]
fn unsupported_batch_features_fallback_to_solo() {
    let tmp = std::env::temp_dir().join(format!("talus_batch_fallback_{}.log", std::process::id()));
    let _ = std::fs::remove_file(&tmp);
    let log_str = tmp.to_string_lossy().to_string();

    let engine = spawn_batch_mock(2, 5.0, Some(&log_str));

    // Request with logprobs + repeat_penalty -> must use GEN, never BGEN
    let mut req = make_req(vec![111, 222], 3);
    req.sampling.logprobs = Some(2);
    req.sampling.repeat_penalty = 1.15;
    let res = engine.generate_with_logprobs(
        &req,
        Arc::new(AtomicBool::new(false)),
        &mut |_, _| true,
        &mut |_, _| {},
    );
    assert!(res.is_ok(), "solo fallback should succeed: {res:?}");

    let log = std::fs::read_to_string(&tmp).unwrap_or_default();
    let _ = std::fs::remove_file(&tmp);
    assert!(log.lines().any(|l| l.starts_with("GEN ")));
    assert!(
        !log.lines().any(|l| l.starts_with("BGEN ")),
        "logprobs/penalty request must not use BGEN, log:\n{log}"
    );
}

fn http_get_json(port: u16, path: &str) -> JsonValue {
    let mut s = TcpStream::connect(("127.0.0.1", port)).expect("connect");
    s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    write!(
        s,
        "GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
    )
    .unwrap();
    let mut buf = Vec::new();
    s.read_to_end(&mut buf).unwrap();
    let text = String::from_utf8_lossy(&buf);
    let body = text.split("\r\n\r\n").nth(1).unwrap_or("");
    JsonValue::parse(body).unwrap_or_else(|e| panic!("bad json from {path}: {e}\n{body}"))
}

#[test]
fn http_slots_and_props_report_multi_slot_state() {
    let engine = spawn_batch_mock(4, 10.0, None);
    let mut cfg = ServerConfig::default();
    cfg.port = 0;
    cfg.n_parallel = 4;
    cfg.mock_mode = false;
    let state = Arc::new(ServiceState::new(cfg, engine, ByteTokenizer::new()));
    let srv = TalusServer::bind(state)
        .expect("bind server")
        .start_background();
    let port = srv.port();

    let props = http_get_json(port, "/props");
    assert_eq!(props.get_usize("total_slots"), Some(4));
    assert_eq!(
        props
            .get("hip_Runtime_tuning")
            .and_then(|t| t.get_usize("n_parallel")),
        Some(4)
    );

    let slots = http_get_json(port, "/slots");
    let arr = slots.as_array().expect("/slots array");
    assert_eq!(arr.len(), 4);
    for (idx, item) in arr.iter().enumerate() {
        assert_eq!(item.get_usize("id"), Some(idx));
        assert_eq!(item.get_bool("is_processing"), Some(false));
    }

    drop(srv);
}

#[test]
fn experimental_batch_is_refused_for_other_engines() {
    use std::path::PathBuf;
    let mut cfg = ServerConfig::default();
    cfg.mock_mode = false; // the default config is the mock engine, which the guard lets through
    cfg.experimental_batch = true;
    cfg.n_parallel = 2;
    // another model's engine (the default talus-cli): refused, with the engine path in the message
    cfg.exe_path = Some(PathBuf::from("/opt/talus/bin/talus-cli"));
    let msg = talus_server::experimental_batch_refusal(&cfg).expect("refused");
    assert!(
        msg.contains("only with the Qwen4-35B-A3B engine")
            && msg.contains("/opt/talus/bin/talus-cli")
    );
    // ServiceState::from_config stops at the guard, before the tokenizer or the engine is touched
    match ServiceState::from_config(cfg.clone()) {
        Err(e) => assert_eq!(e, msg),
        Ok(_) => panic!("from_config accepted experimental_batch for a non-Qwen4 engine"),
    }
    // a batch flag on the command line implies experimental_batch: same refusal
    let mut cli = ServerConfig::parse_cli_args(["--parallel", "2"]).expect("cli");
    cli.exe_path = Some(PathBuf::from("/opt/talus/bin/talus-cli"));
    cli.mock_mode = false;
    assert!(talus_server::experimental_batch_refusal(&cli).is_some());
    // the Qwen4 build (directory named qwen4): allowed
    cfg.exe_path = Some(PathBuf::from("/opt/talus/bin/qwen4/talus-cli"));
    assert!(talus_server::experimental_batch_refusal(&cfg).is_none());
    // batching off, or a mock engine: never refused
    cfg.exe_path = Some(PathBuf::from("/opt/talus/bin/talus-cli"));
    cfg.experimental_batch = false;
    assert!(talus_server::experimental_batch_refusal(&cfg).is_none());
    cfg.experimental_batch = true;
    cfg.mock_mode = true;
    assert!(talus_server::experimental_batch_refusal(&cfg).is_none());
}
