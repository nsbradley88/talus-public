//! Request seeds (2.0): an explicit `"seed": 0` is honoured as a seed. The engines read seed 0 as "unset" and seed
//! from their clock, so talus-server sends an explicit 0 as `engine::SEED_ZERO_STANDIN`; an absent (or negative) seed
//! still means a fresh random seed, and every seed > 0 goes out unchanged.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::Arc;
use std::time::Duration;

use talus_server::config::ServerConfig;
use talus_server::engine::{SamplingParams, StdioSubprocessEngine, SEED_ZERO_STANDIN};
use talus_server::json::JsonValue;
use talus_server::server::{ServerHandle, ServiceState, TalusServer};
use talus_server::tokenizer::ByteTokenizer;

fn keys_with(seed: Option<i64>, temperature: f64) -> String {
    let s = SamplingParams {
        seed,
        temperature,
        ..Default::default()
    };
    s.to_gen_keys()
}

fn seed_key(keys: &str) -> Option<String> {
    keys.split_whitespace()
        .find_map(|kv| kv.strip_prefix("seed=").map(str::to_string))
}

#[test]
fn gen_keys_send_an_explicit_zero_and_nothing_else_changes() {
    for t in [0.0, 1.0] {
        // absent and negative: no seed key (engine picks a random seed), as before
        assert_eq!(seed_key(&keys_with(None, t)), None);
        assert_eq!(seed_key(&keys_with(Some(-1), t)), None);
        // explicit 0: the stand-in
        assert_eq!(
            seed_key(&keys_with(Some(0), t)),
            Some(SEED_ZERO_STANDIN.to_string())
        );
        // every seed > 0: unchanged, and the rest of the GEN keys identical to a request without the seed
        for s in [1i64, 2, 42, 4_294_967_295, i64::MAX] {
            let k = keys_with(Some(s), t);
            assert_eq!(seed_key(&k), Some(s.to_string()));
            assert_eq!(k.replace(&format!(" seed={s}"), ""), keys_with(None, t));
        }
        let z = keys_with(Some(0), t);
        assert_eq!(
            z.replace(&format!(" seed={SEED_ZERO_STANDIN}"), ""),
            keys_with(None, t)
        );
    }
    // fits every engine's seed type (u32 on the 27B, i64 on MiMo / Laguna / DeepSeek)
    assert!(SEED_ZERO_STANDIN > 0 && SEED_ZERO_STANDIN <= u32::MAX as i64);
}

fn server() -> ServerHandle {
    let engine = Arc::new(
        StdioSubprocessEngine::spawn(
            env!("CARGO_BIN_EXE_talus-server"),
            &["--mock-stdio-worker".to_string()],
            &[("TALUS_MOCK_SAMPLED".to_string(), "1".to_string())],
            4096,
        )
        .unwrap(),
    );
    let cfg = ServerConfig {
        port: 0,
        ..Default::default()
    };
    let state = Arc::new(ServiceState::new(cfg, engine, ByteTokenizer::new()));
    TalusServer::bind(state).unwrap().start_background()
}

fn complete(port: u16, extra: &str) -> String {
    let body = format!("{{\"prompt\":[97],\"max_tokens\":40,\"temperature\":1.0{extra}}}");
    let req = format!(
        "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
    s.write_all(req.as_bytes()).unwrap();
    let mut out = Vec::new();
    let mut buf = [0u8; 8192];
    while let Ok(n) = s.read(&mut buf) {
        if n == 0 {
            break;
        }
        out.extend_from_slice(&buf[..n]);
    }
    let text = String::from_utf8_lossy(&out).to_string();
    let body = text.split("\r\n\r\n").nth(1).unwrap_or("").to_string();
    let v = JsonValue::parse(&body).unwrap_or_else(|e| panic!("bad JSON ({e}): {text}"));
    v.get("choices")
        .and_then(|c| c.as_array())
        .and_then(|a| a.first())
        .and_then(|c| c.get_str("text"))
        .unwrap()
        .to_string()
}

#[test]
fn seed_zero_is_reproducible_and_absent_seed_still_varies() {
    let srv = server();
    let p = srv.port();
    let z1 = complete(p, ",\"seed\":0");
    let z2 = complete(p, ",\"seed\":0");
    assert!(z1.len() >= 16, "sampled reply: {z1:?}");
    assert_eq!(z1, z2, "seed 0 reproduces");
    let s1 = complete(p, ",\"seed\":7");
    assert_eq!(
        s1,
        complete(p, ",\"seed\":7"),
        "seed 7 reproduces (unchanged)"
    );
    assert_ne!(s1, z1, "seed 0 is its own seed, not seed 7");
    let a = complete(p, "");
    std::thread::sleep(Duration::from_millis(2));
    let b = complete(p, "");
    assert_ne!(a, b, "no seed: a fresh random seed per request");
}
