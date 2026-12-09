//! Serve-PLD tier 1 prerequisite: the engine will emit accepted draft tokens in BURSTS of `T` lines. These tests
//! drive the real `StdioSubprocessEngine` + HTTP server with a scripted stdio worker that prints a fixed text (ByteTokenizer:
//! id = byte) either all at once after `GEN` ("burst") or one line at a time ("drip"), and require identical results:
//! a stop string inside a burst, a tool-call JSON that ends mid-burst, streamed SSE deltas and `usage` token counts.
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::Arc;

use talus_server::config::ServerConfig;
use talus_server::engine::StdioSubprocessEngine;
use talus_server::json::JsonValue;
use talus_server::server::{ServerHandle, ServiceState, TalusServer};
use talus_server::tokenizer::ByteTokenizer;

const WORKER: &str = r#"#!/bin/bash
# scripted stdio worker: GEN -> the bytes of $BURST_TEXT as T lines (MODE=burst: one write; drip: one per 5 ms), then honours a STOP
# that arrives within 300 ms (finish cancel), else finish length. Records STOP in $STOP_LOG.
echo "INFO version=test"; echo "READY 32768 stop"
while IFS= read -r line; do
  case "$line" in
    QUIT) exit 0;;
    STOP) echo stop >> "$STOP_LOG";;
    GEN*)
      n=0; out=""
      while IFS= read -r -n1 ch || [ -n "$ch" ]; do
        [ -z "$ch" ] && ch=$'\n'
        b=$(printf '%d' "'$ch"); out+="T $b"$'\n'; n=$((n+1))
        if [ "$MODE" = drip ]; then printf '%s' "$out"; out=""; sleep 0.005; fi
      done < "$BURST_TEXT"
      [ -n "$out" ] && printf '%s' "$out"
      fin=length
      if IFS= read -r -t 0.3 l2; then [ "$l2" = STOP ] && { echo stop >> "$STOP_LOG"; fin=cancel; }; fi
      echo "DONE $n 4 1.0 2.0 $fin 0 0 0";;
  esac
done
"#;

fn http_raw(port: u16, path: &str, body: &str) -> (u16, String) {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    s.write_all(req.as_bytes()).unwrap();
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    let (head, payload) = resp.split_once("\r\n\r\n").unwrap();
    (
        head.split_whitespace().nth(1).unwrap().parse().unwrap(),
        payload.to_string(),
    )
}

fn serve(mode: &str, text: &str, tag: &str) -> (ServerHandle, std::path::PathBuf) {
    let dir = std::env::temp_dir().join(format!("talus-burst-{tag}-{mode}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let w = dir.join("worker.sh");
    std::fs::write(&w, WORKER).unwrap();
    std::fs::write(dir.join("text"), text).unwrap();
    let stop_log = dir.join("stops");
    let _ = std::fs::remove_file(&stop_log);
    let env = vec![
        ("MODE".to_string(), mode.to_string()),
        (
            "BURST_TEXT".to_string(),
            dir.join("text").to_string_lossy().to_string(),
        ),
        (
            "STOP_LOG".to_string(),
            stop_log.to_string_lossy().to_string(),
        ),
    ];
    let e =
        StdioSubprocessEngine::spawn("/bin/bash", &[w.to_string_lossy().to_string()], &env, 32768)
            .unwrap();
    let cfg = ServerConfig {
        model_name: "qwen3.8-27b".to_string(),
        port: 0,
        ..Default::default()
    };
    let state = Arc::new(ServiceState::new(cfg, Arc::new(e), ByteTokenizer::new()));
    (
        TalusServer::bind(state).unwrap().start_background(),
        stop_log,
    )
}

fn skip() -> bool {
    std::env::var("STRATA_API_KEY").is_ok() || std::env::var("TALUS_API_KEY").is_ok()
}

/// (non-stream reply JSON, concatenated SSE content deltas, SSE usage) for one request body
fn run(
    mode: &str,
    text: &str,
    tag: &str,
    body: &str,
) -> (JsonValue, String, Option<JsonValue>, bool) {
    let (h, stop_log) = serve(mode, text, tag);
    let port = h.port();
    let (code, payload) = http_raw(port, "/v1/chat/completions", body);
    assert_eq!(code, 200, "{payload}");
    let one = JsonValue::parse(&payload).unwrap();
    let sbody = body.replacen(
        '{',
        "{\"stream\": true, \"stream_options\": {\"include_usage\": true}, ",
        1,
    );
    let (code, payload) = http_raw(port, "/v1/chat/completions", &sbody);
    assert_eq!(code, 200, "{payload}");
    let mut deltas = String::new();
    let mut usage = None;
    for l in payload
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|l| l.starts_with('{'))
    {
        let v = JsonValue::parse(l).unwrap();
        if let Some(c) = v
            .get("choices")
            .and_then(|c| c.as_array())
            .and_then(|a| a.first())
        {
            if let Some(s) = c.get("delta").and_then(|d| d.get_str("content")) {
                deltas.push_str(s);
            }
        }
        if let Some(u) = v.get("usage").filter(|u| !matches!(u, JsonValue::Null)) {
            usage = Some(u.clone());
        }
    }
    let stopped = std::fs::read_to_string(&stop_log)
        .map(|s| s.contains("stop"))
        .unwrap_or(false);
    drop(h);
    (one, deltas, usage, stopped)
}

fn content(v: &JsonValue) -> String {
    v.get("choices")
        .and_then(|c| c.as_array())
        .and_then(|a| a.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get_str("content"))
        .unwrap_or("")
        .to_string()
}
fn finish(v: &JsonValue) -> String {
    v.get("choices")
        .and_then(|c| c.as_array())
        .and_then(|a| a.first())
        .and_then(|c| c.get_str("finish_reason"))
        .unwrap_or("")
        .to_string()
}

#[test]
fn stop_string_inside_a_burst() {
    if skip() {
        return;
    }
    let text = "alpha beta END_MARK gamma delta epsilon";
    let body = r#"{"model": "m", "chat_template_kwargs": {"enable_thinking": false}, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 200, "stop": ["END_MARK"]}"#;
    let (b1, bd, bu, bstop) = run("burst", text, "stop", body);
    let (d1, dd, du, _) = run("drip", text, "stop", body);
    assert_eq!(content(&b1), "alpha beta ", "{}", b1.to_json_string());
    assert_eq!(content(&b1), content(&d1));
    assert_eq!(finish(&b1), "stop");
    assert_eq!(finish(&b1), finish(&d1));
    assert_eq!(bd, dd, "SSE deltas");
    assert_eq!(bd, "alpha beta ");
    let ct = |v: &JsonValue| v.get("usage").and_then(|u| u.get_i64("completion_tokens"));
    assert_eq!(
        ct(&b1),
        ct(&d1),
        "usage burst {} drip {}",
        b1.to_json_string(),
        d1.to_json_string()
    );
    assert_eq!(
        bu.as_ref().and_then(|u| u.get_i64("completion_tokens")),
        du.as_ref().and_then(|u| u.get_i64("completion_tokens")),
        "SSE usage"
    );
    assert!(
        bstop,
        "the server sent STOP after the stop string inside the burst"
    );
}

#[test]
fn tool_call_json_ending_mid_burst() {
    if skip() {
        return;
    }
    let text = "<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"src/main.rs\"}}\n</tool_call>trailing text in the same burst";
    let body = r#"{"model": "m", "chat_template_kwargs": {"enable_thinking": false}, "messages": [{"role": "user", "content": "read it"}], "max_tokens": 400, "tools": [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]}"#;
    let (b1, bd, bu, _) = run("burst", text, "tool", body);
    let (d1, dd, du, _) = run("drip", text, "tool", body);
    // tool-call ids are random per reply: compare with them blanked
    let norm = |t: String| {
        let mut o = String::new();
        let mut rest = t.as_str();
        while let Some(i) = rest.find("\"call_") {
            o.push_str(&rest[..i]);
            o.push_str("\"call_X");
            let tail = &rest[i + 6..];
            let j = tail.find('"').unwrap_or(tail.len());
            rest = &tail[j..];
        }
        o.push_str(rest);
        o
    };
    let msg = |v: &JsonValue| {
        norm(
            v.get("choices")
                .and_then(|c| c.as_array())
                .and_then(|a| a.first())
                .and_then(|c| c.get("message"))
                .map(|m| m.to_json_string())
                .unwrap_or_default(),
        )
    };
    assert!(
        msg(&b1).contains("\"name\": \"read_file\""),
        "tool call parsed from the burst: {}",
        msg(&b1)
    );
    assert_eq!(
        msg(&b1),
        msg(&d1),
        "message (content + tool_calls) burst vs drip"
    );
    assert_eq!(finish(&b1), finish(&d1));
    assert_eq!(bd, dd, "SSE content deltas");
    let ct = |v: &JsonValue| v.get("usage").and_then(|u| u.get_i64("completion_tokens"));
    assert_eq!(ct(&b1), ct(&d1));
    assert_eq!(
        bu.as_ref().map(|u| u.to_json_string()),
        du.as_ref().map(|u| u.to_json_string()),
        "SSE usage"
    );
    eprintln!("tool-call reply: {}", msg(&b1));
}
