//! Black-box HTTP parity test suite for `talus-server`.
//!
//! Verifies all 12 core endpoint groups in Rust against `talus-server`,
//! exercises `StdioSubprocessEngine` over the `READY`/`GEN`/`PP`/`RESUME`/`T`/`DONE`
//! line protocol, and invokes `tests/run_dual_server_parity.py` to verify
//! black-box HTTP parity against both `serve/server.py` and `talus-server`.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use talus_server::config::ServerConfig;
use talus_server::engine::{
    Engine, GenerateRequest, SamplingParams, ScriptedMockEngine, StdioSubprocessEngine,
};
use talus_server::json::JsonValue;
use talus_server::server::{ServerHandle, ServiceState, TalusServer};
use talus_server::tokenizer::ByteTokenizer;

fn raw_http_request(
    port: u16,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: Option<&str>,
) -> (u16, String, String) {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect to test server");
    let body_bytes = body.unwrap_or("").as_bytes();
    let has_host = headers.iter().any(|(k, _)| k.eq_ignore_ascii_case("host"));
    let has_ct = headers
        .iter()
        .any(|(k, _)| k.eq_ignore_ascii_case("content-type"));

    let mut req = format!("{method} {path} HTTP/1.1\r\n");
    if !has_host {
        req.push_str(&format!("Host: 127.0.0.1:{port}\r\n"));
    }
    if body.is_some() && !has_ct {
        req.push_str("Content-Type: application/json\r\n");
    }
    req.push_str(&format!("Content-Length: {}\r\n", body_bytes.len()));
    req.push_str("Connection: close\r\n");
    for (k, v) in headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    req.push_str("\r\n");

    stream.write_all(req.as_bytes()).unwrap();
    if !body_bytes.is_empty() {
        stream.write_all(body_bytes).unwrap();
    }
    stream.flush().unwrap();

    let mut resp = Vec::new();
    stream.read_to_end(&mut resp).unwrap();
    let text = String::from_utf8_lossy(&resp).to_string();
    let (head, payload) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
    let status_line = head.lines().next().unwrap_or("");
    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    (status, head.to_string(), payload.to_string())
}

fn parse_sse(raw: &str) -> Vec<(Option<String>, String)> {
    let mut events = Vec::new();
    for block in raw.split("\n\n") {
        let block = block.trim();
        if block.is_empty() {
            continue;
        }
        let mut ev_name = None;
        let mut data_lines = Vec::new();
        for line in block.lines() {
            if let Some(rest) = line.strip_prefix("event:") {
                ev_name = Some(rest.trim().to_string());
            } else if let Some(rest) = line.strip_prefix("data:") {
                data_lines.push(rest.trim().to_string());
            }
        }
        if !data_lines.is_empty() {
            events.push((ev_name, data_lines.join("\n")));
        }
    }
    events
}

#[cfg(feature = "qwen4_35b")]
mod qwen4_gguf {
    use super::*;
    use serde_json::{json, Value};
    use std::sync::OnceLock;

    fn tokenizer() -> ByteTokenizer {
        static TOKENIZER: OnceLock<ByteTokenizer> = OnceLock::new();
        TOKENIZER
            .get_or_init(|| {
                fn string(out: &mut Vec<u8>, value: &str) {
                    out.extend((value.len() as u64).to_le_bytes());
                    out.extend(value.as_bytes());
                }

                let (bytes, _) = talus_text::bytes_to_unicode();
                let byte_tokens = bytes.map(|c| c.to_string());
                let controls = [
                    "<|im_start|>",
                    "<|im_end|>",
                    "<think>",
                    "</think>",
                    "<tool_call>",
                    "</tool_call>",
                    "<tool_response>",
                    "</tool_response>",
                ];
                let count = (byte_tokens.len() + controls.len()) as u64;

                // A GGUF v3 header with three metadata entries and no tensors.
                let mut header = b"GGUF".to_vec();
                header.extend(3u32.to_le_bytes());
                header.extend(0u64.to_le_bytes());
                header.extend(3u64.to_le_bytes());
                string(&mut header, "tokenizer.ggml.pre");
                header.extend(8u32.to_le_bytes()); // string
                string(&mut header, "qwen4");
                string(&mut header, "tokenizer.ggml.tokens");
                header.extend(9u32.to_le_bytes()); // array
                header.extend(8u32.to_le_bytes()); // string elements
                header.extend(count.to_le_bytes());
                for token in byte_tokens.iter().map(String::as_str).chain(controls) {
                    string(&mut header, token);
                }
                string(&mut header, "tokenizer.ggml.token_type");
                header.extend(9u32.to_le_bytes()); // array
                header.extend(5u32.to_le_bytes()); // i32 elements
                header.extend(count.to_le_bytes());
                for _ in byte_tokens {
                    header.extend(1i32.to_le_bytes()); // NORMAL
                }
                for _ in controls {
                    header.extend(3i32.to_le_bytes()); // CONTROL, as in the Qwen4 GGUF
                }

                let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
                    .join(format!("qwen4-tokenizer-{}.gguf", std::process::id()));
                std::fs::write(&path, header).unwrap();
                let tokenizer = ByteTokenizer::load(&path, &[]);
                std::fs::remove_file(path).unwrap();
                tokenizer.unwrap()
            })
            .clone()
    }

    fn chat(script: &str, body: Value) -> String {
        let tok = tokenizer();
        let engine = Arc::new(ScriptedMockEngine::with_tokenizer(
            tok.clone(),
            vec![script.to_string()],
            32768,
        ));
        let config = ServerConfig {
            port: 0,
            reasoning_recovery: false,
            tool_call_recovery: false,
            ..Default::default()
        };
        let state = Arc::new(ServiceState::new(config, engine, tok));
        let server = TalusServer::bind(state).unwrap().start_background();
        let (status, _, response) = raw_http_request(
            server.port(),
            "POST",
            "/v1/chat/completions",
            &[],
            Some(&body.to_string()),
        );
        assert_eq!(status, 200, "{response}");
        response
    }

    fn stream_choices(response: &str) -> Vec<Value> {
        let mut events = parse_sse(response);
        assert_eq!(events.pop().unwrap().1, "[DONE]");
        events
            .into_iter()
            .map(|(_, data)| serde_json::from_str::<Value>(&data).unwrap()["choices"][0].take())
            .collect()
    }

    fn reasoning_chat(stream: bool) -> String {
        chat(
            "<think>Sketch.<|im_start|></think>Answer.",
            json!({
                "messages": [{"role": "user", "content": "Hello"}],
                "enable_thinking": true,
                "stream": stream,
            }),
        )
    }

    #[test]
    fn non_streaming_chat_splits_reasoning_and_content() {
        let response: Value = serde_json::from_str(&reasoning_chat(false)).unwrap();
        let choice = &response["choices"][0];
        assert_eq!(choice["message"]["reasoning_content"], "Sketch.");
        assert_eq!(choice["message"]["content"], "Answer.");
        assert_eq!(choice["finish_reason"], "stop");
    }

    #[test]
    fn streaming_chat_splits_reasoning_and_content() {
        let choices = stream_choices(&reasoning_chat(true));
        let collect = |field: &str| -> String {
            choices
                .iter()
                .filter_map(|choice| choice["delta"][field].as_str())
                .collect()
        };
        assert_eq!(collect("reasoning_content"), "Sketch.");
        assert_eq!(collect("content"), "Answer.");
        assert_eq!(choices.last().unwrap()["finish_reason"], "stop");
    }

    fn tool_chat(stream: bool) -> String {
        chat(
            "<tool_call><function=get_weather><parameter=city>Paris</parameter></function></tool_call>",
            json!({
                "messages": [{"role": "user", "content": "Weather?"}],
                "enable_thinking": false,
                "stream": stream,
                "tools": [{"type": "function", "function": {
                    "name": "get_weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                }}],
            }),
        )
    }

    #[test]
    fn non_streaming_chat_parses_tool_call() {
        let response: Value = serde_json::from_str(&tool_chat(false)).unwrap();
        let choice = &response["choices"][0];
        assert_eq!(choice["finish_reason"], "tool_calls");
        assert!(choice["message"]["content"].is_null());
        let calls = choice["message"]["tool_calls"].as_array().unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["type"], "function");
        assert_eq!(calls[0]["function"]["name"], "get_weather");
        let args = calls[0]["function"]["arguments"].as_str().unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(args).unwrap(),
            json!({"city": "Paris"})
        );
    }

    #[test]
    fn streaming_chat_parses_tool_call() {
        let choices = stream_choices(&tool_chat(true));
        let mut names = Vec::new();
        let mut args = String::new();
        for choice in &choices {
            let delta = &choice["delta"];
            assert_eq!(delta["content"].as_str().unwrap_or(""), "");
            for calls in delta["tool_calls"].as_array().into_iter().flatten() {
                assert_eq!(calls["index"], 0);
                if let Some(name) = calls["function"]["name"].as_str() {
                    names.push(name);
                }
                if let Some(fragment) = calls["function"]["arguments"].as_str() {
                    args.push_str(fragment);
                }
            }
        }
        assert_eq!(names, ["get_weather"]);
        assert_eq!(
            serde_json::from_str::<Value>(&args).unwrap(),
            json!({"city": "Paris"})
        );
        assert_eq!(choices.last().unwrap()["finish_reason"], "tool_calls");
    }
}

fn context_limited_server(ctx: usize) -> ServerHandle {
    // Enforce the real engine's eight-token reserve and echo the received generation cap.
    let worker = r#"
import sys
ctx = int(sys.argv[1])
print(f'READY {ctx}', flush=True)
for line in sys.stdin:
    fields = line.split()
    if fields[0] != 'GEN':
        continue
    cap = int(fields[1])
    prompt = len(fields[-1].split(','))
    if prompt + cap + 8 > ctx:
        print('ERR exceeds the context', flush=True)
        continue
    answer = str(cap)[:cap]
    for token in answer.encode('ascii'):
        print(f'T {token}', flush=True)
    print(f'DONE {len(answer)} {prompt} 1.0 1.0 stop 0 0 0', flush=True)
"#;
    let engine = Arc::new(
        StdioSubprocessEngine::spawn(
            "python3",
            &["-u".into(), "-c".into(), worker.into(), ctx.to_string()],
            &[],
            ctx,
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

#[test]
fn rust_chat_context_budget_reserves_engine_slack() {
    let srv = context_limited_server(262_144);
    let chat = |srv: &ServerHandle, req: &serde_json::Value| {
        raw_http_request(
            srv.port(),
            "POST",
            "/v1/chat/completions",
            &[],
            Some(&req.to_string()),
        )
    };
    let req = serde_json::json!({
        "messages": [{"role":"user","content":"What is the weather in Tokyo?"}],
        "enable_thinking": false,
        "tools": [{
            "type":"function",
            "function": {"name":"get_weather","parameters":{"type":"object"}}
        }],
    });
    let (status, _, body) = chat(&srv, &req);
    assert_eq!(status, 200, "{body}");
    let body: serde_json::Value = serde_json::from_str(&body).unwrap();
    let prompt = body["usage"]["prompt_tokens"].as_u64().unwrap();
    let expected_cap = (262_144 - prompt - 8).to_string();
    assert_eq!(body["choices"][0]["message"]["content"], expected_cap);

    // Both explicit aliases retain clamping on the same tool-bearing prompt.
    for key in ["max_completion_tokens", "max_tokens"] {
        let mut capped = req.clone();
        capped[key] = 262_144.into();
        let (status, _, body) = chat(&srv, &capped);
        assert_eq!(status, 200, "{body}");
        let body: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(body["choices"][0]["message"]["content"], expected_cap);
    }

    let mut streamed = req;
    streamed["stream"] = true.into();
    let (status, _, body) = chat(&srv, &streamed);
    assert_eq!(status, 200, "{body}");
    assert!(body.contains("data: [DONE]"), "{body}");
    assert!(!body.contains("server_error"), "{body}");

    let srv = context_limited_server(prompt as usize + 8);
    let (status, headers, body) = chat(&srv, &streamed);
    assert_eq!(status, 400, "{body}");
    assert!(body.contains("context_length_exceeded"), "{body}");
    assert!(!headers.contains("text/event-stream"), "{headers}");
    assert!(!body.contains("data: [DONE]"), "{body}");
}

#[test]
fn rust_completion_context_budget_keeps_prefill_only_at_boundary() {
    let srv = context_limited_server(11);
    for path in ["/completion", "/v1/completions"] {
        let post = |body: &str| raw_http_request(srv.port(), "POST", path, &[], Some(body));
        let (status, _, body) = post(r#"{"prompt":[97,98]}"#);
        assert_eq!(status, 200, "{body}");
        let body: serde_json::Value = serde_json::from_str(&body).unwrap();
        let text = if path == "/completion" {
            &body["content"]
        } else {
            &body["choices"][0]["text"]
        };
        assert_eq!(text, "1");

        let (status, _, body) = post(r#"{"prompt":[97,98,99],"n_predict":0}"#);
        assert_eq!(status, 200, "{body}");
        let (status, headers, body) = post(r#"{"prompt":[97,98,99],"stream":true}"#);
        assert_eq!(status, 400, "{body}");
        assert!(body.contains("context_length_exceeded"), "{body}");
        assert!(!headers.contains("text/event-stream"), "{headers}");
    }
}

#[test]
fn test_blackbox_all_12_endpoint_checks_in_process() {
    let tok = ByteTokenizer::new();
    let scripts = vec![
        "Completion alpha.".to_string(),
        "Completion beta.".to_string(),
        "Token array completion.".to_string(),
        "OpenAI text completion sync.".to_string(),
        "OpenAI text completion stream.".to_string(),
        "Analyzing request.</think>\n\nHello from Talus!".to_string(),
        "Step 1.</think>\n\nStreamed reply!".to_string(),
        "Call weather tool.</think>\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>".to_string(),
        "</think>\n<tool_call>get_weather<arg_key>city</arg_key><arg_value>Tokyo</arg_value></tool_call>".to_string(),
        "Reasoning trace.</think>\n\nResponse API answer.".to_string(),
        "</think>Streamed response output.".to_string(),
        "Anthropic thought.</think>\n\nAnthropic message text.".to_string(),
        "Thinking for tool.</think><tool_call><function=get_weather><parameter=city>Berlin</parameter></function></tool_call>".to_string(),
    ];
    let engine = Arc::new(ScriptedMockEngine::with_scripts(scripts));

    let scratch_slots = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("talus-slots-{}", std::process::id()));
    // port 0: any free port (8000, the default, may be taken on the machine running the tests)
    let cfg = ServerConfig {
        port: 0,
        model_name: "qwen3.8-27b".to_string(),
        model_aliases: vec!["qwen27".to_string()],
        n_parallel: 4,
        slot_save_path: scratch_slots.to_string_lossy().to_string(),
        ..Default::default()
    };

    let state = Arc::new(ServiceState::new(cfg, engine, tok));
    let mut srv = TalusServer::bind(state)
        .expect("start server")
        .start_background();
    let port = srv.port();

    // 1. /health + DNS rebinding protection
    let (st, _, body) = raw_http_request(port, "GET", "/health", &[], None);
    assert_eq!(st, 200);
    let h = JsonValue::parse(&body).unwrap();
    assert_eq!(h.get_str("status"), Some("ok"));
    let (st_rebind, _, _) = raw_http_request(
        port,
        "GET",
        "/health",
        &[("Host", "evil.attacker.example.com")],
        None,
    );
    assert_eq!(st_rebind, 403);

    // 2. /v1/models
    let (st, _, body) = raw_http_request(port, "GET", "/v1/models", &[], None);
    assert_eq!(st, 200);
    let models = JsonValue::parse(&body).unwrap();
    let arr = models.get("data").and_then(|v| v.as_array()).unwrap();
    assert_eq!(arr.len(), 2);

    // 3. /props
    let (st, _, body) = raw_http_request(port, "GET", "/props", &[], None);
    assert_eq!(st, 200);
    let props = JsonValue::parse(&body).unwrap();
    assert!(props.get("default_generation_settings").is_some());
    assert!(props.get_str("chat_template").is_some());
    assert_eq!(props.get_usize("total_slots"), Some(1));
    assert_eq!(
        props
            .get("hip_Runtime_tuning")
            .and_then(|tuning| tuning.get_usize("n_parallel")),
        Some(1)
    );

    // 4. /slots
    let (st, _, body) = raw_http_request(port, "GET", "/slots", &[], None);
    assert_eq!(st, 200);
    let slots = JsonValue::parse(&body).unwrap();
    let slots = slots.as_array().unwrap();
    assert_eq!(slots.len(), 1);
    assert_eq!(slots[0].get_usize("id"), Some(0));
    let (st_bad_slot, _, _) = raw_http_request(
        port,
        "POST",
        "/slots/0?action=save",
        &[],
        Some(r#"{"filename":"../escape.bin"}"#),
    );
    assert_eq!(st_bad_slot, 400);

    // 5. /tokenize + /detokenize
    let (st, _, body) = raw_http_request(
        port,
        "POST",
        "/tokenize",
        &[],
        Some(r#"{"content":"Hello Talus!"}"#),
    );
    assert_eq!(st, 200);
    let tok_res = JsonValue::parse(&body).unwrap();
    let tokens_json = tok_res.get("tokens").unwrap().to_json_string();
    let (st, _, body) = raw_http_request(
        port,
        "POST",
        "/detokenize",
        &[],
        Some(&format!(r#"{{"tokens":{tokens_json}}}"#)),
    );
    assert_eq!(st, 200);
    let detok_res = JsonValue::parse(&body).unwrap();
    assert_eq!(detok_res.get_str("content"), Some("Hello Talus!"));

    // 6. /completion (ignore_eos, cache_prompt, timings, token array)
    let (st, _, body) = raw_http_request(
        port,
        "POST",
        "/completion",
        &[],
        Some(
            r#"{"prompt":"Shared prompt prefix","n_predict":17,"ignore_eos":true,"cache_prompt":true}"#,
        ),
    );
    assert_eq!(st, 200);
    let c1 = JsonValue::parse(&body).unwrap();
    assert_eq!(c1.get_str("content"), Some("Completion alpha."));
    assert!(c1.get("timings").is_some());

    let (st, _, body) = raw_http_request(
        port,
        "POST",
        "/completion",
        &[],
        Some(r#"{"prompt":"Shared prompt prefix extended","n_predict":32,"cache_prompt":true}"#),
    );
    assert_eq!(st, 200);
    let c2 = JsonValue::parse(&body).unwrap();
    assert!(
        c2.get("timings")
            .and_then(|t| t.get_i64("cache_n"))
            .unwrap_or(0)
            > 0
    );

    let (st, _, body) = raw_http_request(
        port,
        "POST",
        "/completion",
        &[],
        Some(r#"{"prompt":[72,105],"n_predict":32}"#),
    );
    assert_eq!(st, 200);
    let c3 = JsonValue::parse(&body).unwrap();
    assert_eq!(c3.get_str("content"), Some("Token array completion."));

    // 7. /v1/completions (sync + stream)
    let (st, _, body) = raw_http_request(
        port,
        "POST",
        "/v1/completions",
        &[],
        Some(r#"{"model":"qwen3.8-27b","prompt":"Hello","max_tokens":32}"#),
    );
    assert_eq!(st, 200);
    let vc1 = JsonValue::parse(&body).unwrap();
    assert_eq!(
        vc1.get("choices")
            .and_then(|c| c.as_array())
            .and_then(|a| a.first())
            .and_then(|c| c.get_str("text")),
        Some("OpenAI text completion sync.")
    );

    let (st, _, body) = raw_http_request(
        port,
        "POST",
        "/v1/completions",
        &[],
        Some(r#"{"model":"qwen3.8-27b","prompt":"Hello","max_tokens":32,"stream":true}"#),
    );
    assert_eq!(st, 200);
    let vc_sse = parse_sse(&body);
    assert_eq!(vc_sse.last().map(|(_, d)| d.as_str()), Some("[DONE]"));

    // 8. /v1/chat/completions (sync + stream + thinking + Qwen/GLM tool_calls + cached_tokens)
    let (st, _, body) = raw_http_request(
        port,
        "POST",
        "/v1/chat/completions",
        &[],
        Some(r#"{"model":"qwen3.8-27b","messages":[{"role":"user","content":"Hello!"}]}"#),
    );
    assert_eq!(st, 200);
    let cc1 = JsonValue::parse(&body).unwrap();
    let msg1 = cc1
        .get("choices")
        .and_then(|c| c.as_array())
        .and_then(|a| a.first())
        .and_then(|c| c.get("message"))
        .unwrap();
    assert_eq!(msg1.get_str("content"), Some("Hello from Talus!"));
    assert_eq!(
        msg1.get_str("reasoning_content"),
        Some("Analyzing request.")
    );

    let (st, _, body) = raw_http_request(
        port,
        "POST",
        "/v1/chat/completions",
        &[],
        Some(
            r#"{"model":"qwen27","stream":true,"messages":[{"role":"user","content":"Hello!"},{"role":"assistant","content":"Hi"},{"role":"user","content":"More"}]}"#,
        ),
    );
    assert_eq!(st, 200);
    let cc_sse = parse_sse(&body);
    assert_eq!(cc_sse.last().map(|(_, d)| d.as_str()), Some("[DONE]"));

    let (st, _, body) = raw_http_request(
        port,
        "POST",
        "/v1/chat/completions",
        &[],
        Some(
            r#"{"model":"qwen3.8-27b","messages":[{"role":"user","content":"Weather?"}],"tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]}"#,
        ),
    );
    assert_eq!(st, 200);
    let tc1 = JsonValue::parse(&body).unwrap();
    assert_eq!(
        tc1.get("choices")
            .and_then(|c| c.as_array())
            .and_then(|a| a.first())
            .and_then(|c| c.get_str("finish_reason")),
        Some("tool_calls")
    );

    let (st, _, body) = raw_http_request(
        port,
        "POST",
        "/v1/chat/completions",
        &[],
        Some(
            r#"{"model":"qwen3.8-27b","messages":[{"role":"user","content":"Weather?"}],"tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]}"#,
        ),
    );
    assert_eq!(st, 200);
    let tc2 = JsonValue::parse(&body).unwrap();
    assert_eq!(
        tc2.get("choices")
            .and_then(|c| c.as_array())
            .and_then(|a| a.first())
            .and_then(|c| c.get_str("finish_reason")),
        Some("tool_calls")
    );

    // 9. /v1/responses (sync + stream + GET/DELETE 404)
    let (st, _, body) = raw_http_request(
        port,
        "POST",
        "/v1/responses",
        &[],
        Some(
            r#"{"model":"qwen3.8-27b","input":"Explain gravity","include":["reasoning.encrypted_content"]}"#,
        ),
    );
    assert_eq!(st, 200);
    let r1 = JsonValue::parse(&body).unwrap();
    assert_eq!(r1.get_str("object"), Some("response"));
    assert_eq!(r1.get_str("status"), Some("completed"));

    let (st, _, body) = raw_http_request(
        port,
        "POST",
        "/v1/responses",
        &[],
        Some(r#"{"model":"qwen3.8-27b","input":"Follow up","stream":true}"#),
    );
    assert_eq!(st, 200);
    let r_sse = parse_sse(&body);
    assert!(r_sse
        .iter()
        .any(|(ev, _)| ev.as_deref() == Some("response.completed")));

    let (st_get_r, _, _) = raw_http_request(port, "GET", "/v1/responses/resp_123", &[], None);
    assert_eq!(st_get_r, 404);
    let (st_del_r, _, _) = raw_http_request(port, "DELETE", "/v1/responses/resp_123", &[], None);
    assert_eq!(st_del_r, 404);

    // 10. /v1/messages + /v1/messages/count_tokens
    let (st, _, body) = raw_http_request(
        port,
        "POST",
        "/v1/messages/count_tokens",
        &[],
        Some(r#"{"model":"qwen3.8-27b","messages":[{"role":"user","content":"Count me"}]}"#),
    );
    assert_eq!(st, 200);
    let ct = JsonValue::parse(&body).unwrap();
    assert!(ct.get_i64("input_tokens").unwrap_or(0) > 0);

    let (st, _, body) = raw_http_request(
        port,
        "POST",
        "/v1/messages",
        &[],
        Some(
            r#"{"model":"qwen3.8-27b","max_tokens":128,"thinking":{"type":"enabled","budget_tokens":32},"messages":[{"role":"user","content":"Hello"}]}"#,
        ),
    );
    assert_eq!(st, 200);
    let am1 = JsonValue::parse(&body).unwrap();
    assert_eq!(am1.get_str("type"), Some("message"));

    let (st, _, body) = raw_http_request(
        port,
        "POST",
        "/v1/messages",
        &[],
        Some(
            r#"{"model":"qwen3.8-27b","max_tokens":256,"stream":true,"thinking":{"type":"enabled","budget_tokens":32},"tools":[{"name":"get_weather","input_schema":{"type":"object","properties":{"city":{"type":"string"}}}}],"messages":[{"role":"user","content":"Berlin weather"}]}"#,
        ),
    );
    assert_eq!(st, 200);
    let am_sse = parse_sse(&body);
    assert!(am_sse
        .iter()
        .any(|(ev, _)| ev.as_deref() == Some("message_stop")));

    // 11. /metrics
    let (st, _, body) = raw_http_request(port, "GET", "/metrics?format=prometheus", &[], None);
    assert_eq!(st, 200);
    assert!(body.contains("vllm:prompt_tokens_total"));
    assert!(body.contains("strata:live_state"));

    srv.stop();
    let _ = std::fs::remove_dir_all(&scratch_slots);

    // 12. API key auth enforcement
    let tok2 = ByteTokenizer::new();
    let engine2 = Arc::new(ScriptedMockEngine::new(tok2.clone()));
    let cfg2 = ServerConfig {
        port: 0,
        api_key: Some("secret-token".to_string()),
        ..Default::default()
    };
    let state2 = Arc::new(ServiceState::new(cfg2, engine2, tok2));
    let mut srv2 = TalusServer::bind(state2)
        .expect("start auth server")
        .start_background();
    let port2 = srv2.port();

    let (st_health, _, _) = raw_http_request(port2, "GET", "/health", &[], None);
    assert_eq!(st_health, 200);
    let (st_unauth, _, _) = raw_http_request(port2, "GET", "/v1/models", &[], None);
    assert_eq!(st_unauth, 401);
    let (st_bearer, _, _) = raw_http_request(
        port2,
        "GET",
        "/v1/models",
        &[("Authorization", "Bearer secret-token")],
        None,
    );
    assert_eq!(st_bearer, 200);
    let (st_xkey, _, _) = raw_http_request(
        port2,
        "GET",
        "/v1/models",
        &[("x-api-key", "secret-token")],
        None,
    );
    assert_eq!(st_xkey, 200);
    srv2.stop();
}

#[test]
fn test_stdio_subprocess_engine_protocol() {
    let py_mock = r#"
import sys
sys.stdout.write("READY 8192\n")
sys.stdout.flush()
for line in sys.stdin:
    line = line.strip()
    if line.startswith("GEN "):
        sys.stdout.write("RESUME 3\n")
        sys.stdout.write("PP 2 5\n")
        for b in [72, 105, 33]:
            sys.stdout.write(f"T {b}\n")
        sys.stdout.write("DONE 3 5 5.0 9.0 stop 1 2 3\n")
        sys.stdout.flush()
    elif line == "QUIT":
        break
"#;
    let engine = StdioSubprocessEngine::spawn(
        "python3",
        &[
            "-u".to_string(),
            "-c".to_string(),
            py_mock.to_string(),
            "--serve".to_string(),
        ],
        &[],
        4096,
    )
    .expect("spawn python mock stdio engine");
    assert_eq!(engine.max_context(), 8192);

    let req = GenerateRequest {
        prompt_ids: vec![1, 2, 3, 4, 5],
        images: None,
        max_new_tokens: 16,
        sampling: SamplingParams::default(),
        stop_tokens: vec![],
        stop_strings: vec![],
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let mut streamed = Vec::new();
    let mut pp_events = Vec::new();
    let timings = engine
        .generate(
            &req,
            cancel,
            &mut |tok| {
                streamed.push(tok);
                true
            },
            &mut |read, total| {
                pp_events.push((read, total));
            },
        )
        .expect("generate via stdio engine");

    assert_eq!(streamed, vec![72, 105, 33]);
    assert_eq!(pp_events, vec![(5, 5)]);
    assert_eq!(timings.cache_n, 3);
    assert_eq!(timings.predicted_n, 3);
    assert_eq!(timings.draft_n, Some(2));
    assert_eq!(timings.draft_accepted, Some(1));
}

#[test]
fn test_dual_server_python_and_rust_parity_suite() {
    let bin_path = PathBuf::from(env!("CARGO_BIN_EXE_talus-server"));
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let script_path = manifest_dir.join("tests").join("run_dual_server_parity.py");

    // python3 with jinja2 is required, not optional (serve/server.py renders chat templates with it): say so instead of
    // failing on a Python traceback. TALUS_SKIP_PY_PARITY=1 skips the test on purpose, loudly.
    let have_jinja2 = Command::new("python3")
        .args(["-c", "import jinja2"])
        .output()
        .is_ok_and(|o| o.status.success());
    if !have_jinja2 {
        if std::env::var("TALUS_SKIP_PY_PARITY").is_ok_and(|v| v == "1") {
            eprintln!("SKIPPED (TALUS_SKIP_PY_PARITY=1): needs python3 with jinja2");
            return;
        }
        panic!("the Python/Rust server parity test needs python3 with the jinja2 module (Debian/Ubuntu: python3-jinja2; or set TALUS_SKIP_PY_PARITY=1 to skip on purpose)");
    }

    let output = Command::new("python3")
        .arg(&script_path)
        .env("TALUS_SERVER_BIN", &bin_path)
        .output()
        .expect("failed to execute tests/run_dual_server_parity.py");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "run_dual_server_parity.py failed (status {:?}):\nSTDOUT:\n{}\nSTDERR:\n{}",
        output.status.code(),
        stdout,
        stderr
    );
    assert!(stdout.contains("ALL 12/12 DUAL-SERVER PARITY CHECKS PASSED"));
}

/// talus#58: the run config's "log" gets the engine's stderr (appended), and the engine still starts.
#[test]
fn test_run_config_log_receives_engine_stderr() {
    let dir = std::env::temp_dir().join(format!(
        "talus-fix58-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let log = dir.join("state").join("model.engine.log"); // parent missing: created on start
    let py_mock = r#"
import sys
sys.stderr.write("talus: fix58 engine starting\n")
sys.stderr.flush()
sys.stdout.write("READY 4096\n")
sys.stdout.flush()
for line in sys.stdin:
    if line.strip() == "QUIT":
        break
"#;
    let run_config = |log: &std::path::Path| {
        let raw = JsonValue::Object(vec![
            ("exe".to_string(), JsonValue::Str("python3".to_string())),
            (
                "args".to_string(),
                JsonValue::Array(vec![
                    JsonValue::Str("-u".to_string()),
                    JsonValue::Str("-c".to_string()),
                    JsonValue::Str(py_mock.to_string()),
                ]),
            ),
            ("log".to_string(), JsonValue::Str(log.display().to_string())),
            ("port".to_string(), JsonValue::Int(0)),
            // the stub engine has no model: byte tokens on purpose (a real engine needs a tokenizer)
            ("byte_tokenizer".to_string(), JsonValue::Bool(true)),
        ]);
        ServerConfig::from_json(&raw).expect("ServerConfig::from_json")
    };
    let wait_for = |n: usize| {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        loop {
            let text = std::fs::read_to_string(&log).unwrap_or_default();
            if text.matches("talus: fix58 engine starting").count() >= n
                || std::time::Instant::now() >= deadline
            {
                return text;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
    };

    let cfg = run_config(&log);
    assert_eq!(cfg.log_path.as_deref(), Some(log.as_path()));
    let state = ServiceState::from_config(cfg).expect("engine starts with a log path");
    let text = wait_for(1);
    assert!(
        text.contains("talus: fix58 engine starting\n"),
        "log: {text:?}"
    );
    drop(state);

    // A second start appends instead of truncating.
    let state = ServiceState::from_config(run_config(&log)).expect("second start");
    let text = wait_for(2);
    assert_eq!(
        text.matches("talus: fix58 engine starting").count(),
        2,
        "log: {text:?}"
    );
    drop(state);

    // A log that cannot be opened is a warning; the engine still starts (stderr passthrough only).
    let bad = std::path::Path::new("/proc/self/nonexistent-dir/x.engine.log");
    ServiceState::from_config(run_config(bad)).expect("engine starts with an unwritable log");

    let _ = std::fs::remove_dir_all(&dir);
}
