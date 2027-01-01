//! `reasoning_budget_tokens`, in a request or in the run config: thinking that reaches it is closed and the model goes on.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::Arc;

use talus_server::config::ServerConfig;
use talus_server::engine::ScriptedMockEngine;
use talus_server::json::JsonValue;
use talus_server::server::{ServerHandle, ServiceState, TalusServer};
use talus_server::tokenizer::ByteTokenizer;

const WRAP_UP: &str = "\n\nI have thought about this long enough; time to give my answer.\n";

fn post_raw(port: u16, body: &str) -> String {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    s.write_all(req.as_bytes()).unwrap();
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    assert!(resp.starts_with("HTTP/1.1 200"), "{resp}");
    resp.split_once("\r\n\r\n").unwrap().1.to_string()
}

/// (reasoning, content, finish_reason, completion tokens)
fn ask(port: u16, extra: &str) -> (String, String, String, usize) {
    let body = post_raw(
        port,
        &format!(r#"{{"messages":[{{"role":"user","content":"q"}}]{extra}}}"#),
    );
    let v = JsonValue::parse(&body).unwrap();
    let choice = match v.get("choices") {
        Some(JsonValue::Array(a)) => a[0].clone(),
        other => panic!("{other:?}"),
    };
    let msg = choice.get("message").unwrap();
    (
        msg.get_str("reasoning_content").unwrap_or("").to_string(),
        msg.get_str("content").unwrap_or("").to_string(),
        choice.get_str("finish_reason").unwrap_or("").to_string(),
        v.get("usage")
            .unwrap()
            .get_usize("completion_tokens")
            .unwrap(),
    )
}

/// A first turn that never closes its thinking. The mock's tokens are bytes.
fn runaway() -> String {
    "Wait, let me reconsider.\n".repeat(200)
}

fn start(budget: usize, scripts: Vec<String>) -> (ServerHandle, Arc<ScriptedMockEngine>) {
    let engine = Arc::new(ScriptedMockEngine::with_scripts(scripts));
    let cfg = ServerConfig {
        model_name: "qwen3.8-27b".to_string(),
        port: 0,
        reasoning_budget: budget,
        ..Default::default()
    };
    let state = Arc::new(ServiceState::new(cfg, engine.clone(), ByteTokenizer::new()));
    (TalusServer::bind(state).unwrap().start_background(), engine)
}

fn key_set() -> bool {
    std::env::var("STRATA_API_KEY").is_ok() || std::env::var("TALUS_API_KEY").is_ok()
}

#[test]
fn a_runaway_thought_is_closed_and_answered() {
    if key_set() {
        return;
    }
    let (srv, eng) = start(60, vec![runaway(), "The answer is 3.".to_string()]);
    let (think, answer, finish, tokens) = ask(srv.port(), r#","max_tokens":8000"#);
    assert_eq!(think, format!("{}{WRAP_UP}", &runaway()[..60]));
    assert_eq!(
        (answer.as_str(), finish.as_str()),
        ("The answer is 3.", "stop")
    );
    assert!(tokens < 200, "{tokens}");
    // the engine went on from the thinking it had given, closed
    let prompt = ByteTokenizer::new().decode(&eng.last_prompt());
    let closed = format!("{}{WRAP_UP}</think>\n\n", &runaway()[..60]);
    assert!(prompt.ends_with(&closed), "{prompt}");
}

#[test]
fn a_character_is_not_cut_in_half() {
    if key_set() {
        return;
    }
    // token 61 is the first half of the 31st letter
    let (srv, _eng) = start(61, vec!["é".repeat(400), "Done.".to_string()]);
    let (think, answer, _, _) = ask(srv.port(), r#","max_tokens":8000"#);
    assert_eq!(think, format!("{}{WRAP_UP}", "é".repeat(31)));
    assert_eq!(answer, "Done.");
}

#[test]
fn a_tool_call_after_the_budget_is_a_tool_call() {
    if key_set() {
        return;
    }
    let call = "<tool_call>\n<function=shell>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>";
    let (srv, _eng) = start(60, vec![runaway(), call.to_string()]);
    let body = post_raw(
        srv.port(),
        r#"{"messages":[{"role":"user","content":"q"}],"max_tokens":8000,"tools":[{"type":"function","function":{"name":"shell","parameters":{"type":"object","properties":{"command":{"type":"string"}}}}}]}"#,
    );
    assert!(body.contains(r#""tool_calls""#), "{body}");
    assert!(
        body.contains(r#""name":"shell""#) || body.contains(r#""name": "shell""#),
        "{body}"
    );
}

#[test]
fn a_stream_carries_the_wrap_up_and_the_answer() {
    if key_set() {
        return;
    }
    let (srv, _eng) = start(60, vec![runaway(), "Done.".to_string()]);
    let body = post_raw(
        srv.port(),
        r#"{"messages":[{"role":"user","content":"q"}],"max_tokens":8000,"stream":true}"#,
    );
    assert_eq!(body.matches("[DONE]").count(), 1, "{body}");
    assert!(!body.contains("</think>"), "{body}");
    assert!(body.contains(r#""content""#), "{body}");
}

#[test]
fn a_short_thought_is_left_alone() {
    if key_set() {
        return;
    }
    let (srv, eng) = start(
        60,
        vec![
            "Short.\n</think>\n\nFour.".to_string(),
            "second turn".to_string(),
        ],
    );
    let (think, answer, _, _) = ask(srv.port(), r#","max_tokens":8000"#);
    assert_eq!((think.trim(), answer.as_str()), ("Short.", "Four."));
    assert!(!ByteTokenizer::new()
        .decode(&eng.last_prompt())
        .contains("Short."));
}

#[test]
fn a_request_sets_or_lifts_the_budget() {
    if key_set() {
        return;
    }
    // lifted for one request: the whole thought, and no second turn
    let (srv, _eng) = start(60, vec![runaway(), "second turn".to_string()]);
    let (think, answer, _, _) = ask(
        srv.port(),
        r#","max_tokens":8000,"reasoning_budget_tokens":0"#,
    );
    assert!(!think.contains(WRAP_UP));
    assert!(!answer.contains("second turn"), "{answer}");
    // none in the config, one in the request
    let (srv, _eng) = start(0, vec![runaway(), "Three.".to_string()]);
    let (think, answer, _, _) = ask(
        srv.port(),
        r#","max_tokens":8000,"reasoning_budget_tokens":60"#,
    );
    assert!(think.contains(WRAP_UP));
    assert_eq!(answer, "Three.");
}

#[test]
fn a_budget_near_max_tokens_leaves_room_for_the_answer() {
    if key_set() {
        return;
    }
    // half of 1000 is kept for the answer
    let (srv, _eng) = start(8000, vec![runaway(), "Three.".to_string()]);
    let (think, answer, finish, _) = ask(srv.port(), r#","max_tokens":1000"#);
    assert_eq!(think, format!("{}{WRAP_UP}", &runaway()[..500]));
    assert_eq!((answer.as_str(), finish.as_str()), ("Three.", "stop"));
    // no room even for the wrap-up: the reply ends at max_tokens, as without a budget
    let (srv, _eng) = start(60, vec![runaway(), "Three.".to_string()]);
    let (think, _, finish, tokens) = ask(srv.port(), r#","max_tokens":40"#);
    assert!(!think.contains(WRAP_UP));
    assert_eq!((finish.as_str(), tokens), ("length", 40));
}
