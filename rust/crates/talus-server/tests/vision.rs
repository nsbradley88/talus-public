//! Integration tests for native HIP in-process vision preprocessing and `GENI ... @px` binary handoff.
//!
//! Kept in its own integration test binary because turning vision markers on registers the per-process marker ID.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use talus_server::config::ServerConfig;
use talus_server::engine::{
    Engine, GenerateRequest, SamplingParams, ScriptedMockEngine, StdioSubprocessEngine,
};
use talus_server::json::JsonValue;
use talus_server::server::{ServerHandle, ServiceState, TalusServer};
use talus_server::tokenizer::{ByteTokenizer, IMAGE_PAD, VISION_END, VISION_START};
use talus_server::vision::VisionConfig;

const B64: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn b64(d: &[u8]) -> String {
    let mut o = String::new();
    for c in d.chunks(3) {
        let n = (u32::from(c[0]) << 16)
            | (u32::from(*c.get(1).unwrap_or(&0)) << 8)
            | u32::from(*c.get(2).unwrap_or(&0));
        for i in 0..4 {
            if i <= c.len() {
                o.push(B64[((n >> (18 - 6 * i)) & 63) as usize] as char);
            } else {
                o.push('=');
            }
        }
    }
    o
}

/// Generates a real 24-bit uncompressed BMP image of size `w x h` filled with solid `rgb`.
fn make_bmp(w: u32, h: u32, rgb: [u8; 3]) -> Vec<u8> {
    let row_bytes = (w as usize * 3 + 3) & !3;
    let pix_bytes = row_bytes * h as usize;
    let file_size = 54 + pix_bytes;
    let mut out = vec![0u8; file_size];
    out[0..2].copy_from_slice(b"BM");
    out[2..6].copy_from_slice(&(file_size as u32).to_le_bytes());
    out[10..14].copy_from_slice(&54u32.to_le_bytes());
    out[14..18].copy_from_slice(&40u32.to_le_bytes());
    out[18..22].copy_from_slice(&w.to_le_bytes());
    out[22..26].copy_from_slice(&h.to_le_bytes());
    out[26..28].copy_from_slice(&1u16.to_le_bytes());
    out[28..30].copy_from_slice(&24u16.to_le_bytes());
    for y in 0..h as usize {
        for x in 0..w as usize {
            let off = 54 + y * row_bytes + x * 3;
            out[off] = rgb[2]; // BGR
            out[off + 1] = rgb[1];
            out[off + 2] = rgb[0];
        }
    }
    out
}

fn bmp_data_url(w: u32, h: u32, rgb: [u8; 3]) -> String {
    format!("data:image/bmp;base64,{}", b64(&make_bmp(w, h, rgb)))
}

struct TestServer {
    srv: ServerHandle,
    engine: Arc<ScriptedMockEngine>,
    state: Arc<ServiceState>,
}

fn start(tune: impl FnOnce(&mut VisionConfig)) -> TestServer {
    let mut v = VisionConfig::new(PathBuf::from("/tmp/test-mmproj.gguf"));
    tune(&mut v);
    let cfg = ServerConfig {
        model_name: "qwen3.8-flash-next".to_string(),
        port: 0,
        vision: Some(v),
        ..Default::default()
    };
    let engine = Arc::new(ScriptedMockEngine::with_scripts(vec![
        "</think>\n\nok"
            .to_string();
        16
    ]));
    let state = Arc::new(ServiceState::new(cfg, engine.clone(), ByteTokenizer::new()));
    let srv = TalusServer::bind(state.clone()).unwrap().start_background();
    TestServer { srv, engine, state }
}

fn http_req(port: u16, method: &str, path: &str, body: Option<&str>) -> (u16, String) {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    let req = match body {
        Some(b) => format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
            b.len()
        ),
        None => format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"
        ),
    };
    s.write_all(req.as_bytes()).unwrap();
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    let (head, payload) = resp.split_once("\r\n\r\n").unwrap();
    (
        head.split_whitespace().nth(1).unwrap().parse().unwrap(),
        payload.to_string(),
    )
}

fn post(port: u16, path: &str, body: &str) -> (u16, String) {
    http_req(port, "POST", path, Some(body))
}

fn get(port: u16, path: &str) -> (u16, String) {
    http_req(port, "GET", path, None)
}

fn chat(parts: &str) -> String {
    format!(
        r#"{{"model":"qwen3.8-flash-next","max_tokens":4,"messages":[{{"role":"user","content":[{parts}]}}]}}"#
    )
}

fn image_part(url: &str) -> String {
    format!(r#"{{"type":"image_url","image_url":{{"url":"{url}"}}}}"#)
}

fn err_code(body: &str) -> String {
    JsonValue::parse(body)
        .unwrap()
        .get("error")
        .and_then(|e| e.get_str("code"))
        .unwrap_or("")
        .to_string()
}

#[test]
fn openai_chat_image_expands_tokens_caches_rgb_and_reports_vision_ms() {
    let s = start(|v| {
        v.max_image_tokens = 64;
        v.cache_bytes = 64 * 1024;
    });

    // Modality advertisements
    let (st, body) = get(s.srv.port(), "/health");
    assert_eq!(st, 200);
    assert_eq!(
        JsonValue::parse(&body).unwrap().get_bool("images"),
        Some(true)
    );
    let (st, body) = get(s.srv.port(), "/props");
    assert_eq!(st, 200);
    assert_eq!(
        JsonValue::parse(&body)
            .unwrap()
            .get("modalities")
            .and_then(|m| m.get_bool("vision")),
        Some(true)
    );

    // 64x32 BMP -> Qwen3-VL min_tokens=8 scales to 128x64 (4x2 = 8 tokens), resized frame = 128x64x3 = 24576 bytes
    let url = bmp_data_url(64, 32, [200, 100, 50]);
    let req = chat(&format!(
        r#"{{"type":"text","text":"what is this?"}},{}"#,
        image_part(&url)
    ));

    let (st, body) = post(s.srv.port(), "/v1/chat/completions", &req);
    assert_eq!(st, 200, "unexpected reply: {body}");
    let resp = JsonValue::parse(&body).unwrap();
    let vms = resp
        .get("timings")
        .and_then(|t| t.get("vision_ms"))
        .and_then(|v| v.as_f64());
    assert!(vms.is_some(), "expected timings.vision_ms in {body}");

    let prompt = s.engine.last_prompt();
    let tok = ByteTokenizer::new();
    let vs = tok.encode(VISION_START, true)[0];
    let pad = tok.encode(IMAGE_PAD, true)[0];
    let ve = tok.encode(VISION_END, true)[0];
    let pos = prompt
        .iter()
        .position(|&id| id == vs)
        .expect("vision_start");
    let mut expected_span = vec![vs];
    expected_span.resize(1 + 8, pad);
    expected_span.push(ve);
    assert_eq!(
        &prompt[pos..pos + expected_span.len()],
        expected_span.as_slice()
    );

    let (keys1, sizes1, frame1) = s.engine.last_images().expect("expected mock images");
    assert_eq!(keys1.len(), 1);
    assert_eq!(keys1[0].len(), 16);
    assert_eq!(sizes1, vec![(128, 64)]);
    assert_eq!(frame1.len(), 128 * 64 * 3);
    assert_eq!(&frame1[0..3], &[200, 100, 50]);

    // Second request with identical image hits bounded RGB cache and keeps exact same img_keys
    let (st, _) = post(s.srv.port(), "/v1/chat/completions", &req);
    assert_eq!(st, 200);
    let (keys2, sizes2, frame2) = s.engine.last_images().unwrap();
    assert_eq!(keys1, keys2);
    assert_eq!(sizes1, sizes2);
    assert_eq!(frame1, frame2);

    let (entries, bytes, hits, misses) = s.state.vision.as_ref().unwrap().cache_stats();
    assert_eq!(entries, 1);
    assert_eq!(bytes, (128 * 64 * 3) as u64);
    assert_eq!(misses, 1);
    assert_eq!(hits, 1);

    // Subsequent text-only request sends images=None and omits timings.vision_ms
    let text_req = r#"{"model":"qwen3.8-flash-next","max_tokens":4,"messages":[{"role":"user","content":"plain text"}]}"#;
    let (st, body) = post(s.srv.port(), "/v1/chat/completions", text_req);
    assert_eq!(st, 200);
    assert!(s.engine.last_images().is_none());
    let text_resp = JsonValue::parse(&body).unwrap();
    assert!(
        text_resp
            .get("timings")
            .and_then(|t| t.get("vision_ms"))
            .is_none(),
        "text-only response must omit vision_ms: {body}"
    );
}

#[test]
fn anthropic_messages_count_tokens_and_responses_accept_images() {
    let s = start(|v| {
        v.max_image_tokens = 64;
    });
    let raw_bmp = make_bmp(64, 64, [10, 20, 30]); // Qwen3-VL min_tokens=8 -> 96x96 (3x3 = 9 image tokens)
    let b64_bmp = b64(&raw_bmp);
    let anth_body = format!(
        r#"{{"model":"qwen3.8-flash-next","max_tokens":4,"messages":[{{"role":"user","content":[{{"type":"image","source":{{"type":"base64","media_type":"image/bmp","data":"{b64_bmp}"}}}},{{"type":"text","text":"count"}}]}}],"stream":false}}"#
    );

    let (st, body) = post(s.srv.port(), "/v1/messages/count_tokens", &anth_body);
    assert_eq!(st, 200, "count_tokens failed: {body}");
    let with_img = JsonValue::parse(&body)
        .unwrap()
        .get_i64("input_tokens")
        .unwrap();

    let text_only = r#"{"model":"qwen3.8-flash-next","max_tokens":4,"messages":[{"role":"user","content":"count"}]}"#;
    let (st, body) = post(s.srv.port(), "/v1/messages/count_tokens", text_only);
    assert_eq!(st, 200);
    let plain = JsonValue::parse(&body)
        .unwrap()
        .get_i64("input_tokens")
        .unwrap();
    // 1 vision_start + 9 image_pad + 1 vision_end = 11 extra tokens
    assert_eq!(with_img - plain, 11);

    let (st, body) = post(s.srv.port(), "/v1/messages", &anth_body);
    assert_eq!(st, 200, "anthropic messages failed: {body}");
    let (_, sizes, _) = s.engine.last_images().unwrap();
    assert_eq!(sizes, vec![(96, 96)]);

    // OpenAI Responses endpoint with input_image
    let url = bmp_data_url(32, 32, [1, 2, 3]);
    let resp_body = format!(
        r#"{{"model":"qwen3.8-flash-next","max_output_tokens":4,"input":[{{"role":"user","content":[{{"type":"input_image","image_url":"{url}"}},{{"type":"input_text","text":"hi"}}]}}]}}"#
    );
    let (st, body) = post(s.srv.port(), "/v1/responses", &resp_body);
    assert_eq!(st, 200, "responses failed: {body}");
    let (_, sizes, _) = s.engine.last_images().unwrap();
    assert_eq!(sizes, vec![(96, 96)]);
}

#[test]
fn invalid_images_and_limits_return_400_with_stable_error_codes() {
    let s = start(|v| {
        v.max_images = 2;
        v.max_image_bytes = 10_000;
        v.max_pixels = 64 * 64;
        v.max_total_image_tokens = 3;
    });

    // Remote http URL rejected
    let (st, body) = post(
        s.srv.port(),
        "/v1/chat/completions",
        &chat(&image_part("https://example.com/a.png")),
    );
    assert_eq!(st, 400);
    assert_eq!(err_code(&body), "invalid_image");

    // WebP rejected
    let webp = format!("data:image/webp;base64,{}", b64(b"RIFF\x24\0\0\0WEBPVP8 "));
    let (st, body) = post(
        s.srv.port(),
        "/v1/chat/completions",
        &chat(&image_part(&webp)),
    );
    assert_eq!(st, 400);
    assert_eq!(err_code(&body), "invalid_image");

    // Corrupted PNG (valid header, invalid compressed payload) rejected during decode
    let mut bad_png = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR".to_vec();
    bad_png.extend([0, 0, 0, 32, 0, 0, 0, 32, 8, 2, 0, 0, 0]);
    let bad_url = format!("data:image/png;base64,{}", b64(&bad_png));
    let (st, body) = post(
        s.srv.port(),
        "/v1/chat/completions",
        &chat(&image_part(&bad_url)),
    );
    assert_eq!(st, 400);
    assert_eq!(err_code(&body), "invalid_image");

    // Over max_images (3 > 2)
    let small = bmp_data_url(32, 32, [5, 5, 5]);
    let three = format!(
        "{},{},{}",
        image_part(&small),
        image_part(&small),
        image_part(&small)
    );
    let (st, body) = post(s.srv.port(), "/v1/chat/completions", &chat(&three));
    assert_eq!(st, 400);
    assert_eq!(err_code(&body), "image_too_large");

    // Over max_total_image_tokens (4 > 3 for 64x64)
    let big_tok = bmp_data_url(64, 64, [9, 9, 9]);
    let (st, body) = post(
        s.srv.port(),
        "/v1/chat/completions",
        &chat(&image_part(&big_tok)),
    );
    assert_eq!(st, 400);
    assert_eq!(err_code(&body), "image_too_large");
}

#[test]
fn config_parses_vision_block_and_wires_native_hip_cli_args() {
    let v = JsonValue::parse(
        r#"{
            "model": "/models/flash-next.pack",
            "vision": {
                "mmproj": "/models/mmproj.gguf",
                "max_image_tokens": 2048,
                "max_total_image_tokens": 4096,
                "max_images": 4,
                "cache_mib": 64,
                "preprocess": "direct"
            }
        }"#,
    )
    .unwrap();
    let cfg = ServerConfig::from_json(&v).unwrap();
    let vis = cfg.vision.expect("vision config");
    assert_eq!(vis.mmproj, PathBuf::from("/models/mmproj.gguf"));
    assert_eq!(vis.max_image_tokens, 2048);
    assert_eq!(vis.max_total_image_tokens, 4096);
    assert_eq!(vis.max_images, 4);
    assert_eq!(vis.cache_bytes, 64 * 1024 * 1024);
    assert_eq!(vis.preprocess, talus_vision::Mode::Direct);
    assert!(cfg.engine_args.iter().any(|a| a == "--vision"));
    assert!(!cfg.engine_args.iter().any(|a| a == "--cpp-engine"));
    assert!(cfg
        .engine_args
        .windows(2)
        .any(|w| w == ["--mmproj", "/models/mmproj.gguf"]));
    assert!(cfg
        .engine_args
        .windows(2)
        .any(|w| w == ["--vision-max-tokens", "2048"]));
    assert!(cfg
        .engine_args
        .windows(2)
        .any(|w| w == ["--vision-max-rows", "4096"]));
}

#[test]
fn stdio_subprocess_engine_sends_geni_px_binary_frame_and_parses_vms() {
    let stub = r#"
import sys
sys.stdout.write("READY 4096 0\n")
sys.stdout.flush()
while True:
    raw = sys.stdin.buffer.readline()
    if not raw:
        break
    line = raw.decode("utf-8").strip()
    if line == "QUIT":
        break
    if line.startswith("GENI "):
        toks = line.split()
        px = [t.split("=", 1)[1] for t in toks if t.startswith("img_px=")][0]
        assert "@px" in toks, f"missing @px in {line}"
        total = 0
        for wh in px.split(","):
            w, h = [int(x) for x in wh.split("x")]
            total += w * h * 3
        frame = sys.stdin.buffer.read(total)
        assert len(frame) == total, f"short frame {len(frame)} != {total}"
        assert frame[:3] == bytes([77, 88, 99]), f"bad first pixel {list(frame[:3])}"
        assert frame[-3:] == bytes([77, 88, 99]), f"bad last pixel {list(frame[-3:])}"
        sys.stdout.write("VMS 17.4\n")
        sys.stdout.write("T 65\n")
        sys.stdout.write("DONE 1 5 2.0 3.0 stop 0 0 0\n")
        sys.stdout.flush()
    elif line.startswith("GEN "):
        sys.stdout.write("T 66\n")
        sys.stdout.write("DONE 1 3 1.0 1.5 stop 0 0 0\n")
        sys.stdout.flush()
"#;
    let engine = StdioSubprocessEngine::spawn(
        std::path::Path::new("python3"),
        &["-u".to_string(), "-c".to_string(), stub.to_string()],
        &[],
        4096,
    )
    .expect("spawn python GENI @px stub");

    // 1. Send GENI @px request with a real 32x32 solid RGB frame
    let mut rgb = Vec::with_capacity(32 * 32 * 3);
    for _ in 0..(32 * 32) {
        rgb.extend_from_slice(&[77, 88, 99]);
    }
    let img = Arc::new(talus_server::vision::ImageInput {
        keys: vec!["0123456789abcdef".to_string()],
        sizes: vec![(32, 32)],
        frame: rgb,
        prep_ms_tenths: 10,
    });
    let req1 = GenerateRequest {
        prompt_ids: vec![1, 2, 3, 4, 5],
        images: Some(img),
        max_new_tokens: 4,
        sampling: SamplingParams::default(),
        stop_tokens: vec![],
        stop_strings: vec![],
    };
    let mut toks1 = Vec::new();
    let t1 = engine
        .generate(
            &req1,
            Arc::new(AtomicBool::new(false)),
            &mut |t| {
                toks1.push(t);
                true
            },
            &mut |_, _| {},
        )
        .expect("GENI @px generate");
    assert_eq!(toks1, vec![65]);
    assert_eq!(t1.vision_ms, Some(17.4));

    // 2. Follow immediately with a plain GEN request to verify stream stayed 100% framed
    let req2 = GenerateRequest {
        prompt_ids: vec![10, 20, 30],
        images: None,
        max_new_tokens: 4,
        sampling: SamplingParams::default(),
        stop_tokens: vec![],
        stop_strings: vec![],
    };
    let mut toks2 = Vec::new();
    let t2 = engine
        .generate(
            &req2,
            Arc::new(AtomicBool::new(false)),
            &mut |t| {
                toks2.push(t);
                true
            },
            &mut |_, _| {},
        )
        .expect("plain GEN generate after GENI @px");
    assert_eq!(toks2, vec![66]);
    assert_eq!(t2.vision_ms, None);
}

/// A vision block on Qwen4-35B-A3B (its run config starts bin/qwen4/talus-cli with --cpp-engine, which takes images
/// since ) is accepted and the projector reaches the engine's arguments; the same block on any other engine
/// started with --cpp-engine (no image input there) is refused at start with a plain message instead of the engine
/// exiting before READY.
#[test]
fn vision_block_on_the_cpp_engine_is_taken_by_qwen4_and_refused_elsewhere() {
    let v = JsonValue::parse(
        r#"{
            "exe": "/t/bin/qwen4/talus-cli",
            "args": ["--cpp-engine", "--pack", "/m/q4/pack", "--native", "/m/q4/Qwen4.gguf"],
            "model_name": "qwen4-35b-a3b",
            "vision": {"mmproj": "/m/q4/mmproj-BF16.gguf"}
        }"#,
    )
    .unwrap();
    let c = ServerConfig::from_json(&v).unwrap();
    assert_eq!(
        c.vision.as_ref().map(|x| x.mmproj.clone()),
        Some(std::path::PathBuf::from("/m/q4/mmproj-BF16.gguf"))
    );
    let other = JsonValue::parse(
        r#"{
            "exe": "/t/bin/talus-cli",
            "args": ["--cpp-engine", "--pack", "/m/fn/pack"],
            "model_name": "qwen3.8-flash-next",
            "vision": {"mmproj": "/m/fn/mmproj-BF16.gguf"}
        }"#,
    )
    .unwrap();
    let e = ServerConfig::from_json(&other).unwrap_err();
    assert_eq!(e, talus_server::config::VISION_UNSUPPORTED);
    assert!(e.contains("not supported on this engine"), "{e}");
    // the same config with the block switched off still starts
    let off = JsonValue::parse(
        r#"{
            "exe": "/t/bin/qwen4/talus-cli",
            "args": ["--cpp-engine", "--pack", "/m/q4/pack"],
            "model_name": "qwen4-35b-a3b",
            "vision": {"mmproj": "/m/q4/mmproj-BF16.gguf", "enabled": false}
        }"#,
    )
    .unwrap();
    assert!(ServerConfig::from_json(&off).unwrap().vision.is_none());
}
