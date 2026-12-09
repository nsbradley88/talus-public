//! A `vision` block that names another model's projector is refused when the server starts (found serving
//! Qwen3.8-Flash-Next with the 27B's projector: the server started and every picture request got HTTP 503 "this
//! engine has no image encoder").

use std::path::{Path, PathBuf};

use talus_server::config::ServerConfig;
use talus_server::json::JsonValue;
use talus_server::server::ServiceState;

fn s(v: &mut Vec<u8>, t: &str) {
    v.extend((t.len() as u64).to_le_bytes());
    v.extend(t.as_bytes());
}

fn gguf(name: &str, key: &str, value: u32) -> PathBuf {
    let mut v = b"GGUF".to_vec();
    v.extend(3u32.to_le_bytes());
    v.extend(0u64.to_le_bytes());
    v.extend(2u64.to_le_bytes());
    s(&mut v, "general.architecture");
    v.extend(8u32.to_le_bytes());
    s(&mut v, "x");
    s(&mut v, key);
    v.extend(4u32.to_le_bytes());
    v.extend(value.to_le_bytes());
    let p = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "projector-width-{}-{name}.gguf",
        std::process::id()
    ));
    std::fs::write(&p, v).unwrap();
    p
}

fn start(mmproj: &Path, model: &Path) -> String {
    let cfg = format!(
        r#"{{"model_name":"m","exe":"/bin/false","args":["--native","{}"],"vision":{{"mmproj":"{}"}}}}"#,
        model.display(),
        mmproj.display()
    );
    let cfg = ServerConfig::from_json(&JsonValue::parse(&cfg).unwrap()).unwrap();
    match ServiceState::from_config(cfg) {
        Ok(_) => "started".to_string(),
        Err(e) => e,
    }
}

#[test]
fn another_models_projector_is_refused_at_start_with_both_widths() {
    let model = gguf("model", "qwen4exp.embedding_length", 2560);
    let wrong = gguf("wrong", "clip.vision.projection_dim", 5120);
    let right = gguf("right", "clip.vision.projection_dim", 2560);
    let e = start(&wrong, &model);
    assert!(e.starts_with("vision: the projector "), "{e}");
    assert!(
        e.contains("width 5120") && e.contains("embedding width of 2560"),
        "{e}"
    );
    // the matching projector gets past the check (this stub config then stops at the next start-up step)
    let e = start(&right, &model);
    assert!(!e.contains("produces rows of width"), "{e}");
    // a projector or model the check cannot read is left to the engine, as before
    let e = start(Path::new("/nonexistent-mmproj.gguf"), &model);
    assert!(!e.contains("produces rows of width"), "{e}");
    for p in [model, wrong, right] {
        let _ = std::fs::remove_file(p);
    }
}
