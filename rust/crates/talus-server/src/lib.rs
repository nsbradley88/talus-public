//! HTTP API server (OpenAI, Anthropic, llama.cpp) and stdio engine protocol.

pub use talus_core_api as api;

pub mod code_span;
pub mod config;
pub mod control;
pub mod energy;
pub mod engine;
pub mod fingerprint;
pub mod frontend;
pub mod gguf_meta;
pub mod heap;
pub mod json;
pub mod logprobs;
pub mod prometheus;
pub mod responses;
pub mod server;
pub mod tokenizer;
mod tool_plan;
pub mod vision;

pub use config::{ServerConfig, DEFERRED_FEATURES, DROPPED_FEATURES};
#[cfg(feature = "mixed_batch")]
pub use engine::SlotInfo;
pub use engine::{
    Engine, EngineError, EngineTimings, GenerateRequest, SamplingParams, ScorePosition,
    ScoreRequest, ScoreResult, ScriptedMockEngine, StdioSubprocessEngine, TokenLogprob,
};
pub use json::JsonValue;
#[cfg(feature = "mixed_batch")]
pub use server::engine_launch;
#[cfg(feature = "mixed_batch")]
pub use server::experimental_batch_refusal;
pub use server::{slot_filename_problem, ServerHandle, ServiceState, TalusServer};
pub use tokenizer::{ByteTokenizer, Detokenizer, StopMatcher};

pub const CRATE_NAME: &str = "talus-server";

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn crate_identity() {
        assert_eq!(api::CONTRACT_VERSION, 0);
        assert_eq!(CRATE_NAME, "talus-server");
    }

    #[test]
    fn real_runconfig_and_chat_template_loading() {
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .parent()
            .unwrap();
        let jinja_path = repo_root.join("serve/chat_template.jinja");
        assert!(jinja_path.exists());

        let raw = format!(
            r#"{{
                "arch": "glm4_moe_lite",
                "host": "127.0.0.1",
                "port": 0,
                "exe": "/tmp/nonexistent-talus",
                "mock": true,
                "cwd": "/tmp",
                "log": "/tmp/talus.log",
                "chat_template": "{}",
                "stop_tokens": ["<|user|>", "<|observation|>"],
                "fit_max_tokens": true,
                "tool_call_recovery": true,
                "anthropic_thinking": "auto",
                "lib_dirs": ["/opt/rocm/lib", "/usr/local/lib"],
                "env": {{"TALUS_GRAPH": "1"}},
                "args": [
                    "--native", "/models/glm.talus",
                    "--max-context", "65536",
                    "--spec", "4",
                    "--reasoning-effort", "low"
                ]
            }}"#,
            jinja_path.display()
        );
        let val = JsonValue::parse(&raw).expect("parse runconfig JSON");
        let cfg = ServerConfig::from_json(&val).expect("ServerConfig::from_json");
        assert_eq!(cfg.model_name, "glm-4.8-flash");
        assert_eq!(cfg.model_path, "/models/glm.talus");
        assert_eq!(cfg.max_context, 65536);
        assert_eq!(cfg.draft_max, 4);
        assert_eq!(cfg.reasoning_effort, "low");
        assert!(cfg.fit_max_tokens);
        assert!(cfg.tool_call_recovery);
        assert!(cfg.anthropic_think_unasked);
        assert_eq!(cfg.stop_tokens, vec!["<|user|>", "<|observation|>"]);
        assert!(cfg
            .engine_env
            .iter()
            .any(|(k, v)| k == "TALUS_GRAPH" && v == "1"));
        assert!(cfg
            .engine_env
            .iter()
            .any(|(k, v)| k == "LD_LIBRARY_PATH" && v.starts_with("/opt/rocm/lib:/usr/local/lib")));
        assert!(!cfg.engine_args.iter().any(|a| a == "--reasoning-effort"));

        assert!(!cfg
            .engine_env
            .iter()
            .any(|(k, _)| k.starts_with("TALUS_PCACHE")));

        // Prompt-cache disk tier keys become engine environment; an explicit "env" entry wins.
        let disk = JsonValue::parse(
            r#"{"model": "m", "prompt_cache_disk": true, "prompt_cache_disk_gib": 48,
                "env": {"TALUS_PCACHE_DISK_GIB": "8"}, "args": ["--native", "/m.gguf"]}"#,
        )
        .unwrap();
        let dc = ServerConfig::from_json(&disk).unwrap();
        let env = |k: &str| {
            dc.engine_env
                .iter()
                .find(|(ek, _)| ek == k)
                .map(|(_, v)| v.clone())
        };
        assert_eq!(env("TALUS_PCACHE_DISK").as_deref(), Some("auto"));
        assert_eq!(env("TALUS_PCACHE_DISK_GIB").as_deref(), Some("8"));
        let dir =
            JsonValue::parse(r#"{"model": "m", "prompt_cache_disk": "/var/cache/talus"}"#).unwrap();
        let dc = ServerConfig::from_json(&dir).unwrap();
        assert!(dc
            .engine_env
            .iter()
            .any(|(k, v)| k == "TALUS_PCACHE_DISK" && v == "/var/cache/talus"));

        let state = ServiceState::from_config(cfg).expect("ServiceState::from_config");
        assert!(state.chat_template.is_some());
        assert_eq!(state.tokenizer.stop_ids().len(), 4);
    }
}
