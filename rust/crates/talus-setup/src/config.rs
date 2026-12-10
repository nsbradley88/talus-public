//! Run configs for talus-server, one per model, from the shipped arguments in docs/MODELS.md.
//!
//! These are "our tuned defaults": the TUI shows them as the defaults and its tuning edits start from them, so they
//! carry the shipped arguments and nothing else (an opt-in such as the 27B's 4-bit prompt math is turned on in the
//! TUI, not here). Files are absolute paths into the install.

use crate::manifest::{Choices, ModelInstall, Role};
use crate::state::SetupState;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

/// Everything a run config points at.
#[derive(Clone, Debug)]
pub struct Ctx {
    /// Where talus-cli and libtalus_kernels.so are.
    pub bin_dir: PathBuf,
    /// The ROCm SDK root.
    pub rocm: PathBuf,
    /// The Talus source: data files not found under `prefix` come from here.
    pub src: PathBuf,
    /// The install prefix (TALUS_HOME): the release tarball / install.sh put the data files and tools there at their
    /// source-tree paths (scripts/release/side-files.txt), so they match the binaries.
    pub prefix: PathBuf,
    /// `<models_dir>/<model-id>`.
    pub model_dir: PathBuf,
    pub log: PathBuf,
    pub host: String,
    pub port: u16,
    pub api_key: Option<String>,
}

impl Ctx {
    pub fn new(
        st: &SetupState,
        paths: &crate::paths::Paths,
        model_id: &str,
        api_key: Option<String>,
    ) -> Ctx {
        Ctx {
            bin_dir: paths.bin(),
            rocm: st
                .rocm_sdk
                .clone()
                .unwrap_or_else(|| PathBuf::from("/opt/rocm")),
            src: st.src.clone(),
            prefix: paths.data.clone(),
            model_dir: st.model_dir(model_id),
            log: paths.engine_log(model_id),
            host: st.host.clone(),
            port: st.port,
            api_key,
        }
    }

    /// A shipped data file or tool (`data/...`, `tools/...`): under the install prefix when it is there, else in
    /// the source clone.
    pub fn side_file(&self, rel: &str) -> PathBuf {
        side_file(&self.prefix, &self.src, rel)
    }

    pub fn lib_dirs(&self) -> Vec<String> {
        [
            self.bin_dir.clone(),
            self.rocm.join("lib"),
            self.rocm.join("lib/rocm_sysdeps/lib"),
            self.rocm.join("lib/llvm/lib"),
        ]
        .iter()
        .map(|p| p.display().to_string())
        .collect()
    }
}

/// `prefix/rel` when it exists (release tarball / install.sh, talus#50), else `src/rel`.
pub fn side_file(prefix: &Path, src: &Path, rel: &str) -> PathBuf {
    let p = prefix.join(rel);
    if p.exists() {
        p
    } else {
        src.join(rel)
    }
}

/// Flash-Next's prepared files, inside its model directory.
pub fn flash_next_pack(model_dir: &Path) -> PathBuf {
    model_dir.join("pack")
}
pub fn flash_next_mtp(model_dir: &Path) -> PathBuf {
    model_dir.join("mtp")
}

fn p(path: PathBuf) -> String {
    path.display().to_string()
}

/// The run config for `m` with these choices (drafters on or off, opt-in drafters).
/// Qwen4's SET: the candidate's speed switches , written with the trained head only.
pub const Q4_SET: [(&str, &str); 6] = [
    ("STRATA_Q4_FOLD", "1"),
    ("STRATA_HC_TOUCH", "1"),
    ("STRATA_DF_PLE", "1"),
    ("STRATA_Q4_KVB", "1"),
    ("STRATA_VERIFY_NOPICK", "1"),
    ("STRATA_VERIFY_EARLY_SAMPLE", "1"),
];

/// Qwen4's cumulative draft-depth gate (STRATA_SPEC_CUM=R,S; include/strata/core/spec_prob.hpp), trained head only.
pub const Q4_SPEC_CUM: (&str, &str) = ("STRATA_SPEC_CUM", "0.20,0.50");

/// Qwen4-35B-A3B prompt sub-switches from pf3500  6c19cc12c), one line each in the written config.
pub const Q4_PF3500: [(&str, &str); 2] =
    [("STRATA_PF_HC_UPMIX2", "1"), ("STRATA_PF_HC_MOEFUSE", "1")];

pub fn run_config(m: &ModelInstall, ch: &Choices, c: &Ctx) -> Value {
    let drafters = ch.drafters;
    let f = |role: Role, i: usize| -> String {
        let spec = m
            .files
            .iter()
            .filter(|f| f.role == role)
            .nth(i)
            .expect("manifest file");
        p(c.model_dir.join(spec.local_name()))
    };
    let main = p(c.model_dir.join(m.main_file().local_name()));
    let mut args: Vec<String> = Vec::new();
    let mut env = serde_json::Map::new();
    let mut a = |xs: &[&str]| args.extend(xs.iter().map(|s| s.to_string()));
    let (stops, sampling, tokenizer): (Vec<&str>, Option<Value>, String) = match m.id {
        "qwen3.8-27b" => {
            a(&["--model", &main]);
            if drafters {
                a(&["--mtp-gguf", &f(Role::Drafter, 0), "--mtp", "5"]);
                a(&[
                    "--spec-draft-vocab",
                    &f(Role::DraftVocab, 0),
                    "--ngram",
                    "24",
                ]);
                a(&["--dflash-gguf", &f(Role::Drafter, 1)]);
            }
            (
                vec!["<|im_end|>"],
                // the sampling every published 27B number was measured with (talus#52)
                Some(json!({"temperature": 0.8, "top_p": 0.95, "top_k": 40, "min_p": 0.05})),
                main.clone(),
            )
        }
        "qwen3.8-flash-next" => {
            let pack = p(flash_next_pack(&c.model_dir));
            a(&["--pack", &pack, "--native", &main]);
            a(&[
                "--expert-profile",
                &p(c.side_file("data/expert-profile.bin")),
            ]);
            a(&[
                "--expert-cache",
                "24576",
                "--resident-budget-gib",
                "55",
                "--prefill",
                "auto:16384",
            ]);
            if drafters {
                a(&["--spec", "5", "--spec-min-p", "0.5"]);
                a(&[
                    "--mtp",
                    &p(flash_next_mtp(&c.model_dir).join("rt")),
                    "--mtp-window",
                    "8192",
                ]);
                a(&[
                    "--mtp-draft-vocab",
                    &p(c.side_file("data/draft_vocab_en.bin")),
                ]);
                // Fewer bytes per draft step, logits unchanged (checked bit for bit).
                a(&["--mtp-q4", "head"]);
            } else {
                // the native pack always decodes in verify windows: the engine refuses to start without --spec T
                // (T >= 2). With no --mtp, no prompt lookup and no long copies every window holds one token: plain
                // decode. TALUS_COPY=0 is part of that: the copy proposer does not depend on --mtp or --suffix-draft and
                // would widen this --spec 2 to 16-row windows (qwen4exp::engine::widen_verify_for_copy).
                a(&["--spec", "2", "--suffix-draft", "0"]);
                env.insert("TALUS_COPY".into(), json!("0"));
            }
            a(&["--max-context", "262144", "--kv", "int8"]);
            // no STRATA_HIPBLASLT_TUNING (talus#50): the kernel library finds the hipBLASLt table for the running
            // hipBLASLt next to itself (bin/hip, installed by install.sh / the release tarball); `talus doctor`
            // reports which one
            for k in [
                "STRATA_PF_FUSED",
                "STRATA_PF_GEMM",
                "STRATA_HC_UPMIX",
                "STRATA_PA_FAST",
                "STRATA_HIP_WMMA",
                "STRATA_SELECT_WMMA",
                "STRATA_HC_Q8",
            ] {
                env.insert(k.into(), json!("1"));
            }
            env.insert("STRATA_PF_SWITCH_MIN_T".into(), json!("0"));
            env.insert("STRATA_PREFILL_STREAM_MIN".into(), json!("128"));
            // measured with no sampling block: the chat cell sent temperature 1.0 / top_p 0.95 and the engine filled
            // top_k 20 / min_p 0 (its own GEN defaults); stated here so talus-server's built-in 0.7 never applies
            (
                vec!["<|im_end|>"],
                Some(json!({"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0})),
                format!("{pack}/tokenizer"),
            )
        }
        // Talus 2.0: Qwen4-35B-A3B, the qwen4exp engine at its own geometry (exe in bin/qwen4/, see below). Same pack
        // layout as Flash-Next; the MTP runtime comes from the GGUF's own MTP block. Every expert in the GPU cache (the
        // verify window needs the profile-filled tier: 10240 experts, 20.15 GB).
        "qwen4-35b-a3b" => {
            // Args in tconf.py `mtp4-sfx` order (the Qwen4 owner's release configuration; RC 01aba4b31).
            let pack = p(flash_next_pack(&c.model_dir));
            a(&["--cpp-engine", "--pack", &pack, "--native", &main]);
            a(&[
                "--expert-profile",
                &p(c.side_file("data/expert-profile-qwen4-35b.bin")),
            ]);
            a(&[
                "--expert-cache",
                "20480",
                "--resident-budget-gib",
                "55",
                "--prefill",
                "auto:16384",
                // 256K: the largest window that validated (measured on the laptop)
                "--max-context",
                "262144",
            ]);
            // Decode config by what prep built in <model>/mtp/rt (one directory):
            // - trained round-2 head present (HEAD marker, sha256 verified): the release configuration = the Qwen4 owner's
            //   relconf.py on tconf.py `mtp4-sfx`, in order: --spec 4 --mtp <rt> --mtp-window 8192 --mtp-draft-vocab
            //   <dv-encode-51068> --suffix-draft 3 --mtp-q4 head --spec-min-p 0.6, + the six speed switches;
            // - untrained head (the trained file not published / not found): Fu3, the measured best fallback (
            //   measured on the laptop, arm Fu3): the same args without
            //   --spec-min-p and with --spec 3, the same env. chat3s/code/edit 85.3 / 94.4 / 133.0 vs F2 93.6 / 103.9 /
            //   136.9; greedy identical. STRATA_SPEC_PROB_GATE=top is in Fu3's env as measured; it only chooses what
            //   --spec-min-p tests, so without min-p it is inert.
            // STRATA_MTP_EXPERTS=native only when prep built experts.native.* (the engine hard-errors without them).
            let rt = flash_next_mtp(&c.model_dir).join("rt");
            let head = crate::prepare::qwen4_head_state(&rt);
            // The default (operator 2026-12-08 "Ship as default"): with the verified DFlash2 drafter in <model>/dflash2
            // the decode configuration is "DsV" (desktop, vs this MTP config: code 128.9 / 110.7, edit
            // 172.3 / 153.6, gold 111.2 / 104.0, chat3s 104.3 / 102.4; greedy identical): the DFlash2 block (spec 8,
            // its own min-p 0.5 gate) + prompt lookup + the draft head over the same dv-encode-51068 subset. Without it:
            // the MTP configuration below, unchanged. The MTP drafter stays selectable (setup choice q4_mtp).
            let dflash2 =
                drafters && !ch.q4_mtp && crate::prepare::qwen4_dflash2_ready(&c.model_dir);
            if dflash2 {
                a(&["--suffix-draft", "3"]);
                env.insert(
                    "STRATA_Q4_DFLASH".into(),
                    json!(p(crate::prepare::qwen4_dflash2_dir(&c.model_dir))),
                );
                env.insert(
                    "TALUS_Q4_DFLASH_DV".into(),
                    json!(p(c.side_file("data/dv-encode-51068.bin"))),
                );
            } else if drafters {
                a(&["--spec", if head.trained { "4" } else { "3" }]);
                a(&["--mtp", &p(rt.clone()), "--mtp-window", "8192"]);
                a(&[
                    "--mtp-draft-vocab",
                    &p(c.side_file("data/dv-encode-51068.bin")),
                ]);
                a(&["--suffix-draft", "3", "--mtp-q4", "head"]);
                if head.trained {
                    a(&["--spec-min-p", "0.6"]);
                }
            } else {
                // as Flash-Next: the native pack decodes in verify windows; plain decode is --spec 2 with no drafts
                a(&["--spec", "2", "--suffix-draft", "0"]);
                env.insert("TALUS_COPY".into(), json!("0"));
            }
            // Env = relconf.py's speed switches. The numerics (C3 prompt path, PLE_BATCH_EXACT, HC_Q8) are in-code
            // Qwen4 defaults since RC 79ee1e092 (no-env == full env, 200/200 bitwise) and are not written; the `prefill`
            // option's reference choice sets STRATA_Q4_PREFILL_REFERENCE=1. STRATA_HIPBLASLT_TUNING stays unset: the
            // tables ship in bin/qwen4/hip, where the library finds them (talus#50).
            env.insert("TALUS_FN_CPP".into(), json!("1"));
            let mut sw = vec![
                ("STRATA_ROUTE_WINDOW", "1"),
                ("STRATA_SPEC_PROB_DT", "0.3"),
                ("STRATA_DF_BRANCH", "1"),
                ("STRATA_SPEC_COST_FIXED", "0.155"),
                // every request on fresh draft statistics (laptop check: =2 identity
                // 18/18 seeded + greedy == plain; isomix edit +4.8 %, code +0.7 %, chat3s +0.2 %, gold -0.2 %)
                ("STRATA_SPEC_SEED_ISOLATE", "2"),
            ];
            if drafters && !dflash2 && head.native {
                sw.push(("STRATA_MTP_EXPERTS", "native"));
            }
            if drafters {
                sw.push(("STRATA_SPEC_PROB_GATE", "top"));
            }
            // SET (judged on the desktop, release config with isolation =2, candidate
            // 3f554d0b0): the verify-window fusions and fold. Identity exact; chat3s 99.13 / 99.49.
            // The untrained-head fallback (Fu3) too since its own test passed ("fallback only if its own
            // test passes"; laptop check, isolation =2: identity exact in both pairs, gold 6/6, code 6/6,
            // edit 3/3, seeded chat 18/18; every panel +1.5-2.3 %). Drafters-off stays as measured until its own pair.
            if drafters {
                sw.extend(Q4_SET);
            }
            // cumulative draft-depth rule (sampled requests with --spec-min-p, so the trained head only;
            // shipped in 2.0 at 0.20 / 0.50). The value may change.
            if drafters && !dflash2 && head.trained {
                sw.push(Q4_SPEC_CUM);
            }
            // pf3500 exact L2' prompt sub-switches (lead 2026-12-08 recommendation, merge13; operator asked)
            sw.extend(Q4_PF3500);
            for (k, v) in sw {
                env.insert(k.into(), json!(v));
            }
            (
                vec!["<|im_end|>"],
                Some(json!({"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0})),
                format!("{pack}/tokenizer"),
            )
        }
        "glm-5.3-flash" => {
            a(&["--model", &main, "--ctx", "65536"]);
            // the MTP (NextN) layer is part of the GLM weights and on by default: the drafters off must say so, leaving
            // out only the draft vocabulary keeps the MTP drafting from its full head
            if drafters {
                a(&["--draft-vocab", &f(Role::DraftVocab, 0)]);
            } else {
                a(&["--no-mtp"]);
            }
            (
                vec!["<|user|>", "<|observation|>", "<|endoftext|>"],
                Some(json!({"temperature": 0.8, "top_p": 0.95, "top_k": 40, "min_p": 0.05})),
                main.clone(),
            )
        }
        "mimo-v2.6-flash" => {
            a(&[
                "--model",
                &main,
                "--max-context",
                "262144",
                "--ubatch",
                "2048",
            ]);
            if drafters {
                a(&["--dflash-gguf", &f(Role::Drafter, 0), "--spec", "4"]);
                a(&["--spec-draft-vocab", &f(Role::DraftVocab, 0)]);
            } else {
                a(&["--no-mtp"]);
            }
            (
                vec!["<|im_end|>", "<|endoftext|>"],
                Some(json!({"temperature": 1.0, "top_p": 1.0, "top_k": 20, "min_p": 0.0})),
                main.clone(),
            )
        }
        "laguna-s-2.1" => {
            a(&[
                "--model",
                &main,
                "--max-context",
                "262144",
                "--ubatch",
                "2048",
            ]);
            a(&[
                "--eos-ids",
                "2,24",
                "--spec",
                "7",
                "--sparse",
                "1024,16384,128,1024,16",
            ]);
            // the DFlash drafter is on with the drafters (talus#53, v0.1.2); prompt lookup drafts either way
            if drafters {
                a(&["--dflash-gguf", &f(Role::Drafter, 0)]);
            }
            (
                vec!["\u{3008}|EOS|\u{3009}", "</assistant>"],
                Some(json!({"temperature": 1.0, "top_p": 1.0, "top_k": 20, "min_p": 0.0})),
                main.clone(),
            )
        }
        "deepseek-v4.1-flash" => {
            // Talus 2.0 (P*): the edit profile; the DSpark pack (drafters) is found next to the model, without it the
            // engine drafts by prompt lookup only. Staged expert placement with the automatic cut (the profiles' verify
            // needs it; --xstore-auto is the low-memory fallback without drafting).
            a(&[
                "--model",
                &main,
                "--max-context",
                "65536",
                "--ds-profile",
                "edit",
            ]);
            if !drafters {
                env.insert("TALUS_DS_DSPARK".into(), json!("0"));
            }
            (
                vec!["<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>"],
                // greedy: the P* numbers and gates are greedy (prompt lookup and DSpark verify run at temperature 0)
                Some(json!({"temperature": 0.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0})),
                main.clone(),
            )
        }
        other => panic!("no run config recipe for {other}"),
    };
    let mut v = serde_json::Map::new();
    // Talus 2.0: a model with its own compiled geometry runs the talus-cli + kernel library pair in bin/<dir>/
    let engine_bin = match crate::manifest::geometry_dir(m.id) {
        Some(d) => c.bin_dir.join(d),
        None => c.bin_dir.clone(),
    };
    v.insert("exe".into(), json!(p(engine_bin.join("talus-cli"))));
    v.insert("args".into(), json!(args));
    v.insert("env".into(), Value::Object(env));
    v.insert("cwd".into(), json!(p(c.bin_dir.clone())));
    v.insert("tokenizer".into(), json!(tokenizer));
    // Talus 2.0: image input through the native HIP encoder (talus-server `vision` block; it adds --vision/--mmproj)
    if ch.vision {
        if let Some(mm) = m.file(Role::Vision) {
            v.insert(
                "vision".into(),
                json!({"mmproj": p(c.model_dir.join(mm.local_name()))}),
            );
        }
    }
    // Qwen4: mixed batching ships experimental and off (operator 2026-12-08); written so the switch is visible
    if m.id == "qwen4-35b-a3b" {
        v.insert("experimental_batch".into(), json!(false));
    }
    v.insert("model_name".into(), json!(m.id));
    v.insert("stop_tokens".into(), json!(stops));
    v.insert("log".into(), json!(p(c.log.clone())));
    let mut libs = c.lib_dirs();
    libs[0] = engine_bin.display().to_string(); // the engine's own kernel library first (bin/ or bin/<geometry>/)
    v.insert("lib_dirs".into(), json!(libs));
    v.insert("host".into(), json!(c.host));
    v.insert("port".into(), json!(c.port));
    if let Some(k) = &c.api_key {
        v.insert("api_key".into(), json!(k));
    }
    if let Some(s) = sampling {
        v.insert("sampling".into(), s);
    }
    Value::Object(v)
}

/// The run config `talus setup` writes for installed model `id` with the current setup (None: not a known model).
pub fn expected_text(paths: &crate::paths::Paths, st: &SetupState, id: &str) -> Option<String> {
    let m = crate::manifest::get(id)?;
    let c = st.models.get(id).copied().unwrap_or_default();
    let lan = st.host != "127.0.0.1" && st.host != "localhost";
    let key = if lan {
        std::fs::read_to_string(paths.api_key())
            .ok()
            .map(|k| k.trim().to_string())
            .filter(|k| !k.is_empty())
    } else {
        None
    };
    let ctx = Ctx::new(st, paths, id, key);
    Some(to_text(&run_config(m, &c, &ctx)))
}

pub fn to_text(v: &Value) -> String {
    serde_json::to_string_pretty(v).expect("json") + "\n"
}

/// Files a run config names that must exist before the server can start it: the executable, the model files, the
/// drafters, the tokenizer. Returns (what, path).
pub fn referenced_files(v: &Value) -> Vec<(String, PathBuf)> {
    let mut out = Vec::new();
    if let Some(e) = v.get("exe").and_then(Value::as_str) {
        out.push(("engine".to_string(), PathBuf::from(e)));
    }
    if let Some(args) = v.get("args").and_then(Value::as_array) {
        let a: Vec<&str> = args.iter().filter_map(Value::as_str).collect();
        for w in a.windows(2) {
            let what = match w[0] {
                "--model" | "--native" => "model",
                "--pack" => "pack",
                "--mtp-gguf" | "--dflash-gguf" | "--mtp" => "drafter",
                "--spec-draft-vocab" | "--draft-vocab" | "--mtp-draft-vocab" => "draft vocabulary",
                "--expert-profile" => "expert profile",
                _ => continue,
            };
            // `--mtp 5` is a count for the 27B, a directory for Flash-Next
            if w[1].starts_with('/') {
                out.push((what.to_string(), PathBuf::from(w[1])));
            }
        }
    }
    if let Some(t) = v.get("tokenizer").and_then(Value::as_str) {
        out.push(("tokenizer".to_string(), PathBuf::from(t)));
    }
    if let Some(mm) = v
        .get("vision")
        .and_then(|x| x.get("mmproj"))
        .and_then(Value::as_str)
    {
        out.push(("vision projector".to_string(), PathBuf::from(mm)));
    }
    out
}

/// What is wrong with a run config on disk (empty = fine).
pub fn validate(text: &str, expect_model: &str) -> Vec<String> {
    let v: Value = match serde_json::from_str(text) {
        Ok(v) => v,
        Err(e) => return vec![format!("not valid JSON: {e}")],
    };
    let mut bad = Vec::new();
    if !v.get("args").map(Value::is_array).unwrap_or(false) {
        bad.push("no \"args\" list".to_string());
    }
    match v.get("model_name").and_then(Value::as_str) {
        Some(n) if n == expect_model => {}
        Some(n) => bad.push(format!("model_name is {n}, expected {expect_model}")),
        None => bad.push("no model_name".to_string()),
    }
    for (what, path) in referenced_files(&v) {
        if !path.exists() {
            bad.push(format!("{what} missing: {}", path.display()));
        }
    }
    bad.extend(native_pack_problems(&v));
    bad
}

/// A Flash-Next native pack (`--native`) starts only with `--spec T` (T >= 2) and `--prefill CHUNK`
/// (src/program/generate.cpp); a config without them makes the engine exit before READY.
fn native_pack_problems(v: &Value) -> Vec<String> {
    let args: Vec<&str> = v
        .get("args")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    if !args.contains(&"--native") {
        return Vec::new();
    }
    let val = |k: &str| args.windows(2).find(|w| w[0] == k).map(|w| w[1]);
    // Qwen4-35B-A3B on the C++ engine with the DFlash2 drafter: the engine sets the verify window itself (8) when
    // STRATA_Q4_DFLASH / TALUS_Q4_DFLASH names the drafter (src/program/generate.cpp), so its config carries no --spec
    let env_set = |k: &str| {
        v.get("env")
            .and_then(|e| e.get(k))
            .and_then(Value::as_str)
            .is_some_and(|s| !s.is_empty())
    };
    let q4_dflash2 = args.contains(&"--cpp-engine")
        && (env_set("STRATA_Q4_DFLASH") || env_set("TALUS_Q4_DFLASH"));
    let mut bad = Vec::new();
    if !q4_dflash2
        && !val("--spec")
            .and_then(|s| s.parse::<i64>().ok())
            .is_some_and(|t| t >= 2)
    {
        bad.push(
            "a native pack needs --spec T (T >= 2); the engine will not start without it"
                .to_string(),
        );
    }
    if val("--prefill").is_none() {
        bad.push(
            "a native pack needs --prefill CHUNK; the engine will not start without it".to_string(),
        );
    }
    bad
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifest;

    /// `--mtp-q4 head` builds the 4-bit draft head at load from the main GGUF's head rows (pinned in the manifest)
    /// over the token subset in data/draft_vocab_en.bin. That subset is pinned here: it is the file the head's
    /// evidence  #3, the desktop: 9,370 logits rows bitwise, greedy 9/9) ran with.
    #[test]
    fn flash_next_q4_draft_head_inputs_are_pinned() {
        let dv = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../data/draft_vocab_en.bin");
        assert_eq!(
            crate::download::sha256_file(&dv, None).unwrap(),
            "369151522226a5edaa5f12cfd1e2ae7db8f4fbdbd222f3dcf327dced9597fb25"
        );
    }

    const ON: Choices = Choices {
        drafters: true,
        w4i: false,
        w4i_fast: false,
        opt_drafter: false,
        vision: false,
        q4_mtp: false,
    };
    const OFF: Choices = Choices {
        drafters: false,
        ..ON
    };

    fn ctx() -> Ctx {
        Ctx {
            bin_dir: "/t/bin".into(),
            rocm: "/t/rocm".into(),
            src: "/t/src".into(),
            prefix: "/t/share".into(),
            model_dir: "/m/x".into(),
            log: "/t/log".into(),
            host: "127.0.0.1".into(),
            port: 8000,
            api_key: None,
        }
    }

    fn args(v: &Value) -> Vec<String> {
        v["args"]
            .as_array()
            .unwrap()
            .iter()
            .map(|a| a.as_str().unwrap().to_string())
            .collect()
    }

    #[test]
    fn qwen4_dflash2_dsv_config_and_fallback() {
        // a verified DFlash2 directory (marker + pinned sizes; sparse files) gives DsV;
        // without the marker the MTP release configuration is unchanged
        let m = manifest::get("qwen4-35b-a3b").unwrap();
        let home = crate::testutil::tempdir("q4dfl2");
        let rt = home.join("mtp/rt");
        std::fs::create_dir_all(&rt).unwrap();
        for f in ["experts.native.txt", "experts.native.bin"] {
            std::fs::write(rt.join(f), "x").unwrap();
        }
        std::fs::write(
            rt.join("HEAD"),
            format!("head {}\n", crate::prepare::QWEN4_DRAFT_HEAD_SHA256),
        )
        .unwrap();
        let mut c = ctx();
        c.model_dir = home.clone();
        let mtp = run_config(m, &ON, &c);
        let d = crate::prepare::qwen4_dflash2_dir(&home);
        std::fs::create_dir_all(&d).unwrap();
        for (n, sz, _) in crate::prepare::QWEN4_DFLASH2_FILES {
            std::fs::File::create(d.join(n))
                .unwrap()
                .set_len(sz)
                .unwrap();
        }
        // sizes alone are not enough: the marker must name the pinned weights
        assert_eq!(run_config(m, &ON, &c), mtp);
        std::fs::write(
            d.join("DFLASH2"),
            format!("dflash2 {}\n", crate::prepare::QWEN4_DFLASH2_FILES[0].2),
        )
        .unwrap();
        let v = run_config(m, &ON, &c);
        let j = args(&v).join(" ");
        assert!(j.ends_with("--max-context 262144 --suffix-draft 3"), "{j}");
        // the DFlash2 config has no --spec (the engine sets the window itself): doctor must not call it broken
        assert!(
            native_pack_problems(&v).is_empty(),
            "{:?}",
            native_pack_problems(&v)
        );
        for gone in [
            "--spec ",
            "--mtp ",
            "--mtp-window",
            "--mtp-draft-vocab",
            "--mtp-q4",
            "--spec-min-p",
        ] {
            assert!(!j.contains(gone), "{gone} in {j}");
        }
        let env = v["env"].as_object().unwrap();
        assert!(env.get("STRATA_SPEC_CUM").is_none() && env.get("STRATA_MTP_EXPERTS").is_none());
        assert!(env["STRATA_Q4_DFLASH"]
            .as_str()
            .unwrap()
            .ends_with("/dflash2"));
        assert!(env["TALUS_Q4_DFLASH_DV"]
            .as_str()
            .unwrap()
            .ends_with("data/dv-encode-51068.bin"));
        // the rest of the env is the MTP release env's
        let menv = mtp["env"].as_object().unwrap();
        for (k, val) in menv {
            if k != "STRATA_SPEC_CUM" && k != "STRATA_MTP_EXPERTS" {
                assert_eq!(env.get(k), Some(val), "{k}");
            }
        }
        assert_eq!(env.len(), menv.len()); // two removed, two added
                                           // drafters off: DFlash2 is never used
        let off = run_config(m, &OFF, &c);
        assert!(off["env"].get("STRATA_Q4_DFLASH").is_none());
        // MTP selected (q4_mtp): the MTP release configuration, the drafter directory ignored, and the DFlash2 drafter
        // not downloaded (DsV selected: its three files are)
        assert_eq!(run_config(m, &Choices { q4_mtp: true, ..ON }, &c), mtp);
        let dfl = |ch: &Choices| {
            m.selected_files(ch)
                .iter()
                .filter(|f| f.repo == crate::manifest::QWEN4_DFLASH2_REPO)
                .count()
        };
        assert_eq!(dfl(&ON), 3);
        assert_eq!(dfl(&Choices { q4_mtp: true, ..ON }), 0);
        assert_eq!(dfl(&OFF), 0);
        // every Qwen4 config: the pf3500 lines and batching off; the env lines are not written for other models
        for x in [&v, &mtp, &off] {
            for (k, val) in Q4_PF3500 {
                assert_eq!(x["env"][k], json!(val), "{k}");
            }
            assert_eq!(x["experimental_batch"], json!(false));
        }
        for o in manifest::MODELS.iter().filter(|o| o.id != "qwen4-35b-a3b") {
            let ov = run_config(o, &ON, &ctx());
            assert!(ov.get("experimental_batch").is_none(), "{}", o.id);
            for (k, _) in Q4_PF3500 {
                assert!(ov["env"].get(k).is_none(), "{} {k}", o.id);
            }
        }
    }

    #[test]
    fn qwen4_release_config_and_reference_switch() {
        let m = manifest::get("qwen4-35b-a3b").unwrap();
        // a model dir whose mtp/rt holds the native experts and the verified trained head (HEAD marker)
        let home = crate::testutil::tempdir("q4cfg");
        let rt = home.join("mtp/rt");
        std::fs::create_dir_all(&rt).unwrap();
        for f in ["experts.native.txt", "experts.native.bin"] {
            std::fs::write(rt.join(f), "x").unwrap();
        }
        std::fs::write(
            rt.join("HEAD"),
            format!("head {}\n", crate::prepare::QWEN4_DRAFT_HEAD_SHA256),
        )
        .unwrap();
        let mut c = ctx();
        c.model_dir = home.clone();
        let v = run_config(m, &ON, &c);
        let mut a: Vec<String> = v["args"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_str().unwrap().to_string())
            .collect();
        let mut env: Vec<(String, String)> = v["env"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, v)| (k.clone(), v.as_str().unwrap().to_string()))
            .collect();
        let j = a.join(" ");
        assert!(j.contains("--spec 4 --mtp "), "{j}");
        assert!(
            j.ends_with("--suffix-draft 3 --mtp-q4 head --spec-min-p 0.6"),
            "{j}"
        );
        assert!(
            j.contains("/mtp/rt --mtp-window 8192 --mtp-draft-vocab "),
            "{j}"
        );
        for k in [
            "STRATA_PF_FUSED",
            "STRATA_PLE_BATCH_EXACT",
            "STRATA_HC_Q8",
            "STRATA_Q4P_TILE_ATTN",
        ] {
            assert!(!env.iter().any(|(e, _)| e == k), "{k} must not be set");
        }
        for (k, val) in [
            ("STRATA_MTP_EXPERTS", "native"),
            ("STRATA_SPEC_COST_FIXED", "0.155"),
            ("STRATA_SPEC_PROB_GATE", "top"),
            ("STRATA_SPEC_SEED_ISOLATE", "2"),
        ]
        .into_iter()
        .chain(Q4_SET)
        .chain([Q4_SPEC_CUM])
        {
            assert!(env.iter().any(|(e, x)| e == k && x == val), "{k}");
        }
        let mut sel = talus_presets::Selection::new();
        sel.insert("prefill".into(), "reference".into());
        let edits = m.spec().edits(&sel).unwrap();
        talus_presets::apply_edits(&mut a, &mut env, &edits);
        assert!(env
            .iter()
            .any(|(k, v)| k == "STRATA_Q4_PREFILL_REFERENCE" && v == "1"));
        // untrained head (no HEAD marker): exactly Fu3 (optb.sh), checked in qwen4_untrained_head_is_fu3
        std::fs::remove_file(rt.join("HEAD")).unwrap();
        // no native experts built: never MTP_EXPERTS=native
        std::fs::remove_file(rt.join("experts.native.txt")).unwrap();
        let v = run_config(m, &ON, &c);
        assert!(v["env"].get("STRATA_MTP_EXPERTS").is_none());
        // drafters off: none of SET (unchanged until its own pair is measured)
        let off = run_config(m, &OFF, &c);
        for (k, _) in Q4_SET {
            assert!(
                off["env"].get(k).is_none(),
                "{k} must not be set with drafters off"
            );
        }
    }

    /// Without the trained head, setup writes the measured fallback Fu3 (measured on the laptop):
    /// the `Fu3` arm, i.e. tconf.py mtp3-sfx with the dv51 vocabulary and
    /// --mtp-q4 head, no --spec-min-p, and the release env $ER (diagnostic DECODE_TIMING aside). With it, F2.
    #[test]
    fn qwen4_untrained_head_is_fu3() {
        let m = manifest::get("qwen4-35b-a3b").unwrap();
        let home = crate::testutil::tempdir("q4fu3");
        let rt = home.join("mtp/rt");
        std::fs::create_dir_all(&rt).unwrap();
        for f in ["experts.native.txt", "experts.native.bin"] {
            std::fs::write(rt.join(f), "x").unwrap();
        }
        let mut c = ctx();
        c.model_dir = home.clone();
        let decode = |v: &Value| -> (String, Vec<(String, String)>) {
            let a: Vec<&str> = v["args"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_str().unwrap())
                .collect();
            let i = a.iter().position(|x| *x == "--spec").unwrap();
            let mut env: Vec<(String, String)> = v["env"]
                .as_object()
                .unwrap()
                .iter()
                .map(|(k, v)| (k.clone(), v.as_str().unwrap().to_string()))
                .collect();
            env.sort();
            (a[i..].join(" "), env)
        };
        let rts = p(rt.clone());
        let dv = p(c.side_file("data/dv-encode-51068.bin"));
        let want_env = |trained: bool| {
            let mut e: Vec<(String, String)> = [
                ("STRATA_DF_BRANCH", "1"),
                ("STRATA_MTP_EXPERTS", "native"),
                ("STRATA_ROUTE_WINDOW", "1"),
                ("STRATA_SPEC_COST_FIXED", "0.155"),
                ("STRATA_SPEC_PROB_DT", "0.3"),
                ("STRATA_SPEC_PROB_GATE", "top"),
                ("STRATA_SPEC_SEED_ISOLATE", "2"),
                ("TALUS_FN_CPP", "1"),
            ]
            .iter()
            .chain(Q4_SET.iter())
            .chain(Q4_PF3500.iter())
            .chain(if trained {
                std::slice::from_ref(&Q4_SPEC_CUM)
            } else {
                &[]
            })
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
            e.sort();
            e
        };
        // Fu3: untrained head
        let (args, env) = decode(&run_config(m, &ON, &c));
        assert_eq!(
            args,
            format!(
                "--spec 3 --mtp {rts} --mtp-window 8192 --mtp-draft-vocab {dv} --suffix-draft 3 --mtp-q4 head"
            )
        );
        assert_eq!(env, want_env(false));
        // F2: verified trained head (HEAD marker)
        std::fs::write(
            rt.join("HEAD"),
            format!("head {}\n", crate::prepare::QWEN4_DRAFT_HEAD_SHA256),
        )
        .unwrap();
        let (args, env) = decode(&run_config(m, &ON, &c));
        assert_eq!(
            args,
            format!(
                "--spec 4 --mtp {rts} --mtp-window 8192 --mtp-draft-vocab {dv} --suffix-draft 3 --mtp-q4 head --spec-min-p 0.6"
            )
        );
        assert_eq!(env, want_env(true));
    }

    #[test]
    fn qwen4_runs_its_own_geometry_build() {
        let c = ctx();
        let q = run_config(manifest::get("qwen4-35b-a3b").unwrap(), &ON, &c);
        assert_eq!(q["exe"], json!("/t/bin/qwen4/talus-cli"));
        assert_eq!(q["lib_dirs"][0], json!("/t/bin/qwen4"));
        let f = run_config(manifest::get("qwen3.8-flash-next").unwrap(), &ON, &c);
        assert_eq!(f["exe"], json!("/t/bin/talus-cli"));
        assert_eq!(f["lib_dirs"][0], json!("/t/bin"));
    }

    #[test]
    fn shipped_arguments_per_model() {
        let c = ctx();
        let q = run_config(manifest::get("qwen3.8-27b").unwrap(), &ON, &c);
        assert_eq!(
            args(&q).join(" "),
            "--model /m/x/Qwen3.8-27B-UD-IQ4_XS.gguf \
             --mtp-gguf /m/x/mtp-Qwen3.8-27B-Q4_0.gguf --mtp 5 \
             --spec-draft-vocab /m/x/qwen-dv-65536.bin --ngram 24 \
             --dflash-gguf /m/x/Qwen3.8-27B-DFlash2-Q4_K_M.gguf"
        );
        assert_eq!(q["env"], json!({}), "no opt-ins in the tuned defaults");
        assert_eq!(q["exe"], json!("/t/bin/talus-cli"));
        assert_eq!(q["tokenizer"], json!("/m/x/Qwen3.8-27B-UD-IQ4_XS.gguf"));
        assert_eq!(
            q["lib_dirs"],
            json!([
                "/t/bin",
                "/t/rocm/lib",
                "/t/rocm/lib/rocm_sysdeps/lib",
                "/t/rocm/lib/llvm/lib"
            ])
        );
        let q0 = run_config(manifest::get("qwen3.8-27b").unwrap(), &OFF, &c);
        assert_eq!(
            args(&q0).join(" "),
            "--model /m/x/Qwen3.8-27B-UD-IQ4_XS.gguf"
        );

        let g = run_config(manifest::get("glm-5.3-flash").unwrap(), &ON, &c);
        assert_eq!(
            args(&g).join(" "),
            "--model /m/x/GLM-5.3-Flash-a4e3s-00001-of-00004.gguf --ctx 65536 --draft-vocab /m/x/glm-dv-65536.bin"
        );
        let mi = run_config(manifest::get("mimo-v2.6-flash").unwrap(), &ON, &c);
        assert_eq!(
            args(&mi).join(" "),
            "--model /m/x/MiMo-V2.6-Flash-a4-x-00001-of-00003.gguf --max-context 262144 --ubatch 2048 \
             --dflash-gguf /m/x/dflash-MiMo-V2.6-Flash-MOPD-Q8_0.gguf --spec 4 --spec-draft-vocab /m/x/mimo-dv-65536.bin"
        );
        let la = run_config(manifest::get("laguna-s-2.1").unwrap(), &ON, &c);
        assert_eq!(
            args(&la).join(" "),
            "--model /m/x/Laguna-S-2.1-Q4-lean-00001-of-00003.gguf --max-context 262144 --ubatch 2048 \
             --eos-ids 2,24 --spec 7 --sparse 1024,16384,128,1024,16 --dflash-gguf /m/x/laguna-s-2.1-dflash-Q8_0.gguf"
        );
        assert_eq!(la["stop_tokens"], json!(["〈|EOS|〉", "</assistant>"]));
        // drafters off: no DFlash drafter, prompt lookup only
        let la0 = run_config(manifest::get("laguna-s-2.1").unwrap(), &OFF, &c);
        assert!(!args(&la0).iter().any(|a| a == "--dflash-gguf"));
        let fx = run_config(manifest::get("qwen3.8-flash-next").unwrap(), &ON, &c);
        let fa = args(&fx).join(" ");
        assert!(fa.starts_with(
            "--pack /m/x/pack --native /m/x/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf"
        ));
        assert!(fa.contains(
            "--mtp /m/x/mtp/rt --mtp-window 8192 --mtp-draft-vocab /t/src/data/draft_vocab_en.bin --mtp-q4 head"
        ));
        assert!(fa.ends_with("--max-context 262144 --kv int8"));
        assert_eq!(fx["env"]["STRATA_PF_FUSED"], json!("1"));
        // talus#50: the library finds the hipBLASLt table itself; no source-tree path in the config
        assert!(fx["env"].get("STRATA_HIPBLASLT_TUNING").is_none());
        assert_eq!(fx["tokenizer"], json!("/m/x/pack/tokenizer"));
        assert!(native_pack_problems(&fx).is_empty());
    }

    /// GLM's MTP layer is in the main weights and on unless --no-mtp says otherwise.
    #[test]
    fn glm_drafters_off_means_no_mtp() {
        let c = ctx();
        let m = manifest::get("glm-5.3-flash").unwrap();
        let off = args(&run_config(m, &OFF, &c));
        assert!(off.iter().any(|x| x == "--no-mtp"), "{off:?}");
        assert!(!off.iter().any(|x| x == "--draft-vocab"), "{off:?}");
        let on = args(&run_config(m, &ON, &c));
        assert!(!on.iter().any(|x| x == "--no-mtp"), "{on:?}");
        assert!(on.iter().any(|x| x == "--draft-vocab"), "{on:?}");
    }

    /// Flash-Next with the drafters off: no MTP and no prompt lookup, but still --spec (T >= 2) and --prefill, or
    /// the native-pack engine exits before READY (LEDGER 2026-11-02, stream).
    #[test]
    fn flash_next_vision_block_by_default() {
        // Talus 2.0 (GH #3): the default choices give Flash-Next a `vision` block naming the pinned projector; it is the
        // only model with one, it can be turned off, and `referenced_files` (doctor) checks the file
        let c = ctx();
        let on = Choices { vision: true, ..ON };
        let fx = run_config(manifest::get("qwen3.8-flash-next").unwrap(), &on, &c);
        assert_eq!(fx["vision"], json!({"mmproj": "/m/x/mmproj-BF16.gguf"}));
        assert!(referenced_files(&fx)
            .iter()
            .any(|(w, p)| w == "vision projector" && p == Path::new("/m/x/mmproj-BF16.gguf")));
        // the vision block leaves the engine args alone (talus-server adds --vision / --mmproj itself)
        let fx_off = run_config(manifest::get("qwen3.8-flash-next").unwrap(), &ON, &c);
        assert!(fx_off.get("vision").is_none());
        assert_eq!(args(&fx), args(&fx_off));
        let d = Choices::default();
        assert!(d.vision);
        for id in ["glm-5.3-flash", "mimo-v2.6-flash", "laguna-s-2.1"] {
            let v = run_config(manifest::get(id).unwrap(), &d, &c);
            assert!(v.get("vision").is_none(), "{id} has no vision in 2.0");
        }
        // the 27B: the same block, its own projector (engine args unchanged: talus-server adds the vision flags)
        let q = run_config(manifest::get("qwen3.8-27b").unwrap(), &d, &c);
        assert_eq!(q["vision"], json!({"mmproj": "/m/x/mmproj-BF16.gguf"}));
        let q_off = run_config(
            manifest::get("qwen3.8-27b").unwrap(),
            &Choices { vision: false, ..d },
            &c,
        );
        assert_eq!(args(&q), args(&q_off));
        let fd = run_config(manifest::get("qwen3.8-flash-next").unwrap(), &d, &c);
        assert_eq!(fd["vision"]["mmproj"], json!("/m/x/mmproj-BF16.gguf"));
        // Qwen4-35B-A3B: the same block with its own projector; the engine args are unchanged (talus-server adds
        // --vision / --mmproj), and with vision off there is no block
        let q4 = run_config(manifest::get("qwen4-35b-a3b").unwrap(), &d, &c);
        assert_eq!(q4["vision"], json!({"mmproj": "/m/x/mmproj-BF16.gguf"}));
        let q4_off = run_config(
            manifest::get("qwen4-35b-a3b").unwrap(),
            &Choices { vision: false, ..d },
            &c,
        );
        assert!(q4_off.get("vision").is_none());
        assert_eq!(args(&q4), args(&q4_off));
    }

    #[test]
    fn native_pack_spec_rule_still_applies_where_the_engine_needs_it() {
        // a Flash-Next native pack without --spec: the engine exits before READY, so this stays a problem
        let fx = json!({"args": ["--pack", "/m/pack", "--native", "/m/a.gguf", "--prefill", "auto:2048"], "env": {}});
        assert_eq!(native_pack_problems(&fx).len(), 1);
        // the C++ engine without the DFlash2 drafter and without --spec: the same
        let q = json!({"args": ["--cpp-engine", "--pack", "/m/pack", "--native", "/m/a.gguf", "--prefill", "auto:16384"],
                       "env": {"STRATA_Q4_DFLASH": ""}});
        assert_eq!(native_pack_problems(&q).len(), 1);
        // with the drafter named, no --spec is needed
        let q2 = json!({"args": ["--cpp-engine", "--pack", "/m/pack", "--native", "/m/a.gguf", "--prefill", "auto:16384"],
                        "env": {"STRATA_Q4_DFLASH": "/m/dflash2"}});
        assert!(native_pack_problems(&q2).is_empty());
        // --prefill is still required either way
        let q3 = json!({"args": ["--cpp-engine", "--pack", "/m/pack", "--native", "/m/a.gguf"], "env": {"STRATA_Q4_DFLASH": "/m/dflash2"}});
        assert_eq!(native_pack_problems(&q3).len(), 1);
    }

    #[test]
    fn flash_next_drafters_off_still_starts() {
        let c = ctx();
        let fx0 = run_config(manifest::get("qwen3.8-flash-next").unwrap(), &OFF, &c);
        let a = args(&fx0);
        let val = |k: &str| a.windows(2).find(|w| w[0] == k).map(|w| w[1].clone());
        assert!(val("--spec").unwrap().parse::<i64>().unwrap() >= 2);
        assert_eq!(val("--suffix-draft").as_deref(), Some("0"));
        assert!(val("--prefill").is_some());
        assert!(val("--native").is_some());
        for k in ["--mtp", "--mtp-window", "--mtp-draft-vocab", "--spec-min-p"] {
            assert!(!a.iter().any(|x| x == k), "{k} with the drafters off");
        }
        assert!(native_pack_problems(&fx0).is_empty());
        // plain decode: TALUS_COPY=0, or the copy proposer widens --spec 2 to 16-row windows; only with the drafters off
        assert_eq!(fx0["env"]["TALUS_COPY"], json!("0"));
        let fx1 = run_config(manifest::get("qwen3.8-flash-next").unwrap(), &ON, &c);
        assert!(fx1["env"].get("TALUS_COPY").is_none());
        // and every other model's drafters-off config is free of native-pack problems too
        for id in [
            "qwen3.8-27b",
            "glm-5.3-flash",
            "mimo-v2.6-flash",
            "laguna-s-2.1",
        ] {
            let v = run_config(manifest::get(id).unwrap(), &OFF, &c);
            assert!(native_pack_problems(&v).is_empty(), "{id}");
        }
    }

    #[test]
    fn side_files_come_from_the_install_prefix_when_there() {
        let d = crate::testutil::tempdir("sidef");
        let mut c = ctx();
        c.prefix = d.join("share");
        c.src = d.join("src");
        assert_eq!(
            c.side_file("data/expert-profile.bin"),
            d.join("src/data/expert-profile.bin")
        );
        std::fs::create_dir_all(d.join("share/data")).unwrap();
        std::fs::write(d.join("share/data/expert-profile.bin"), b"x").unwrap();
        assert_eq!(
            c.side_file("data/expert-profile.bin"),
            d.join("share/data/expert-profile.bin")
        );
        let fx = run_config(manifest::get("qwen3.8-flash-next").unwrap(), &ON, &c);
        let fa = args(&fx).join(" ");
        assert!(
            fa.contains(&format!(
                "--expert-profile {}",
                d.join("share/data/expert-profile.bin").display()
            )),
            "{fa}"
        );
        assert!(fa.contains(&format!(
            "--mtp-draft-vocab {}",
            d.join("src/data/draft_vocab_en.bin").display()
        )));
        std::fs::remove_dir_all(d).ok();
    }

    #[test]
    fn every_model_has_a_recipe_and_the_tui_defaults_are_no_ops() {
        // Picking every option's default in the TUI must not change the config we install.
        for m in manifest::MODELS {
            let v = run_config(m, &ON, &ctx());
            let mut a = args(&v);
            let mut env: Vec<(String, String)> = v["env"]
                .as_object()
                .unwrap()
                .iter()
                .map(|(k, v)| (k.clone(), v.as_str().unwrap().to_string()))
                .collect();
            let before = (a.clone(), env.clone());
            let spec = m.spec();
            let edits = spec.edits(&talus_presets::Selection::new()).unwrap();
            talus_presets::apply_edits(&mut a, &mut env, &edits);
            assert_eq!((a, env), before, "{}", m.id);
            assert!(validate(&to_text(&v), m.id)
                .iter()
                .all(|e| e.contains("missing")));
        }
    }

    /// Each model's default sampling is the one its published numbers were measured with (talus#52).
    const MEASURED_SAMPLING: [(&str, f64, f64, i64, f64); 7] = [
        ("qwen3.8-27b", 0.8, 0.95, 40, 0.05),
        ("qwen3.8-flash-next", 1.0, 0.95, 20, 0.0),
        ("glm-5.3-flash", 0.8, 0.95, 40, 0.05),
        ("mimo-v2.6-flash", 1.0, 1.0, 20, 0.0),
        ("laguna-s-2.1", 1.0, 1.0, 20, 0.0),
        ("deepseek-v4.1-flash", 0.0, 1.0, 0, 0.0),
        ("qwen4-35b-a3b", 1.0, 0.95, 20, 0.0),
    ];

    #[test]
    fn sampling_is_the_measured_one() {
        assert_eq!(MEASURED_SAMPLING.len(), manifest::MODELS.len());
        for (id, t, tp, tk, mp) in MEASURED_SAMPLING {
            let v = run_config(manifest::get(id).unwrap(), &ON, &ctx());
            assert_eq!(
                v["sampling"],
                json!({"temperature": t, "top_p": tp, "top_k": tk, "min_p": mp}),
                "{id}"
            );
        }
    }

    #[test]
    fn shipped_example_configs_agree_with_setup() {
        // every configs/*.json of a model carries the same sampling block as the config talus setup writes
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../configs");
        let mut seen = 0;
        for e in std::fs::read_dir(&dir).unwrap().flatten() {
            let text = std::fs::read_to_string(e.path()).unwrap();
            let v: Value = serde_json::from_str(&text).unwrap();
            let name = e.file_name().to_string_lossy().into_owned();
            let Some(&(_, t, tp, tk, mp)) = MEASURED_SAMPLING
                .iter()
                .find(|(id, ..)| name.starts_with(&format!("{id}.")))
            else {
                continue;
            };
            assert_eq!(
                v["sampling"],
                json!({"temperature": t, "top_p": tp, "top_k": tk, "min_p": mp}),
                "{name}"
            );
            seen += 1;
        }
        assert!(
            seen >= 5,
            "found only {seen} shipped configs in {}",
            dir.display()
        );
    }

    #[test]
    fn api_key_only_when_given() {
        let mut c = ctx();
        let m = manifest::get("laguna-s-2.1").unwrap();
        assert!(run_config(m, &ON, &c).get("api_key").is_none());
        c.api_key = Some("k".repeat(32));
        assert_eq!(run_config(m, &ON, &c)["api_key"], json!("k".repeat(32)));
    }

    #[test]
    fn validation() {
        assert!(validate("{", "x")[0].starts_with("not valid JSON"));
        let e = validate(r#"{"args":[],"model_name":"y"}"#, "x");
        assert_eq!(e, vec!["model_name is y, expected x".to_string()]);
        let e = validate(
            r#"{"args":["--model","/nope/m.gguf","--mtp","5"],"model_name":"x"}"#,
            "x",
        );
        assert_eq!(e, vec!["model missing: /nope/m.gguf".to_string()]);
        // the v0.1.2 Flash-Next drafters-off config: --native without --spec
        let e = validate(
            r#"{"args":["--native","/nope.gguf","--prefill","auto:16384","--suffix-draft","0"],"model_name":"x"}"#,
            "x",
        );
        assert!(e.iter().any(|m| m.contains("--spec T (T >= 2)")), "{e:?}");
        let e = validate(
            r#"{"args":["--native","/nope.gguf","--spec","1"],"model_name":"x"}"#,
            "x",
        );
        assert!(e.iter().any(|m| m.contains("--spec T")), "{e:?}");
        assert!(e.iter().any(|m| m.contains("--prefill CHUNK")), "{e:?}");
    }
}
