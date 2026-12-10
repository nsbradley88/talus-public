//! Qwen3.8-Flash-Next's preparation after the download (docs/MODELS.md, Qwen3.8-Flash-Next):
//!
//! 1. a Strata pack from the GGUF: `tools/iq_pack.py --gguf <shard 1> --out <pack> --compat-bf16` (it also writes
//!    the tokenizer);
//! 2. with the drafters, the MTP draft layer: `tools/mtp_fetch.py fetch` reads only the MTP tensors of the original
//!    checkpoint (pinned revision, each tensor checked against SHA-256), `tools/mtp_pack.py --experts q2_0` and
//!    `tools/mtp_rt.py` turn them into the runtime files, and `data/draft_vocab.bin` goes next to them.
//!
//! The tools run in a private Python environment (numpy, regex, plus gguf-py's own dependencies pyyaml, tqdm and
//! requests) with llama.cpp's gguf-py at the commit Strata pins.

use crate::config::{flash_next_mtp, flash_next_pack};
use crate::exec::Exec;
use crate::manifest::{Choices, ModelInstall};
use crate::paths::Paths;
use crate::state::SetupState;
use crate::ui;
use std::path::{Path, PathBuf};

/// llama.cpp commit whose gguf-py the MTP tools are written against (Strata's pin).
pub const LLAMA_CPP_COMMIT: &str = "3cf03257f219afbe7334045ff7c6a06ac68c627d";

/// tools/_paths.py, for a source tree that lacks it: the tools import it to find gguf-py.
const PATHS_SHIM: &str = r#""""Shim written by `talus setup`: where the tools find llama.cpp's gguf-py ($STRATA_GGUF_PY)."""
import os
import sys


def gguf_py():
    p = os.environ.get("STRATA_GGUF_PY")
    if not p or not os.path.isdir(os.path.join(p, "gguf")):
        sys.exit("STRATA_GGUF_PY does not point at llama.cpp's gguf-py")
    return p


def add_gguf_py():
    p = gguf_py()
    if p not in sys.path:
        sys.path.insert(0, p)
"#;

/// Qwen4-35B-A3B: the reasoning / tool-call marker ids (`<think>`, `</think>`, `<tool_call>`, `</tool_call>`) the pack
/// must export as USER_DEFINED (4). The GGUF marks them CONTROL; a pack built by an exporter older than the fix hides
/// them from the decoded text (no reasoning split, no tool calls), so such a pack counts as not prepared.
pub const QWEN4_MARKER_IDS: [usize; 4] = [248_058, 248_059, 248_068, 248_069];

/// The pack's `tokenizer/token_type.json` exports every [`QWEN4_MARKER_IDS`] id as USER_DEFINED.
pub fn qwen4_markers_ok(pack: &Path) -> bool {
    std::fs::read_to_string(pack.join("tokenizer/token_type.json"))
        .ok()
        .and_then(|t| serde_json::from_str::<Vec<i64>>(&t).ok())
        .is_some_and(|ty| QWEN4_MARKER_IDS.iter().all(|&i| ty.get(i) == Some(&4)))
}

/// The exporter in `tools` (`strata_tokenizer.py`) carries the Qwen4 marker fix (`STRUCTURAL_TOKENS`). Packs exported by
/// an older copy (e.g. a bench bundle's tools/) type the markers CONTROL.
pub fn qwen4_exporter_ok(tools: &Path) -> bool {
    std::fs::read_to_string(tools.join("strata_tokenizer.py")).is_ok_and(|t| {
        t.lines().any(|l| {
            l.starts_with("STRUCTURAL_TOKENS = ")
                && l.contains("\"<think>\"")
                && l.contains("\"<tool_call>\"")
        })
    })
}

/// What to do about a Qwen4 pack exported without the marker fix.
pub const QWEN4_REEXPORT_HINT: &str =
    "Re-export the pack with the tools of this release: `talus doctor --fix` (or \
     `talus setup`) removes it and builds it again from the GGUF.";

/// Qwen4-35B-A3B (Talus 2.0): the pack from shard 1, and with the drafters the MTP runtime files from the GGUF's own
/// MTP block (`tools/mtp_rt_gguf.py`, deterministic from the pinned file; no second download).
pub fn prepare_qwen4(
    x: &Exec,
    paths: &Paths,
    st: &SetupState,
    m: &ModelInstall,
    c: &Choices,
) -> Result<(), String> {
    let dir = st.model_dir(m.id);
    let pack = flash_next_pack(&dir);
    if c.drafters && !c.q4_mtp {
        place_qwen4_dflash2(x, &dir)?;
    }
    let rt_state = qwen4_head_state(&flash_next_mtp(&dir).join("rt"));
    let head_done = !c.drafters
        || (rt_state.native
            && (rt_state.trained || qwen4_trained_head_source(paths, st, &dir).is_none()));
    if is_prepared(&dir, c) && qwen4_markers_ok(&pack) && head_done {
        ui::say("Qwen4-35B-A3B pack and draft layer: already prepared");
        return Ok(());
    }
    if pack.join("tokenizer/token_type.json").exists() && !qwen4_markers_ok(&pack) {
        ui::say("The Qwen4-35B-A3B pack predates the tokenizer fix (reasoning / tool-call markers): building it again.");
        x.remove_dir(&pack).map_err(|e| e.to_string())?;
    }
    let (py, gguf_py, shim) = python_env(x, paths)?;
    let tools = crate::config::side_file(&paths.data, &st.src, "tools/iq_pack.py")
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| st.src.join("tools"));
    if !x.dry_run && !qwen4_exporter_ok(&tools) {
        return Err(format!(
            "{} has no Qwen4 marker fix (STRUCTURAL_TOKENS): its packs would hide <think> / <tool_call>. \
             Update Talus (`talus update`) so the tools match this release.",
            tools.join("strata_tokenizer.py").display()
        ));
    }
    let pythonpath = format!("{}:{}", s(&tools), s(&shim));
    let env = format!("STRATA_GGUF_PY={}", s(&gguf_py));
    let run_tool = |args: Vec<String>, why: &str| -> Result<(), String> {
        let mut a = vec![
            "env".to_string(),
            env.clone(),
            format!("PYTHONPATH={pythonpath}"),
            s(&py),
        ];
        a.extend(args);
        x.run(&a, why)
    };
    let shard1 = dir.join(m.main_file().local_name());
    if !pack.join("native_experts.txt").exists() || !pack.join("tokenizer/vocab.json").exists() {
        ui::say("Building the Strata pack from the GGUF (about a minute) ...");
        run_tool(
            vec![
                s(&tools.join("iq_pack.py")),
                "--gguf".into(),
                s(&shard1),
                "--out".into(),
                s(&pack),
                "--compat-bf16".into(),
            ],
            "the Qwen4-35B-A3B pack",
        )?;
        if !x.dry_run && !qwen4_markers_ok(&pack) {
            return Err(format!(
                "the new pack's tokenizer/token_type.json does not type ids {QWEN4_MARKER_IDS:?} USER_DEFINED (4). {QWEN4_REEXPORT_HINT}"
            ));
        }
    }
    if c.drafters {
        // One runtime directory, always built the same way: the base MTP runtime from the GGUF's
        // blk.40, plus the native drafter experts (the engine hard-errors on STRATA_MTP_EXPERTS=native without
        // experts.native.txt), then the trained head's dense.bin laid over the base one when it is present and
        // its sha256 is the pinned one. Both tools reproduce every derived runtime file byte for byte.
        let rt = flash_next_mtp(&dir).join("rt");
        if !rt.join("experts.bin").exists() {
            run_tool(
                vec![
                    s(&tools.join("mtp_rt_gguf.py")),
                    "--gguf".into(),
                    s(&shard1),
                    "--out".into(),
                    s(&rt),
                ],
                "the MTP runtime files from the GGUF's MTP block",
            )?;
        }
        if !rt.join("experts.native.txt").exists() {
            run_tool(
                vec![
                    s(&tools.join("mtp_native_experts.py")),
                    "--gguf".into(),
                    s(&shard1),
                    "--out".into(),
                    s(&rt),
                ],
                "the drafter's native experts (raw GGUF blocks of blk.40)",
            )?;
        }
        if qwen4_head_state(&rt).trained {
            ui::say("Qwen4-35B-A3B drafter: the trained round-2 head is in place");
        } else if let Some(src) = qwen4_trained_head_source(paths, st, &dir) {
            x.run(
                &["cp".into(), s(&src), s(&rt.join("dense.bin"))],
                "the trained round-2 drafter head (sha256 verified)",
            )?;
            x.write(
                &rt.join("HEAD"),
                &format!("head {QWEN4_DRAFT_HEAD_SHA256}\n"),
                0o644,
                "records which drafter head the runtime holds",
            )
            .map_err(|e| e.to_string())?;
        } else {
            ui::say("Qwen4-35B-A3B drafter: no trained head found, using the untrained head (exact output, slower chat)");
        }
    }
    Ok(())
}

/// The trained drafter head of Qwen4-35B-A3B (run sd2u, UltraChat-200k only): the only trained, non-derivable file of its MTP runtime.
pub const QWEN4_DRAFT_HEAD_NAME: &str = "qwen4-35b-a3b-mtp-draft-head.bin";
pub const QWEN4_DRAFT_HEAD_SIZE: u64 = 69_106_688;
pub const QWEN4_DRAFT_HEAD_SHA256: &str =
    "e041722ba57bf77e2022b2cd784a32be3e70a913e7bcb56c3110a48783186c04";

/// The DFlash2 drafter files (name, size, sha256), downloaded next to the model, moved into
/// <model>/dflash2/ by prep. The DFLASH2 marker records the weights' sha256 once all three were verified.
pub const QWEN4_DFLASH2_FILES: [(&str, u64, &str); 3] = [
    (
        "model.safetensors",
        790_326_352,
        "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d",
    ),
    (
        "config.json",
        2_072,
        "62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f",
    ),
    (
        "LICENSE",
        11_539,
        "233865af62bb52d7674c43c1478f1744c9022aee9561085296fdfbc7d1b384ea",
    ),
];

pub fn qwen4_dflash2_dir(model_dir: &Path) -> PathBuf {
    model_dir.join("dflash2")
}

/// Where a model file lives after setup: the three Qwen4 DFlash2 files are moved into <model>/dflash2/ by prep once verified
/// (qwen4_dflash2_ready); every other file stays at <model>/<name>. Callers that ask "is this file on disk?" use this, so a
/// prepared drafter is not taken for a missing download.
pub fn installed_path(model_dir: &Path, f: &crate::manifest::FileSpec) -> PathBuf {
    if f.repo == crate::manifest::QWEN4_DFLASH2_REPO && qwen4_dflash2_ready(model_dir) {
        qwen4_dflash2_dir(model_dir).join(f.local_name())
    } else {
        model_dir.join(f.local_name())
    }
}

/// True when <model>/dflash2 holds the verified drafter (DFLASH2 marker naming the pinned weights, sizes match).
pub fn qwen4_dflash2_ready(model_dir: &Path) -> bool {
    let d = qwen4_dflash2_dir(model_dir);
    std::fs::read_to_string(d.join("DFLASH2"))
        .is_ok_and(|t| t.trim() == format!("dflash2 {}", QWEN4_DFLASH2_FILES[0].2))
        && QWEN4_DFLASH2_FILES
            .iter()
            .all(|(n, sz, _)| std::fs::metadata(d.join(n)).is_ok_and(|m| m.len() == *sz))
}

/// Move the downloaded DFlash2 files into <model>/dflash2 once every one has the pinned size and sha256, then write
/// the marker. Missing or mismatching files: nothing moves and the run config keeps the MTP drafter.
fn place_qwen4_dflash2(x: &Exec, dir: &Path) -> Result<(), String> {
    if qwen4_dflash2_ready(dir) {
        return Ok(());
    }
    let ok = QWEN4_DFLASH2_FILES.iter().all(|(n, sz, sha)| {
        let p = dir.join(n);
        std::fs::metadata(&p).is_ok_and(|m| m.len() == *sz)
            && crate::download::sha256_file(&p, None).is_ok_and(|h| h == *sha)
    });
    if !ok {
        ui::say("Qwen4-35B-A3B: no verified DFlash2 drafter next to the model, the MTP drafter stays in use");
        return Ok(());
    }
    let d = qwen4_dflash2_dir(dir);
    x.run(
        &["mkdir".into(), "-p".into(), s(&d)],
        "the DFlash2 drafter's directory",
    )?;
    for (n, _, _) in QWEN4_DFLASH2_FILES {
        x.run(
            &["mv".into(), s(&dir.join(n)), s(&d.join(n))],
            "the DFlash2 drafter (sha256 verified)",
        )?;
    }
    x.write(
        &d.join("DFLASH2"),
        &format!("dflash2 {}\n", QWEN4_DFLASH2_FILES[0].2),
        0o644,
        "records which DFlash2 weights the directory holds",
    )
    .map_err(|e| e.to_string())
}

/// What the Qwen4 MTP runtime directory holds: the native experts (built by prep), the trained head (HEAD marker).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen4Head {
    pub native: bool,
    pub trained: bool,
}

pub fn qwen4_head_state(rt: &Path) -> Qwen4Head {
    Qwen4Head {
        native: rt.join("experts.native.txt").exists() && rt.join("experts.native.bin").exists(),
        trained: std::fs::read_to_string(rt.join("HEAD"))
            .is_ok_and(|t| t.trim() == format!("head {QWEN4_DRAFT_HEAD_SHA256}")),
    }
}

/// The trained head's source when it is on this machine with the pinned size and sha256: next to the model (a pinned
/// download) or a release side file (bundled). Which of the two ships is the operator's decision.
fn qwen4_trained_head_source(paths: &Paths, st: &SetupState, dir: &Path) -> Option<PathBuf> {
    [
        dir.join(QWEN4_DRAFT_HEAD_NAME),
        crate::config::side_file(
            &paths.data,
            &st.src,
            &format!("data/{QWEN4_DRAFT_HEAD_NAME}"),
        ),
    ]
    .into_iter()
    .find(|p| {
        std::fs::metadata(p).is_ok_and(|m| m.len() == QWEN4_DRAFT_HEAD_SIZE)
            && crate::download::sha256_file(p, None).is_ok_and(|h| h == QWEN4_DRAFT_HEAD_SHA256)
    })
}

pub fn is_prepared(dir: &Path, c: &Choices) -> bool {
    let pack = flash_next_pack(dir);
    pack.join("native_experts.txt").exists()
        && pack.join("tokenizer/vocab.json").exists()
        && (!c.drafters || flash_next_mtp(dir).join("rt/experts.bin").exists())
}

fn s(p: &Path) -> String {
    p.display().to_string()
}

/// The private Python environment and gguf-py. Returns (python, gguf-py dir, shim dir).
fn python_env(x: &Exec, paths: &Paths) -> Result<(PathBuf, PathBuf, PathBuf), String> {
    let env = paths.pyenv();
    let py = env.join("bin/python");
    if !py.exists() {
        x.run(
            &["python3".into(), "-m".into(), "venv".into(), s(&env)],
            "a private Python for the pack tools",
        )?;
    }
    let ok = std::process::Command::new(&py)
        .args(["-c", "import numpy, regex, yaml, tqdm, requests"])
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);
    if !ok {
        x.run(
            &[
                s(&py),
                "-m".into(),
                "pip".into(),
                "install".into(),
                "-q".into(),
                "numpy".into(),
                "regex".into(),
                "pyyaml".into(),
                "tqdm".into(),
                "requests".into(),
            ],
            "numpy, regex and gguf-py's dependencies for the pack tools",
        )?;
    }
    let llama = env.join(format!("llama.cpp-{}", &LLAMA_CPP_COMMIT[..7]));
    let gguf_py = llama.join("gguf-py");
    if !gguf_py.join("gguf").is_dir() {
        let zip = env.join(format!("llama.cpp-{}.zip", &LLAMA_CPP_COMMIT[..7]));
        x.run(
            &[
                "curl".into(),
                "-fL".into(),
                "-sS".into(),
                "--retry".into(),
                "5".into(),
                "-o".into(),
                s(&zip),
                format!("https://github.com/ggml-org/llama.cpp/archive/{LLAMA_CPP_COMMIT}.zip"),
            ],
            "llama.cpp's gguf-py at Strata's pinned commit",
        )?;
        // unpack only gguf-py, with Python's zipfile (no unzip needed)
        let script = String::from(
            "import zipfile,sys,os\nz=zipfile.ZipFile(sys.argv[1])\nfor n in z.namelist():\n    parts=n.split('/',1)\n    \
             if len(parts)==2 and parts[1].startswith('gguf-py/') and not n.endswith('/'):\n        \
             dst=os.path.join(sys.argv[2],parts[1])\n        os.makedirs(os.path.dirname(dst),exist_ok=True)\n        \
             open(dst,'wb').write(z.read(n))\n"
        );
        x.run(
            &[s(&py), "-I".into(), "-c".into(), script, s(&zip), s(&llama)],
            "unpack gguf-py",
        )?;
        x.remove_file(&zip).map_err(|e| e.to_string())?;
    }
    let shim = env.join("shim");
    x.write(
        &shim.join("_paths.py"),
        PATHS_SHIM,
        0o644,
        "lets the tools find gguf-py",
    )
    .map_err(|e| e.to_string())?;
    Ok((py, gguf_py, shim))
}

pub fn prepare_flash_next(
    x: &Exec,
    paths: &Paths,
    st: &SetupState,
    m: &ModelInstall,
    c: &Choices,
) -> Result<(), String> {
    let dir = st.model_dir(m.id);
    if is_prepared(&dir, c) {
        ui::say("Flash-Next pack and draft layer: already prepared");
        return Ok(());
    }
    let (py, gguf_py, shim) = python_env(x, paths)?;
    // the tools shipped with the binaries (install prefix) when present, else the source clone's
    let tools = crate::config::side_file(&paths.data, &st.src, "tools/iq_pack.py")
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| st.src.join("tools"));
    // tools/_paths.py first if the tree has it, our shim otherwise
    let pythonpath = format!("{}:{}", s(&tools), s(&shim));
    let env = format!("STRATA_GGUF_PY={}", s(&gguf_py));
    let run_tool = |args: Vec<String>, why: &str| -> Result<(), String> {
        let mut a = vec![
            "env".to_string(),
            env.clone(),
            format!("PYTHONPATH={pythonpath}"),
            s(&py),
        ];
        a.extend(args);
        x.run(&a, why)
    };
    let pack = flash_next_pack(&dir);
    let shard1 = dir.join(m.main_file().local_name());
    if !pack.join("native_experts.txt").exists() || !pack.join("tokenizer/vocab.json").exists() {
        ui::say("Building the Strata pack from the GGUF (about a minute) ...");
        run_tool(
            vec![
                s(&tools.join("iq_pack.py")),
                "--gguf".into(),
                s(&shard1),
                "--out".into(),
                s(&pack),
                "--compat-bf16".into(),
            ],
            "the Flash-Next pack",
        )?;
    }
    if c.drafters {
        let mtp = flash_next_mtp(&dir);
        let rt = mtp.join("rt");
        if !rt.join("experts.bin").exists() {
            ui::say("The MTP draft layer comes from the original Qwen checkpoint: only its MTP tensors (a few GB) are read.");
            run_tool(
                vec![
                    s(&tools.join("mtp_fetch.py")),
                    "fetch".into(),
                    "--out".into(),
                    s(&mtp),
                ],
                "the MTP tensors",
            )?;
            run_tool(
                vec![
                    s(&tools.join("mtp_pack.py")),
                    "--src".into(),
                    s(&mtp),
                    "--experts".into(),
                    "q2_0".into(),
                    "--out".into(),
                    s(&mtp.join("mtp-q2_0.gguf")),
                ],
                "the MTP draft GGUF",
            )?;
            run_tool(
                vec![
                    s(&tools.join("mtp_rt.py")),
                    "--gguf".into(),
                    s(&mtp.join("mtp-q2_0.gguf")),
                    "--out".into(),
                    s(&rt),
                ],
                "the MTP runtime files",
            )?;
        }
        let dv = crate::config::side_file(&paths.data, &st.src, "data/draft_vocab.bin");
        x.run(
            &["cp".into(), s(&dv), s(&rt.join("draft_vocab.bin"))],
            "the draft layer's token subset",
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen4_exporter_check() {
        let d = crate::testutil::tempdir("q4exp");
        assert!(!qwen4_exporter_ok(&d), "no file");
        std::fs::write(
            d.join("strata_tokenizer.py"),
            "IGNORE_MERGES = {\"qwen4\"}\n",
        )
        .unwrap();
        assert!(
            !qwen4_exporter_ok(&d),
            "a bench bundle's exporter without the fix"
        );
        std::fs::write(
            d.join("strata_tokenizer.py"),
            "STRUCTURAL_TOKENS = (\"<think>\", \"</think>\", \"<tool_call>\", \"</tool_call>\", \"<tool_response>\", \"</tool_response>\")\n",
        )
        .unwrap();
        assert!(qwen4_exporter_ok(&d));
    }

    #[test]
    fn qwen4_marker_check() {
        let d = crate::testutil::tempdir("q4tok");
        let tk = d.join("tokenizer");
        std::fs::create_dir_all(&tk).unwrap();
        assert!(!qwen4_markers_ok(&d), "no file");
        let mut ty = vec![1i64; 248_320];
        std::fs::write(
            tk.join("token_type.json"),
            serde_json::to_string(&ty).unwrap(),
        )
        .unwrap();
        assert!(!qwen4_markers_ok(&d), "markers still CONTROL / normal");
        for i in QWEN4_MARKER_IDS {
            ty[i] = 4;
        }
        std::fs::write(
            tk.join("token_type.json"),
            serde_json::to_string(&ty).unwrap(),
        )
        .unwrap();
        assert!(qwen4_markers_ok(&d));
        std::fs::write(tk.join("token_type.json"), "[4, 4]").unwrap();
        assert!(!qwen4_markers_ok(&d), "too short");
    }

    #[test]
    fn dry_run_lists_the_tool_chain() {
        let home = crate::testutil::tempdir("prep");
        let paths = Paths::under(&home);
        let st = SetupState::new(&paths, home.join("src"), None);
        let m = crate::manifest::get("qwen3.8-flash-next").unwrap();
        let x = Exec::new(true);
        prepare_flash_next(&x, &paths, &st, m, &Choices::default()).unwrap();
        let a = x.actions().join("\n");
        for needle in [
            "iq_pack.py",
            "--compat-bf16",
            "mtp_fetch.py fetch",
            "--experts q2_0",
            "mtp_rt.py",
            "draft_vocab.bin",
            LLAMA_CPP_COMMIT,
        ] {
            assert!(a.contains(needle), "missing {needle} in:\n{a}");
        }
        assert!(!home.join(".local").exists(), "a dry run writes nothing");
        assert!(
            a.contains(&format!("{}/tools/iq_pack.py", home.join("src").display())),
            "{a}"
        );
        std::fs::remove_dir_all(home).ok();
    }

    #[test]
    fn tools_and_draft_vocab_from_the_install_prefix() {
        let home = crate::testutil::tempdir("prep2");
        let paths = Paths::under(&home);
        let st = SetupState::new(&paths, home.join("src"), None);
        for f in ["tools/iq_pack.py", "data/draft_vocab.bin"] {
            let p = paths.data.join(f);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(&p, b"").unwrap();
        }
        let m = crate::manifest::get("qwen3.8-flash-next").unwrap();
        let x = Exec::new(true);
        prepare_flash_next(&x, &paths, &st, m, &Choices::default()).unwrap();
        let a = x.actions().join("\n");
        let pre = paths.data.display().to_string();
        for needle in [
            "tools/iq_pack.py",
            "tools/mtp_fetch.py",
            "tools/mtp_rt.py",
            "data/draft_vocab.bin",
        ] {
            assert!(
                a.contains(&format!("{pre}/{needle}")),
                "{needle} not from the prefix:\n{a}"
            );
        }
        std::fs::remove_dir_all(home).ok();
    }
}
