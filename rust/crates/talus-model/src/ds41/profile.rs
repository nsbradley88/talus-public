//! Talus 2.0 DeepSeek V4.1 Flash profiles: the validated P* preset (all promotion gates PASS) as
//! engine defaults, with every lever still its own environment kill switch.
//!
//! `--ds-profile edit|chat|off` (or `TALUS_DS_PROFILE`; default `edit`):
//! - `edit` (default): code / edit / agentic. R24 causal-wide lookup verify (rows 24, longest suffix 56, K 23), the
//!   code residency map, the hybrid lookup / DSpark drafter with the cost switch, int8 prompt dense (PF_F16 0), prompt
//!   chunk 1408.
//! - `chat`: conversational. R16 verify, longest suffix 12, the chat residency map, short prompts read only used
//!   experts, prompt chunk 2048.
//! - `off`: the v0.1.9 engine defaults (no profile env is set).
//!
//! Both profiles also turn on the exact verify kernels (OP verify FA b5 since 2.0.1, wide union u96 / u144, fused verify FA / Engram kv / chain,
//! split routed launches, union table reuse), the device greedy argmax, and with a DSpark pack the device confidence
//! gate, early stop, tau 0.68 and the N128 keep list. All of them are token-identical to the plain engine (greedy
//! verify decides every token); the compact Q6_K dense kernel in libtalus_kernels.so is on in every profile
//! (`TALUS_DS_P6177_DENSE=0` turns it off).
//!
//! A variable already set in the environment always wins over the profile (so `TALUS_DS_VERIFY_ROWS=8`,
//! `TALUS_DS_VUNION_WIDE=0`, `TALUS_DS_EXPERIMENT_DEVICE_ARGMAX=0`, ... are the per-lever kill switches).
//!
//! DSpark pack: with `TALUS_DS_DSPARK` unset the profile looks for the pack next to the model (`find_dspark`: the
//! talus-setup layout, or a `dspark/` directory). Without the pack the engine runs plain decode + prompt lookup on
//! the same verify path, minus the drafter.
//!
//! Expert placement: the profiles need the staged placement (Mode 0, `--cut N` or the automatic cut rule). Under the
//! expert store (`--xstore-auto` / `--xstore-gib`) the batched verify is unavailable, so decode is plain (no prompt
//! lookup, no DSpark): the store is the low-memory fallback, not the fast path.

use std::path::{Path, PathBuf};

/// The engine profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Profile {
    Edit,
    Chat,
    Off,
}

impl Profile {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "edit" | "code" | "default" | "" => Some(Self::Edit),
            "chat" => Some(Self::Chat),
            "off" | "none" | "0" => Some(Self::Off),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Edit => "edit",
            Self::Chat => "chat",
            Self::Off => "off",
        }
    }

    /// The prompt chunk the profile was validated with (P*: edit 1408 at cut 28, chat 2048 at cut 30); None = the
    /// engine default.
    pub fn prefill_chunk(self) -> Option<usize> {
        match self {
            Self::Edit => Some(1408),
            Self::Chat => Some(2048),
            Self::Off => None,
        }
    }
}

/// File names of the optional DSpark pack.
pub const DSPARK_DIR: &str = "dspark";
pub const DSPARK_GGUF: &str = "DeepSeek-V4.1-Flash-DSpark.gguf";
pub const DSPARK_EXPERTS: &str = "experts.IQ3_XXS.bin";
pub const DSPARK_DENSE_Q4: &str = "dense.Q4_K.gguf";
/// The same pack as talus-setup installs it, flat in the model directory.
pub const DSPARK_FLAT_EXPERTS: &str = "DeepSeek-V4.1-Flash-DSpark-experts.IQ3_XXS.bin";
pub const DSPARK_FLAT_DENSE_Q4: &str = "DeepSeek-V4.1-Flash-DSpark-dense.Q4_K.gguf";

/// A DSpark pack on disk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DsparkPack {
    pub gguf: PathBuf,
    pub experts: PathBuf,
    pub dense_q4: Option<PathBuf>,
}

/// Settings common to both profiles: (variable, value).
const COMMON: &[(&str, &str)] = &[
    ("TALUS_DS_PF_TRIM", "140"),
    ("TALUS_DS_SERVE_PLD", "1"),
    ("TALUS_DS_SERVE_DECODE_TAIL", "0"),
    ("TALUS_DS_VERIFY_DEC", "1"),
    ("TALUS_DS_GPU_FUSE", "2"),
    ("TALUS_DS_VFA4", "1"),
    // Talus 2.0.1 (operator 12-03): Phase A1 OP verify FA (talus_ds_fa_decode_b5), bitwise b4; wins over VFA4 when the .so has
    // the entry. Kill switch: TALUS_DS_VFA5=0. Gated (exact, edit warm +1.3-1.5 %).
    ("TALUS_DS_VFA5", "1"),
    // Talus 2.0.1 (operator 12-03): Phase A2 routed-down union tail split (read by libtalus_kernels.so at the first union
    // launch), bitwise. Kill switch: TALUS_DS_VDOWN_TAIL=0. Gated (edit +2.7-2.8 % with VFA5).
    ("TALUS_DS_VDOWN_TAIL", "1"),
    ("TALUS_DS_VENGKV", "1"),
    ("TALUS_DS_VCHAIN", "1"),
    ("TALUS_DS_STREAM_STRIDE", "0"),
    ("TALUS_DS_PF_OVL", "0"),
    ("TALUS_DS_VIDS_SPLIT", "1"),
    ("TALUS_DS_VUNION_WIDE", "1"),
    ("TALUS_DS_VUNION96_REUSE", "1"),
    ("TALUS_DS_EXPERIMENT_DEVICE_ARGMAX", "1"),
];

/// DSpark settings (only with a pack).
const DSPARK: &[(&str, &str)] = &[
    ("TALUS_DS_DSPARK_DEVICE_GATE", "1"),
    ("TALUS_DS_DSPARK_KEEP", "builtin:n128"),
    ("TALUS_DS_DSPARK_EARLY", "1"),
    ("TALUS_DS_DSPARK_TAU", "0.68"),
];

const EDIT: &[(&str, &str)] = &[
    ("TALUS_DS_PF_F16", "0"),
    ("TALUS_DS_RES", "expert:builtin-edit"),
    ("TALUS_DS_PLD_NMAX", "56"),
    ("TALUS_DS_EXPERIMENT_R24", "1"),
    ("TALUS_DS_VERIFY_ROWS", "24"),
    ("TALUS_DS_PLD_K", "23"),
    ("TALUS_DS_PLD_KADAPT", "0"),
    ("TALUS_DS_XCACHE_VPROT", "0"),
    ("TALUS_DS_EXPERIMENT_PLD_CAUSAL_WIDE", "1"),
];

/// The hybrid code drafter (r5 cost switch); needs DSpark.
const EDIT_HYBRID: &[(&str, &str)] = &[
    ("TALUS_DS_EXPERIMENT_HYBRID_CODE", "1"),
    ("TALUS_DS_EXPERIMENT_HYBRID_MIN", "2"),
    ("TALUS_DS_EXPERIMENT_HYBRID_COOL_ONLY", "1"),
    ("TALUS_DS_EXPERIMENT_HYBRID_LAZY_RING", "1"),
    ("TALUS_DS_EXPERIMENT_HYBRID_COST_MS", "60"),
];

const CHAT: &[(&str, &str)] = &[
    ("TALUS_DS_EXPERIMENT_SHORT_EXPERT_READ_USED", "64"),
    ("TALUS_DS_PLD_NMAX", "12"),
    ("TALUS_DS_RES", "expert:builtin-chat"),
    ("TALUS_DS_VERIFY_ROWS", "16"),
];

/// The DSpark pack: flat in the model directory (talus-setup: DeepSeek-V4.1-Flash-DSpark.gguf,
/// DeepSeek-V4.1-Flash-DSpark-experts.IQ3_XXS.bin[, DeepSeek-V4.1-Flash-DSpark-dense.Q4_K.gguf]), else under
/// `<model dir>/dspark/` (DeepSeek-V4.1-Flash-DSpark.gguf, experts.IQ3_XXS.bin[, dense.Q4_K.gguf]).
pub fn find_dspark(model: &Path) -> Option<DsparkPack> {
    let dir = model.parent().unwrap_or(Path::new("."));
    let sub = dir.join(DSPARK_DIR);
    [
        (dir.to_path_buf(), DSPARK_FLAT_EXPERTS, DSPARK_FLAT_DENSE_Q4),
        (sub, DSPARK_EXPERTS, DSPARK_DENSE_Q4),
    ]
    .into_iter()
    .find_map(|(d, ex, q4)| {
        let gguf = d.join(DSPARK_GGUF);
        let experts = d.join(ex);
        let q4 = d.join(q4);
        // the engine reads the experts' offset map from `<experts>.json` (dspark.rs); without it the pack is
        // incomplete, and the profile falls back to plain decode + prompt lookup instead of failing to start
        let map = PathBuf::from(format!("{}.json", experts.display()));
        (gguf.is_file() && experts.is_file() && map.is_file()).then(|| DsparkPack {
            gguf,
            experts,
            dense_q4: q4.is_file().then_some(q4),
        })
    })
}

/// What `plan` decided: the variables to set (those not already in the environment) and a one-line summary.
#[derive(Debug, Default, PartialEq)]
pub struct Plan {
    pub set: Vec<(String, String)>,
    pub dspark: Option<PathBuf>,
    pub summary: String,
}

/// The profile's settings for `model`, given a lookup of the current environment (pure; `apply` sets them).
pub fn plan(profile: Profile, model: &Path, env: &dyn Fn(&str) -> Option<String>) -> Plan {
    if profile == Profile::Off {
        return Plan {
            summary: "ds41 profile off (v0.1.9 defaults)".into(),
            ..Plan::default()
        };
    }
    let mut set: Vec<(String, String)> = Vec::new();
    let mut put = |k: &str, v: &str| {
        if env(k).is_none() && !set.iter().any(|(s, _)| s == k) {
            set.push((k.to_string(), v.to_string()));
        }
    };
    // DSpark: explicit TALUS_DS_DSPARK (a path, or 0 = off) wins; else the pack next to the model
    let explicit = env("TALUS_DS_DSPARK").filter(|v| !v.trim().is_empty());
    let dspark: Option<PathBuf> = match explicit.as_deref() {
        Some("0") => None,
        Some(p) => Some(PathBuf::from(p)),
        None => find_dspark(model).map(|pk| {
            put("TALUS_DS_DSPARK", &pk.gguf.to_string_lossy());
            put("TALUS_DS_DSPARK_EXPERTS", &pk.experts.to_string_lossy());
            if let Some(q4) = &pk.dense_q4 {
                put("TALUS_DS_DSPARK_Q4_DENSE", &q4.to_string_lossy());
            }
            pk.gguf
        }),
    };
    for (k, v) in COMMON {
        put(k, v);
    }
    if dspark.is_some() {
        for (k, v) in DSPARK {
            put(k, v);
        }
    }
    match profile {
        Profile::Edit => {
            for (k, v) in EDIT {
                put(k, v);
            }
            if dspark.is_some() {
                for (k, v) in EDIT_HYBRID {
                    put(k, v);
                }
            }
        }
        Profile::Chat => {
            for (k, v) in CHAT {
                put(k, v);
            }
        }
        Profile::Off => unreachable!(),
    }
    let summary = format!(
        "ds41 profile {} ({} settings from the profile; {})",
        profile.name(),
        set.len(),
        match &dspark {
            Some(p) => format!("DSpark {}", p.display()),
            None => "no DSpark pack: plain decode + prompt lookup".to_string(),
        }
    );
    Plan {
        set,
        dspark,
        summary,
    }
}

/// The profile: `--ds-profile` if given, else TALUS_DS_PROFILE, else edit.
pub fn select(arg: Option<&str>) -> Result<Profile, String> {
    let env = std::env::var("TALUS_DS_PROFILE").ok();
    let s = arg.or(env.as_deref()).unwrap_or("edit");
    Profile::parse(s).ok_or_else(|| format!("--ds-profile {s}: expected edit, chat or off"))
}

/// Set the profile's variables (before the engine starts any thread). Returns the plan for logging.
pub fn apply(profile: Profile, model: &Path) -> Plan {
    let p = plan(profile, model, &|k| std::env::var(k).ok());
    for (k, v) in &p.set {
        // set before any engine thread exists (cli::run calls this first)
        std::env::set_var(k, v);
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn env_of<'a>(m: &'a HashMap<&'a str, &'a str>) -> impl Fn(&str) -> Option<String> + 'a {
        move |k| m.get(k).map(|v| v.to_string())
    }

    #[test]
    fn parse_profiles() {
        assert_eq!(Profile::parse("edit"), Some(Profile::Edit));
        assert_eq!(Profile::parse("CODE"), Some(Profile::Edit));
        assert_eq!(Profile::parse("chat"), Some(Profile::Chat));
        assert_eq!(Profile::parse("off"), Some(Profile::Off));
        assert_eq!(Profile::parse("fast"), None);
    }

    #[test]
    fn off_sets_nothing() {
        let m = HashMap::new();
        let p = plan(Profile::Off, Path::new("/nonexistent/m.gguf"), &env_of(&m));
        assert!(p.set.is_empty());
    }

    #[test]
    fn edit_without_dspark_is_mode1_pld() {
        let m = HashMap::new();
        let p = plan(Profile::Edit, Path::new("/nonexistent/m.gguf"), &env_of(&m));
        let get = |k: &str| p.set.iter().find(|(s, _)| s == k).map(|(_, v)| v.as_str());
        assert_eq!(get("TALUS_DS_VERIFY_ROWS"), Some("24"));
        assert_eq!(get("TALUS_DS_RES"), Some("expert:builtin-edit"));
        assert_eq!(get("TALUS_DS_VUNION_WIDE"), Some("1"));
        assert_eq!(get("TALUS_DS_EXPERIMENT_HYBRID_CODE"), None);
        assert_eq!(get("TALUS_DS_DSPARK_DEVICE_GATE"), None);
        assert!(p.dspark.is_none());
        assert!(p.summary.contains("plain decode + prompt lookup"));
    }

    #[test]
    fn user_env_wins_and_chat_values() {
        let mut m = HashMap::new();
        m.insert("TALUS_DS_VERIFY_ROWS", "8");
        m.insert("TALUS_DS_DSPARK", "/d/x.gguf");
        let p = plan(Profile::Chat, Path::new("/nonexistent/m.gguf"), &env_of(&m));
        let get = |k: &str| p.set.iter().find(|(s, _)| s == k).map(|(_, v)| v.as_str());
        assert_eq!(get("TALUS_DS_VERIFY_ROWS"), None);
        assert_eq!(get("TALUS_DS_PLD_NMAX"), Some("12"));
        assert_eq!(get("TALUS_DS_RES"), Some("expert:builtin-chat"));
        assert_eq!(get("TALUS_DS_DSPARK_KEEP"), Some("builtin:n128"));
        assert_eq!(get("TALUS_DS_EXPERIMENT_HYBRID_CODE"), None);
        assert_eq!(p.dspark.as_deref(), Some(Path::new("/d/x.gguf")));
    }

    #[test]
    fn phase_a_default_on_with_kill_switches() {
        let m = HashMap::new();
        for prof in [Profile::Edit, Profile::Chat] {
            let p = plan(prof, Path::new("/nonexistent/m.gguf"), &env_of(&m));
            assert!(p.set.iter().any(|(k, v)| k == "TALUS_DS_VFA5" && v == "1"));
            assert!(p
                .set
                .iter()
                .any(|(k, v)| k == "TALUS_DS_VDOWN_TAIL" && v == "1"));
        }
        let mut k = HashMap::new();
        k.insert("TALUS_DS_VFA5", "0");
        k.insert("TALUS_DS_VDOWN_TAIL", "0");
        let p = plan(Profile::Edit, Path::new("/nonexistent/m.gguf"), &env_of(&k));
        assert!(!p
            .set
            .iter()
            .any(|(s, _)| s == "TALUS_DS_VFA5" || s == "TALUS_DS_VDOWN_TAIL"));
    }

    #[test]
    fn dspark_zero_disables_pack() {
        let mut m = HashMap::new();
        m.insert("TALUS_DS_DSPARK", "0");
        let p = plan(Profile::Edit, Path::new("/nonexistent/m.gguf"), &env_of(&m));
        assert!(p.dspark.is_none());
        assert!(!p
            .set
            .iter()
            .any(|(k, _)| k.starts_with("TALUS_DS_EXPERIMENT_HYBRID")));
    }

    #[test]
    fn finds_pack_next_to_model() {
        let d = std::env::temp_dir().join(format!("ds41-profile-{}", std::process::id()));
        let pk = d.join(DSPARK_DIR);
        std::fs::create_dir_all(&pk).unwrap();
        std::fs::write(pk.join(DSPARK_GGUF), b"x").unwrap();
        assert!(
            find_dspark(&d.join("m.gguf")).is_none(),
            "experts file required"
        );
        std::fs::write(pk.join(DSPARK_EXPERTS), b"x").unwrap();
        assert!(
            find_dspark(&d.join("m.gguf")).is_none(),
            "experts map required"
        );
        std::fs::write(pk.join(format!("{DSPARK_EXPERTS}.json")), b"{}").unwrap();
        let p = find_dspark(&d.join("m.gguf")).unwrap();
        assert_eq!(p.gguf, pk.join(DSPARK_GGUF));
        assert!(p.dense_q4.is_none());
        std::fs::write(pk.join(DSPARK_DENSE_Q4), b"x").unwrap();
        assert!(find_dspark(&d.join("m.gguf")).unwrap().dense_q4.is_some());
        let m = HashMap::new();
        let p = plan(Profile::Edit, &d.join("m.gguf"), &env_of(&m));
        assert!(p
            .set
            .iter()
            .any(|(k, _)| k == "TALUS_DS_EXPERIMENT_HYBRID_CODE"));
        assert!(p.set.iter().any(|(k, _)| k == "TALUS_DS_DSPARK_Q4_DENSE"));
        // the flat (talus-setup) layout wins over dspark/
        std::fs::write(d.join(DSPARK_GGUF), b"x").unwrap();
        std::fs::write(d.join(DSPARK_FLAT_EXPERTS), b"x").unwrap();
        std::fs::write(d.join(format!("{DSPARK_FLAT_EXPERTS}.json")), b"{}").unwrap();
        let p = find_dspark(&d.join("m.gguf")).unwrap();
        assert_eq!(p.experts, d.join(DSPARK_FLAT_EXPERTS));
        assert!(p.dense_q4.is_none());
        std::fs::remove_dir_all(&d).unwrap();
    }
}
