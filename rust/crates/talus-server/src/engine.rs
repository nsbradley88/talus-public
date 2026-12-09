//! Engine trait, `EngineTimings`, `ScriptedMockEngine`, and `StdioSubprocessEngine`
//! implementing the Strata/Talus stdio engine protocol (`READY`, `GEN`, `PP`, `RESUME`, `T`, `DONE`, `STOP`, `QUIT`).

use crate::json::JsonValue;
use crate::tokenizer::{ByteTokenizer, ID_IM_END};
use std::collections::HashMap;
use std::fmt;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
#[cfg(feature = "mixed_batch")]
use std::sync::{mpsc, Arc, Condvar, Mutex};
#[cfg(not(feature = "mixed_batch"))]
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

#[derive(Clone, Debug, PartialEq)]
pub enum EngineError {
    InvalidRequest(String),
    EngineDied(String),
    EngineStarting(String),
    NonFinite(String),
    /// The engine does not implement this feature (E1 logprobs / E2 scoring): the server answers 400 / 501.
    Unsupported(String),
    Cancelled,
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EngineError::InvalidRequest(s) => f.write_str(s),
            EngineError::EngineDied(s) => f.write_str(s),
            EngineError::EngineStarting(s) => f.write_str(s),
            EngineError::NonFinite(s) => f.write_str(s),
            EngineError::Unsupported(s) => f.write_str(s),
            EngineError::Cancelled => f.write_str("cancelled"),
        }
    }
}

impl std::error::Error for EngineError {}

#[derive(Clone, Debug, PartialEq)]
pub struct SamplingParams {
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: i64,
    pub min_p: f64,
    pub repeat_penalty: f64,
    pub presence_penalty: f64,
    pub frequency_penalty: f64,
    pub penalty_last_n: i64,
    pub seed: Option<i64>,
    pub stop: Vec<String>,
    pub ignore_eos: bool,
    pub cache_prompt: bool,
    pub checkpoint: bool,
    pub pin_prefix_tokens: Option<usize>,
    pub reasoning_budget_tokens: Option<i64>,
    pub reasoning_effort: Option<String>,
    pub enable_thinking: Option<bool>,
    /// E1: opt-in top-k logprobs per generated token (`GEN ... logprobs=K`); None = off (no GEN key at all).
    pub logprobs: Option<usize>,
    /// E6: compact JSON Schema (prepared by `talus_text::json_grammar::prepare`) the engine must constrain the
    /// output to; sent as the GEN key `json_schema=` only to engines that advertise `INFO grammar=json_schema`.
    pub json_schema: Option<String>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_p: 0.95,
            top_k: 20,
            min_p: 0.0,
            repeat_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            penalty_last_n: 64,
            seed: None,
            stop: Vec::new(),
            ignore_eos: false,
            cache_prompt: true,
            checkpoint: true,
            pin_prefix_tokens: None,
            reasoning_budget_tokens: None,
            reasoning_effort: None,
            enable_thinking: None,
            logprobs: None,
            json_schema: None,
        }
    }
}

impl SamplingParams {
    /// Format GEN sampling key=value tokens matching `StrataEngine.sampling_keys` in `serve/server.py`.
    pub fn to_gen_keys(&self) -> String {
        let mut keys = String::new();
        if self.temperature > 0.0 {
            keys.push_str(&format!(" temperature={}", self.temperature));
        }
        if self.top_p < 1.0 {
            keys.push_str(&format!(" top_p={}", self.top_p));
        }
        if self.top_k >= 0 {
            let clamped = if (1..=64).contains(&self.top_k) {
                self.top_k
            } else {
                64
            };
            keys.push_str(&format!(" top_k={clamped}"));
        }
        if self.min_p > 0.0 && self.min_p <= 1.0 {
            keys.push_str(&format!(" min_p={}", self.min_p));
        }
        let rp_on = (self.repeat_penalty - 1.0).abs() > f64::EPSILON;
        let pf_on = self.frequency_penalty.abs() > f64::EPSILON;
        let pp_on = self.presence_penalty.abs() > f64::EPSILON;
        if rp_on {
            keys.push_str(&format!(" penalty_repeat={}", self.repeat_penalty));
        }
        if pf_on {
            keys.push_str(&format!(" penalty_freq={}", self.frequency_penalty));
        }
        if pp_on {
            keys.push_str(&format!(" penalty_present={}", self.presence_penalty));
        }
        if rp_on || pf_on || pp_on {
            let pln = if self.penalty_last_n > 0 {
                self.penalty_last_n
            } else {
                64
            };
            keys.push_str(&format!(" penalty_last_n={pln}"));
        }
        if let Some(seed) = self.seed {
            if seed > 0 {
                keys.push_str(&format!(" seed={seed}"));
            } else if seed == 0 {
                // an explicit "seed": 0 is a seed: the engines read 0 as "no seed" (clock-seeded), so it goes out as a
                // fixed stand-in; absent and negative seeds still mean a fresh random seed (llama.cpp's -1)
                keys.push_str(&format!(" seed={SEED_ZERO_STANDIN}"));
            }
        }
        if !self.checkpoint {
            keys.push_str(" ckpt=0");
        }
        if self.ignore_eos {
            keys.push_str(" ignore_eos=1");
        }
        if !self.cache_prompt {
            keys.push_str(" cache=0");
        }
        if let Some(pin) = self.pin_prefix_tokens {
            if pin > 0 {
                keys.push_str(&format!(" pin={pin}"));
            }
        }
        if let Some(k) = self.logprobs {
            keys.push_str(&format!(" logprobs={k}"));
        }
        if let Some(ref js) = self.json_schema {
            keys.push_str(" json_schema=");
            keys.push_str(&gen_value_encode(js));
        }
        keys
    }
}

/// A GEN key value carries no space (the line is space separated): `%` and the whitespace bytes are %-encoded.
pub fn gen_value_encode(v: &str) -> String {
    let mut out = String::with_capacity(v.len());
    for ch in v.chars() {
        match ch {
            '%' => out.push_str("%25"),
            ' ' => out.push_str("%20"),
            '\n' => out.push_str("%0A"),
            '\r' => out.push_str("%0D"),
            '\t' => out.push_str("%09"),
            c => out.push(c),
        }
    }
    out
}

/// The engine seed an explicit request `"seed": 0` is sent as. Every engine treats seed 0 as "unset" and seeds
/// from its clock, so 0 cannot be passed through. The stand-in fits every engine's seed type (u32 for the 27B,
/// i64 for MiMo / Laguna / DeepSeek, u64 elsewhere); a request with exactly this seed samples the same as seed 0.
pub const SEED_ZERO_STANDIN: i64 = 0x9E37_79B9;

#[derive(Clone, Debug, PartialEq)]
pub struct GenerateRequest {
    pub prompt_ids: Vec<u32>,
    /// Resized RGB pixel payload for the `GENI ... @px` wire form; `None` sends a plain `GEN` line.
    pub images: Option<std::sync::Arc<crate::vision::ImageInput>>,
    pub max_new_tokens: usize,
    pub sampling: SamplingParams,
    pub stop_tokens: Vec<u32>,
    pub stop_strings: Vec<String>,
}

/// E1: one generated token's logprob under the target model at temperature 1 (before sampling filters), and the
/// top-k alternatives in descending order. From the engine's `L <lp> <k> <id>:<lp>,...` line.
#[derive(Clone, Debug, PartialEq)]
pub struct TokenLogprob {
    pub logprob: f32,
    pub top: Vec<(u32, f32)>,
}

impl TokenLogprob {
    /// Parse the part after `L `: `<lp> <k> <id>:<lp>,...` (`-` or nothing for an empty list).
    pub fn parse_l(rest: &str) -> Option<Self> {
        let mut f = rest.split_whitespace();
        let logprob = parse_lp(f.next()?)?;
        let _k = f.next();
        let top = parse_top(f.next().unwrap_or("-"))?;
        Some(Self { logprob, top })
    }

    pub fn to_line(&self) -> String {
        format!(
            "L {} {} {}",
            self.logprob,
            self.top.len(),
            format_top(&self.top)
        )
    }
}

/// E2: one teacher-forced continuation position (the distribution before that token).
#[derive(Clone, Debug, PartialEq)]
pub struct ScorePosition {
    pub id: u32,
    pub logprob: f32,
    pub rank: u32,
    pub entropy: f32,
    pub top: Vec<(u32, f32)>,
}

impl ScorePosition {
    /// Parse the part after `S `: `<id> <lp> <rank> <entropy> <k> <id>:<lp>,...`.
    pub fn parse_s(rest: &str) -> Option<Self> {
        let mut f = rest.split_whitespace();
        let id = f.next()?.parse().ok()?;
        let logprob = parse_lp(f.next()?)?;
        let rank = f.next()?.parse().ok()?;
        let entropy = parse_lp(f.next()?)?;
        let _k = f.next();
        let top = parse_top(f.next().unwrap_or("-"))?;
        Some(Self {
            id,
            logprob,
            rank,
            entropy,
            top,
        })
    }

    pub fn to_line(&self) -> String {
        format!(
            "S {} {} {} {} {} {}",
            self.id,
            self.logprob,
            self.rank,
            self.entropy,
            self.top.len(),
            format_top(&self.top)
        )
    }
}

/// E2 request as the engine sees it (`SCORE <top_k> <prompt ids>|<continuation ids>`).
#[derive(Clone, Debug, PartialEq)]
pub struct ScoreRequest {
    pub prompt_ids: Vec<u32>,
    pub continuation_ids: Vec<u32>,
    pub top_k: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ScoreResult {
    pub positions: Vec<ScorePosition>,
    pub prompt_ms: f64,
    pub total_ms: f64,
}

fn parse_lp(s: &str) -> Option<f32> {
    match s {
        "-inf" => Some(f32::NEG_INFINITY),
        "inf" => Some(f32::INFINITY),
        _ => s.parse::<f32>().ok(),
    }
}

fn parse_top(s: &str) -> Option<Vec<(u32, f32)>> {
    if s == "-" || s.is_empty() {
        return Some(Vec::new());
    }
    s.split(',')
        .filter(|e| !e.is_empty())
        .map(|e| {
            let (id, lp) = e.split_once(':')?;
            Some((id.parse().ok()?, parse_lp(lp)?))
        })
        .collect()
}

fn format_top(top: &[(u32, f32)]) -> String {
    if top.is_empty() {
        return "-".to_string();
    }
    top.iter()
        .map(|(id, lp)| format!("{id}:{lp}"))
        .collect::<Vec<_>>()
        .join(",")
}

#[derive(Clone, Debug, PartialEq)]
pub struct EngineTimings {
    pub cache_n: usize,
    pub prompt_n: usize,
    pub prompt_ms: f64,
    pub predicted_n: usize,
    pub predicted_ms: f64,
    pub draft_n: Option<usize>,
    pub draft_accepted: Option<usize>,
    pub vision_ms: Option<f64>,
    pub finish_reason: String,
}

impl Default for EngineTimings {
    fn default() -> Self {
        Self {
            cache_n: 0,
            prompt_n: 0,
            prompt_ms: 1.0,
            predicted_n: 0,
            predicted_ms: 1.0,
            draft_n: None,
            draft_accepted: None,
            vision_ms: None,
            finish_reason: "stop".to_string(),
        }
    }
}

impl EngineTimings {
    pub fn round1(v: f64) -> f64 {
        (v * 10.0).round() / 10.0
    }

    pub fn round3(v: f64) -> f64 {
        (v * 1000.0).round() / 1000.0
    }

    /// Format into the `timings` JSON object matching `request_timings` in `serve/server.py`.
    pub fn to_json(&self, prompt_tokens: usize, completion_tokens: usize) -> JsonValue {
        let reused = self.cache_n.min(prompt_tokens);
        let p_n = if self.prompt_n > 0 {
            self.prompt_n
        } else {
            prompt_tokens.saturating_sub(reused)
        };
        let p_ms = Self::round1(self.prompt_ms);
        let d_n = if completion_tokens > 0 {
            completion_tokens
        } else {
            self.predicted_n
        };
        let d_ms = Self::round1(self.predicted_ms);
        let p_per_tok = if p_n > 0 {
            Self::round3(p_ms / p_n as f64)
        } else {
            0.0
        };
        let p_per_sec = if p_n > 0 && p_ms > 0.0 {
            Self::round1(p_n as f64 * 1000.0 / p_ms)
        } else {
            0.0
        };
        let d_per_tok = if d_n > 0 {
            Self::round3(d_ms / d_n as f64)
        } else {
            0.0
        };
        let d_per_sec = if d_n > 0 && d_ms > 0.0 {
            Self::round1(d_n as f64 * 1000.0 / d_ms)
        } else {
            0.0
        };
        let mut obj = JsonValue::obj(vec![
            ("cache_n", JsonValue::from(reused)),
            ("prompt_n", JsonValue::from(p_n)),
            ("prompt_ms", JsonValue::from(p_ms)),
            ("prompt_per_token_ms", JsonValue::from(p_per_tok)),
            ("prompt_per_second", JsonValue::from(p_per_sec)),
            ("predicted_n", JsonValue::from(d_n)),
            ("predicted_ms", JsonValue::from(d_ms)),
            ("predicted_per_token_ms", JsonValue::from(d_per_tok)),
            ("predicted_per_second", JsonValue::from(d_per_sec)),
        ]);
        if let Some(draft_n) = self.draft_n {
            obj.insert("draft_n", JsonValue::from(draft_n));
            obj.insert(
                "draft_n_accepted",
                JsonValue::from(self.draft_accepted.unwrap_or(0)),
            );
        }
        if let Some(vms) = self.vision_ms {
            obj.insert("vision_ms", JsonValue::from(Self::round1(vms)));
        }
        obj
    }
}

/// Crash/restart bookkeeping an engine reports (`/health`, `/metrics`, `/v1/talus/status`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EngineHealth {
    /// Engine processes that exited on their own (not through unload/shutdown).
    pub crashes: u64,
    /// Automatic restarts after a crash.
    pub restarts: u64,
    /// Set when the crash-loop cap was hit: the engine stays down until `load` (POST /load) or a server restart.
    pub down: Option<String>,
    /// The last crash: exit status, time and the engine's last stderr lines.
    pub last_crash: Option<String>,
    /// Crashed (or on its way out) and not restarted yet: the supervisor restarts it shortly (within the cap).
    pub restart_pending: bool,
    /// An automatic restart is loading the model now.
    pub restarting: bool,
}

/// Per-slot live status reported on `/slots`.
#[cfg(feature = "mixed_batch")]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SlotInfo {
    pub id: usize,
    pub is_processing: bool,
    pub n_prompt: usize,
    pub n_decoded: usize,
    pub cache_n: usize,
    pub t_start: Option<u64>,
}

/// Core `Engine` trait for `talus-server`.
pub trait Engine: Send + Sync {
    fn max_context(&self) -> usize;

    fn is_loaded(&self) -> bool {
        true
    }

    fn total_slots(&self) -> usize {
        1
    }

    #[cfg(feature = "mixed_batch")]
    fn slot_states(&self) -> Vec<SlotInfo> {
        let n = self.total_slots().max(1);
        let active = self.in_flight().unwrap_or(0);
        (0..n)
            .map(|id| SlotInfo {
                id,
                is_processing: id < active,
                ..SlotInfo::default()
            })
            .collect()
    }

    fn model_path(&self) -> Option<&str> {
        None
    }

    fn build_version(&self) -> Option<&str> {
        Some("0.1.44")
    }

    /// Process id of the engine child, if it runs in one (`/v1/talus/status` `engine.rss_bytes`).
    fn pid(&self) -> Option<u32> {
        None
    }

    /// A value from the engine's start-up `INFO key=value` lines.
    fn info_value(&self, _key: &str) -> Option<String> {
        None
    }

    fn load(&self) -> Result<(), EngineError> {
        Ok(())
    }

    /// Free the model's memory; the next request or `load` brings it back. Engines that cannot say so: the server
    /// answers `/unload` with 501 and refuses `idle_unload_seconds`.
    fn unload(&self) -> Result<(), EngineError> {
        Err(EngineError::Unsupported(
            "this engine cannot unload".to_string(),
        ))
    }

    /// `unload` really frees the engine (and `load` / the next request brings it back).
    fn supports_lifecycle(&self) -> bool {
        false
    }

    /// Crash/restart state. Engines without a process report the default (no crashes).
    fn health(&self) -> EngineHealth {
        EngineHealth::default()
    }

    /// Called every moment by the server's supervisor thread: notice a crash and restart right away (within the cap),
    /// so clients polling `/health` recover without sending a request. Blocks while the model loads.
    fn supervise(&self) {}

    /// A request is inside the engine right now (holding it; others queue behind). None = not tracked.
    fn in_flight(&self) -> Option<usize> {
        None
    }

    /// Stop the engine for good and wait until it has exited (its memory is free), before the server replaces
    /// itself with a new run config (talus-tui's apply). The default does nothing.
    fn shutdown(&self) {}

    /// Generate tokens for `req`, invoking `on_progress(read_tokens, total_tokens)` during prompt read
    /// and `on_token(token_id)` for each generated token (returning `false` stops early).
    fn generate(
        &self,
        req: &GenerateRequest,
        cancel: Arc<AtomicBool>,
        on_token: &mut dyn FnMut(u32) -> bool,
        on_progress: &mut dyn FnMut(usize, usize),
    ) -> Result<EngineTimings, EngineError>;

    /// E1: the engine emits per-token logprobs when a request sets `sampling.logprobs` (`INFO logprobs=1`).
    fn supports_logprobs(&self) -> bool {
        false
    }

    /// As [`Self::generate`], and `on_token` also gets the token's logprobs when the request asked for them (and the
    /// engine supports them); else None. The default delegates to `generate` (no logprobs).
    fn generate_with_logprobs(
        &self,
        req: &GenerateRequest,
        cancel: Arc<AtomicBool>,
        on_token: &mut dyn FnMut(u32, Option<TokenLogprob>) -> bool,
        on_progress: &mut dyn FnMut(usize, usize),
    ) -> Result<EngineTimings, EngineError> {
        self.generate(req, cancel, &mut |t| on_token(t, None), on_progress)
    }

    /// E2: teacher-forced scoring (`SCORE`, `INFO score=1`).
    fn supports_score(&self) -> bool {
        false
    }

    fn score(&self, _req: &ScoreRequest) -> Result<ScoreResult, EngineError> {
        Err(EngineError::Unsupported(
            "scoring not supported by this engine".to_string(),
        ))
    }

    fn tokenize(&self, text: &str, parse_special: bool) -> Vec<u32>;

    fn detokenize(&self, ids: &[u32]) -> String;

    fn cancel(&self);

    fn save_slot(&self, _slot_id: usize, _path: &Path) -> Result<(usize, usize, f64), EngineError> {
        Err(EngineError::InvalidRequest(
            "slot save/restore is not supported by this engine".to_string(),
        ))
    }

    fn restore_slot(
        &self,
        _slot_id: usize,
        _path: &Path,
    ) -> Result<(usize, usize, f64), EngineError> {
        Err(EngineError::InvalidRequest(
            "slot save/restore is not supported by this engine".to_string(),
        ))
    }

    fn erase_slot(&self, _slot_id: usize) -> Result<usize, EngineError> {
        Ok(0)
    }

    /// E6: the engine constrains output to `SamplingParams::json_schema`. Engines that do not say so get a 400 for
    /// `response_format: json_schema` instead of an unconstrained answer.
    fn supports_json_schema(&self) -> bool {
        false
    }
}

/// What the mock engine saw for a `GENI` request: image keys, resized `(w, h)` dimensions, and raw RGB frame bytes.
pub type MockImages = (Vec<String>, Vec<(u32, u32)>, Vec<u8>);

#[derive(Clone, Debug)]
struct MockState {
    turn: usize,
    last_prompt: Vec<u32>,
    /// Multi-conversation prefix cache history (snapshots of prompt and prompt+reply).
    cache_snapshots: Vec<Vec<u32>>,
    saved_slots: HashMap<PathBuf, Vec<u32>>,
}

/// Configurable in-process mock engine (`ScriptedMockEngine`) supporting:
/// - Multi-turn scripted token streams (each request gets the next script and the last repeats, as in `serve/server.py`)
/// - Tool-call responses (Qwen XML, JSON, and GLM `<arg_key>` formats)
/// - `<think>...</think>` reasoning responses
/// - Prompt cache hits (`cache_n` via prefix matching across cached conversation snapshots or explicit override)
/// - Echoed prompts (`echo_prompt`)
/// - `ignore_eos` (runs through `<|im_end|>` up to `max_tokens`)
/// - `cache_prompt: false` (forces `cache_n = 0`)
/// - Speculative draft counts (`draft_n`, `draft_accepted`)
/// - Full stdio engine protocol simulation (`run_stdio_loop`: `INFO`, `READY`, `GEN`, `PP`, `RESUME`, `T`, `DONE`, `STOP`, `QUIT`).
pub struct ScriptedMockEngine {
    tok: ByteTokenizer,
    max_context: AtomicUsize,
    loaded: AtomicBool,
    scripts: Mutex<Vec<Vec<u32>>>,
    raw_scripts: Mutex<Vec<String>>,
    echo_prompt: AtomicBool,
    fixed_cache_n: Mutex<Option<usize>>,
    fixed_drafts: Mutex<Option<(usize, usize)>>,
    delay: Duration,
    cancelled: AtomicBool,
    state: Mutex<MockState>,
    /// E1/E2 support advertised (`INFO logprobs=1 score=1`) and served with deterministic mock values.
    logprobs_on: AtomicBool,
    score_on: AtomicBool,
    /// E6 tests: advertise json_schema support, and the last schema a request carried.
    json_schema_ok: AtomicBool,
    last_json_schema: Mutex<Option<String>>,
    last_images: Mutex<Option<MockImages>>,
}

/// The mock's deterministic logprobs for generated step `step` (0-based) choosing `tok`: the token is the top-1.
pub fn mock_token_logprob(step: usize, tok: u32, k: usize) -> TokenLogprob {
    let lp = -0.05 * ((step % 7) as f32) - 0.01;
    let mut top = Vec::with_capacity(k);
    for j in 0..k {
        if j == 0 {
            top.push((tok, lp));
        } else {
            top.push((tok.wrapping_add(j as u32), lp - j as f32));
        }
    }
    TokenLogprob { logprob: lp, top }
}

impl Default for ScriptedMockEngine {
    fn default() -> Self {
        Self::new(ByteTokenizer::new())
    }
}

impl ScriptedMockEngine {
    pub fn new(tok: ByteTokenizer) -> Self {
        Self::with_tokenizer(
            tok,
            vec!["Thinking about it.</think>\n\nHello from the mock engine.".to_string()],
            32768,
        )
    }

    pub fn with_scripts(scripts: Vec<String>) -> Self {
        Self::with_tokenizer(ByteTokenizer::new(), scripts, 32768)
    }

    pub fn with_tokenizer(tok: ByteTokenizer, scripts: Vec<String>, max_context: usize) -> Self {
        let scripts = if scripts.is_empty() {
            vec!["Thinking about it.</think>\n\nHello from the mock engine.".to_string()]
        } else {
            scripts
        };
        let end = tok.encode("<|im_end|>", true);
        let encoded = scripts
            .iter()
            .map(|s| {
                let mut ids = tok.encode(s, true);
                ids.extend_from_slice(&end);
                ids
            })
            .collect();
        Self {
            tok,
            max_context: AtomicUsize::new(max_context),
            loaded: AtomicBool::new(true),
            scripts: Mutex::new(encoded),
            raw_scripts: Mutex::new(scripts),
            echo_prompt: AtomicBool::new(false),
            fixed_cache_n: Mutex::new(None),
            fixed_drafts: Mutex::new(None),
            delay: Duration::ZERO,
            cancelled: AtomicBool::new(false),
            state: Mutex::new(MockState {
                turn: 0,
                last_prompt: Vec::new(),
                cache_snapshots: Vec::new(),
                saved_slots: HashMap::new(),
            }),
            logprobs_on: AtomicBool::new(false),
            score_on: AtomicBool::new(false),
            json_schema_ok: AtomicBool::new(false),
            last_json_schema: Mutex::new(None),
            last_images: Mutex::new(None),
        }
    }

    /// Advertise and serve E1 logprobs (mock values, see [`mock_token_logprob`]).
    pub fn set_logprobs_support(&self, on: bool) {
        self.logprobs_on.store(on, Ordering::Relaxed);
    }

    /// Advertise and serve E2 scoring (mock values: position i = `mock_token_logprob(i, id, k)`).
    pub fn set_score_support(&self, on: bool) {
        self.score_on.store(on, Ordering::Relaxed);
    }

    pub fn set_json_schema_support(&self, on: bool) {
        self.json_schema_ok.store(on, Ordering::Relaxed);
    }

    /// The `json_schema` of the last generate request (E6 tests).
    pub fn last_json_schema(&self) -> Option<String> {
        self.last_json_schema.lock().unwrap().clone()
    }

    pub fn set_max_context(&self, ctx: usize) {
        self.max_context.store(ctx.max(1), Ordering::Relaxed);
    }

    pub fn set_scripts(&self, scripts: Vec<String>) {
        let end = self.tok.encode("<|im_end|>", true);
        let encoded = scripts
            .iter()
            .map(|s| {
                let mut ids = self.tok.encode(s, true);
                ids.extend_from_slice(&end);
                ids
            })
            .collect();
        *self.scripts.lock().unwrap() = encoded;
        *self.raw_scripts.lock().unwrap() = scripts;
        self.state.lock().unwrap().turn = 0;
    }

    pub fn set_echo_prompt(&self, echo: bool) {
        self.echo_prompt.store(echo, Ordering::Relaxed);
    }

    pub fn set_fixed_cache_n(&self, cache_n: Option<usize>) {
        *self.fixed_cache_n.lock().unwrap() = cache_n;
    }

    pub fn set_fixed_drafts(&self, drafts: Option<(usize, usize)>) {
        *self.fixed_drafts.lock().unwrap() = drafts;
    }

    pub fn with_delay(mut self, delay: Duration) -> Self {
        self.delay = delay;
        self
    }

    /// The last request's image keys, resized `(w, h)` dimensions, and raw RGB frame bytes.
    pub fn last_images(&self) -> Option<MockImages> {
        self.last_images.lock().unwrap().clone()
    }

    pub fn last_prompt(&self) -> Vec<u32> {
        self.state.lock().unwrap().last_prompt.clone()
    }

    fn compute_reused(prompt_ids: &[u32], snapshots: &[Vec<u32>]) -> usize {
        if prompt_ids.len() <= 1 {
            return 0;
        }
        let max_reused = prompt_ids.len() - 1;
        let mut best = 0usize;
        for snap in snapshots {
            let common = prompt_ids
                .iter()
                .zip(snap.iter())
                .take_while(|(a, b)| a == b)
                .count();
            best = best.max(common.min(max_reused));
        }
        best
    }

    fn record_snapshot(state: &mut MockState, seq: Vec<u32>) {
        if seq.is_empty() {
            return;
        }
        if !state.cache_snapshots.iter().any(|s| s == &seq) {
            if state.cache_snapshots.len() >= 32 {
                state.cache_snapshots.remove(0);
            }
            state.cache_snapshots.push(seq);
        }
    }

    /// Run a Strata/Talus stdio engine protocol loop over `reader` and `writer`.
    /// Useful both for testing `StdioSubprocessEngine` and for running `talus-server --mock-stdio-worker`
    /// as the backend engine executable for `serve/server.py --engine strata`!
    pub fn run_stdio_loop<R: BufRead, W: Write>(
        &self,
        mut reader: R,
        mut writer: W,
    ) -> std::io::Result<()> {
        let ctx = self.max_context();
        writeln!(
            writer,
            "INFO version=0.1.44 arena_mib=1024 vram_free_mib=8192 slot_cache=1"
        )?;
        if self.logprobs_on.load(Ordering::Relaxed) || self.score_on.load(Ordering::Relaxed) {
            writeln!(
                writer,
                "INFO logprobs={} score={}",
                u8::from(self.logprobs_on.load(Ordering::Relaxed)),
                u8::from(self.score_on.load(Ordering::Relaxed))
            )?;
        }
        writeln!(writer, "READY {ctx} stop")?;
        writer.flush()?;

        let mut line = String::new();
        while reader.read_line(&mut line)? > 0 {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                line.clear();
                continue;
            }
            if trimmed == "QUIT" {
                break;
            }
            if trimmed == "STOP" {
                self.cancel();
                line.clear();
                continue;
            }
            if trimmed == "CLEAR" {
                let n = self.erase_slot(0).unwrap_or(0);
                writeln!(writer, "CLEARED {n}")?;
                writer.flush()?;
                line.clear();
                continue;
            }
            if let Some(rest) = trimmed.strip_prefix("SAVE ") {
                let path = Path::new(rest.trim());
                match self.save_slot(0, path) {
                    Ok((n, _, _)) => writeln!(writer, "SAVED {n}")?,
                    Err(e) => writeln!(writer, "ERR {e}")?,
                }
                writer.flush()?;
                line.clear();
                continue;
            }
            if let Some(rest) = trimmed.strip_prefix("RESTORE ") {
                let path = Path::new(rest.trim());
                match self.restore_slot(0, path) {
                    Ok((n, _, _)) => writeln!(writer, "RESTORED {n}")?,
                    Err(e) => writeln!(writer, "ERR {e}")?,
                }
                writer.flush()?;
                line.clear();
                continue;
            }
            if trimmed.starts_with("SCORE ") {
                match parse_score_cmd(trimmed) {
                    Ok(req) => match self.score(&req) {
                        Ok(res) => {
                            for p in &res.positions {
                                writeln!(writer, "{}", p.to_line())?;
                            }
                            writeln!(
                                writer,
                                "DONE {} {} {:.1} {:.1} stop 0 0 0",
                                0,
                                req.prompt_ids.len() + req.continuation_ids.len(),
                                res.prompt_ms,
                                res.total_ms
                            )?;
                        }
                        Err(e) => writeln!(writer, "ERR {e}")?,
                    },
                    Err(e) => writeln!(writer, "ERR {e}")?,
                }
                writer.flush()?;
                line.clear();
                continue;
            }
            if trimmed.starts_with("VRAM") {
                writeln!(
                    writer,
                    "VRAM free_mib=8192 target_mib=700 released_mib=0 evicted=0"
                )?;
                writer.flush()?;
                line.clear();
                continue;
            }
            if let Some(rest) = trimmed.strip_prefix("GEN ") {
                // crash tests: TALUS_MOCK_CRASH_FILE=<path>: while that file exists, a GEN removes it and exits 3
                if let Some(f) = std::env::var_os("TALUS_MOCK_CRASH_FILE") {
                    if std::fs::remove_file(&f).is_ok() {
                        eprintln!("mock engine: simulated crash on GEN");
                        // one token first: a crash mid-request, not one before any answer (those are sent again)
                        writeln!(writer, "T 97")?;
                        writer.flush()?;
                        std::process::exit(3);
                    }
                }
                let parts: Vec<&str> = rest.split_whitespace().collect();
                if parts.len() < 2 {
                    writeln!(writer, "ERR malformed GEN command")?;
                    writer.flush()?;
                    line.clear();
                    continue;
                }
                let max_new_tokens = parts[0].parse::<usize>().unwrap_or(64);
                let mut sampling = SamplingParams::default();
                for &kv in &parts[1..parts.len() - 1] {
                    if let Some((k, v)) = kv.split_once('=') {
                        match k {
                            "temperature" => {
                                if let Ok(val) = v.parse() {
                                    sampling.temperature = val;
                                }
                            }
                            "top_p" => {
                                if let Ok(val) = v.parse() {
                                    sampling.top_p = val;
                                }
                            }
                            "top_k" => {
                                if let Ok(val) = v.parse() {
                                    sampling.top_k = val;
                                }
                            }
                            "min_p" => {
                                if let Ok(val) = v.parse() {
                                    sampling.min_p = val;
                                }
                            }
                            "penalty_repeat" => {
                                if let Ok(val) = v.parse() {
                                    sampling.repeat_penalty = val;
                                }
                            }
                            "penalty_freq" => {
                                if let Ok(val) = v.parse() {
                                    sampling.frequency_penalty = val;
                                }
                            }
                            "penalty_present" => {
                                if let Ok(val) = v.parse() {
                                    sampling.presence_penalty = val;
                                }
                            }
                            "penalty_last_n" => {
                                if let Ok(val) = v.parse() {
                                    sampling.penalty_last_n = val;
                                }
                            }
                            "seed" => sampling.seed = v.parse().ok(),
                            "ignore_eos" => sampling.ignore_eos = v == "1" || v == "true",
                            "cache" => sampling.cache_prompt = !(v == "0" || v == "false"),
                            "ckpt" => sampling.checkpoint = !(v == "0" || v == "false"),
                            "pin" => sampling.pin_prefix_tokens = v.parse().ok(),
                            "logprobs" => sampling.logprobs = v.parse().ok(),
                            _ => {}
                        }
                    }
                }
                let ids_str = parts[parts.len() - 1];
                let prompt_ids: Vec<u32> = ids_str
                    .split(',')
                    .filter(|s| !s.is_empty())
                    .filter_map(|s| s.parse::<u32>().ok())
                    .collect();
                let req = GenerateRequest {
                    prompt_ids: prompt_ids.clone(),
                    images: None,
                    max_new_tokens,
                    sampling,
                    stop_tokens: self.tok.stop_tokens.clone(),
                    stop_strings: Vec::new(),
                };
                let cancel = Arc::new(AtomicBool::new(false));
                let mut emitted_tokens = Vec::new();
                let res = self.generate_with_logprobs(
                    &req,
                    cancel,
                    &mut |tok_id, lp| {
                        emitted_tokens.push((tok_id, lp));
                        true
                    },
                    &mut |_read, _total| {},
                );
                match res {
                    Ok(timings) => {
                        if timings.cache_n > 0 {
                            writeln!(writer, "RESUME {}", timings.cache_n)?;
                        }
                        writeln!(
                            writer,
                            "PP {} {} {:.1} 1000.0",
                            timings.prompt_n,
                            prompt_ids.len(),
                            timings.prompt_ms
                        )?;
                        for (tok_id, lp) in emitted_tokens {
                            if let Some(lp) = lp {
                                writeln!(writer, "{}", lp.to_line())?;
                            }
                            writeln!(writer, "T {tok_id}")?;
                        }
                        let draft_acc = timings.draft_accepted.unwrap_or(0);
                        let draft_off = timings.draft_n.unwrap_or(0);
                        writeln!(
                            writer,
                            "DONE {} {} {:.1} {:.1} {} {} {} {} 0 0 0 0 0.0 {}",
                            timings.predicted_n,
                            prompt_ids.len(),
                            timings.prompt_ms,
                            timings.predicted_ms,
                            timings.finish_reason,
                            draft_acc,
                            draft_off,
                            timings.cache_n,
                            timings.prompt_n
                        )?;
                        writer.flush()?;
                    }
                    Err(e) => {
                        writeln!(writer, "ERR {e}")?;
                        writer.flush()?;
                    }
                }
            }
            line.clear();
        }
        Ok(())
    }
}

impl Engine for ScriptedMockEngine {
    fn max_context(&self) -> usize {
        self.max_context.load(Ordering::Relaxed)
    }

    fn is_loaded(&self) -> bool {
        self.loaded.load(Ordering::Relaxed)
    }

    fn load(&self) -> Result<(), EngineError> {
        self.loaded.store(true, Ordering::Relaxed);
        Ok(())
    }

    fn unload(&self) -> Result<(), EngineError> {
        self.loaded.store(false, Ordering::Relaxed);
        Ok(())
    }

    fn supports_lifecycle(&self) -> bool {
        true
    }

    fn supports_json_schema(&self) -> bool {
        self.json_schema_ok.load(Ordering::Relaxed)
    }

    fn generate(
        &self,
        req: &GenerateRequest,
        cancel: Arc<AtomicBool>,
        on_token: &mut dyn FnMut(u32) -> bool,
        on_progress: &mut dyn FnMut(usize, usize),
    ) -> Result<EngineTimings, EngineError> {
        self.generate_with_logprobs(req, cancel, &mut |t, _| on_token(t), on_progress)
    }

    fn supports_logprobs(&self) -> bool {
        self.logprobs_on.load(Ordering::Relaxed)
    }

    fn supports_score(&self) -> bool {
        self.score_on.load(Ordering::Relaxed)
    }

    fn score(&self, req: &ScoreRequest) -> Result<ScoreResult, EngineError> {
        if !self.score_on.load(Ordering::Relaxed) {
            return Err(EngineError::Unsupported(
                "scoring not supported by this engine".to_string(),
            ));
        }
        let positions = req
            .continuation_ids
            .iter()
            .enumerate()
            .map(|(i, &id)| {
                let t = mock_token_logprob(i, id, req.top_k);
                ScorePosition {
                    id,
                    logprob: t.logprob,
                    rank: 1,
                    entropy: 0.5,
                    top: t.top,
                }
            })
            .collect();
        Ok(ScoreResult {
            positions,
            prompt_ms: 1.0,
            total_ms: 1.0,
        })
    }

    fn generate_with_logprobs(
        &self,
        req: &GenerateRequest,
        cancel: Arc<AtomicBool>,
        on_token: &mut dyn FnMut(u32, Option<TokenLogprob>) -> bool,
        on_progress: &mut dyn FnMut(usize, usize),
    ) -> Result<EngineTimings, EngineError> {
        let lp_k = req
            .sampling
            .logprobs
            .filter(|_| self.logprobs_on.load(Ordering::Relaxed));
        let lp_of = |step: usize, t: u32| lp_k.map(|k| mock_token_logprob(step, t, k));
        self.load()?;
        self.cancelled.store(false, Ordering::Relaxed);
        let prompt_len = req.prompt_ids.len();

        let (script_tokens, reused) = {
            let scripts = self.scripts.lock().unwrap();
            let mut st = self.state.lock().unwrap();
            st.last_prompt = req.prompt_ids.clone();
            *self.last_images.lock().unwrap() = req
                .images
                .as_deref()
                .map(|im| (im.keys.clone(), im.sizes.clone(), im.frame.clone()));
            *self.last_json_schema.lock().unwrap() = req.sampling.json_schema.clone();

            let fixed = *self.fixed_cache_n.lock().unwrap();
            let reused = if !req.sampling.cache_prompt {
                0
            } else if let Some(c) = fixed {
                c.min(prompt_len.saturating_sub(1))
            } else {
                Self::compute_reused(&req.prompt_ids, &st.cache_snapshots)
            };

            let tokens = if self.echo_prompt.load(Ordering::Relaxed) {
                let mut t = req.prompt_ids.clone();
                t.push(ID_IM_END);
                t
            } else if std::env::var_os("TALUS_MOCK_SAMPLED").is_some()
                && req.sampling.temperature > 0.0
            {
                // seed tests: sampled replies with the real engines' seed rule (> 0 seeds, else the clock)
                let mut x: u64 = match req.sampling.seed {
                    Some(s) if s > 0 => s as u64,
                    _ => std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_nanos() as u64)
                        .unwrap_or(1),
                } | 1;
                let mut t = Vec::with_capacity(33);
                for _ in 0..32 {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    t.push(97 + (x % 26) as u32);
                }
                t.push(ID_IM_END);
                t
            } else {
                let idx = st.turn.min(scripts.len().saturating_sub(1));
                if scripts.len() > 1 {
                    st.turn += 1;
                }
                scripts.get(idx).cloned().unwrap_or_else(|| vec![ID_IM_END])
            };
            (tokens, reused)
        };

        let prompt_n = prompt_len.saturating_sub(reused);
        let prompt_ms = ((prompt_n as f64) * 0.05).max(1.0);
        on_progress(prompt_len, prompt_len);

        let mut predicted_n = 0usize;
        let mut finish_reason = "length".to_string();
        let mut generated_ids: Vec<u32> = Vec::new();
        let t0 = Instant::now();

        if req.sampling.ignore_eos {
            // Strip stop tokens and repeat filler tokens until `max_new_tokens` is reached.
            let non_eos: Vec<u32> = script_tokens
                .iter()
                .copied()
                .filter(|&id| !self.tok.is_stop_token(id) && !req.stop_tokens.contains(&id))
                .collect();
            let filler = if non_eos.is_empty() {
                vec![u32::from(b'x')]
            } else {
                non_eos
            };
            for i in 0..req.max_new_tokens {
                if cancel.load(Ordering::Relaxed) || self.cancelled.load(Ordering::Relaxed) {
                    finish_reason = "cancel".to_string();
                    break;
                }
                if !self.delay.is_zero() {
                    thread::sleep(self.delay);
                }
                let tok_id = filler[i % filler.len()];
                predicted_n += 1;
                generated_ids.push(tok_id);
                if !on_token(tok_id, lp_of(predicted_n - 1, tok_id)) {
                    finish_reason = "stop".to_string();
                    break;
                }
            }
        } else {
            for &tok_id in script_tokens.iter().take(req.max_new_tokens) {
                if cancel.load(Ordering::Relaxed) || self.cancelled.load(Ordering::Relaxed) {
                    finish_reason = "cancel".to_string();
                    break;
                }
                if !self.delay.is_zero() {
                    thread::sleep(self.delay);
                }
                if self.tok.is_stop_token(tok_id) || req.stop_tokens.contains(&tok_id) {
                    finish_reason = "stop".to_string();
                    break;
                }
                predicted_n += 1;
                generated_ids.push(tok_id);
                if !on_token(tok_id, lp_of(predicted_n - 1, tok_id)) {
                    finish_reason = "stop".to_string();
                    break;
                }
            }
        }

        if req.sampling.checkpoint {
            let mut st = self.state.lock().unwrap();
            // Save system-prompt boundary snapshot if `<|im_end|>\n` appears in prompt_ids
            if let Some(pos) = req.prompt_ids.iter().position(|&id| id == ID_IM_END) {
                let end_idx = (pos + 2).min(req.prompt_ids.len());
                Self::record_snapshot(&mut st, req.prompt_ids[..end_idx].to_vec());
            }
            if let Some(pin) = req.sampling.pin_prefix_tokens {
                if pin > 0 && pin <= req.prompt_ids.len() {
                    Self::record_snapshot(&mut st, req.prompt_ids[..pin].to_vec());
                }
            }
            Self::record_snapshot(&mut st, req.prompt_ids.clone());
            let mut full = req.prompt_ids.clone();
            full.extend_from_slice(&generated_ids);
            Self::record_snapshot(&mut st, full);
        }

        let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0).max(1.0);
        let fixed_drafts = *self.fixed_drafts.lock().unwrap();
        let (draft_n, draft_accepted) = if let Some((dn, da)) = fixed_drafts {
            (Some(dn), Some(da))
        } else if predicted_n > 0 {
            let dn = (predicted_n / 2).max(1);
            let da = (dn * 2 / 3).max(1).min(dn);
            (Some(dn), Some(da))
        } else {
            (Some(0), Some(0))
        };

        Ok(EngineTimings {
            cache_n: reused,
            prompt_n,
            prompt_ms,
            predicted_n,
            predicted_ms: elapsed_ms,
            draft_n,
            draft_accepted,
            vision_ms: req.images.as_deref().map(|im| im.prep_ms().max(0.1)),
            finish_reason,
        })
    }

    fn tokenize(&self, text: &str, parse_special: bool) -> Vec<u32> {
        self.tok.encode(text, parse_special)
    }

    fn detokenize(&self, ids: &[u32]) -> String {
        self.tok.decode(ids)
    }

    fn cancel(&self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }

    fn save_slot(&self, _slot_id: usize, path: &Path) -> Result<(usize, usize, f64), EngineError> {
        let mut st = self.state.lock().unwrap();
        let tokens = st.last_prompt.clone();
        let count = tokens.len();
        let content: String = tokens
            .iter()
            .map(|id| id.to_string())
            .collect::<Vec<_>>()
            .join(",");
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        std::fs::write(path, content.as_bytes())
            .map_err(|e| EngineError::InvalidRequest(format!("cannot save slot: {e}")))?;
        let n_written = content.len();
        st.saved_slots.insert(path.to_path_buf(), tokens);
        Ok((count, n_written, 1.0))
    }

    fn restore_slot(
        &self,
        _slot_id: usize,
        path: &Path,
    ) -> Result<(usize, usize, f64), EngineError> {
        let raw = std::fs::read_to_string(path).map_err(|_| {
            EngineError::InvalidRequest(format!(
                "no saved session named {:?}",
                path.file_name().unwrap_or_default()
            ))
        })?;
        let n_read = raw.len();
        let tokens: Vec<u32> = raw
            .trim()
            .split(',')
            .filter(|s| !s.is_empty())
            .filter_map(|s| s.parse::<u32>().ok())
            .collect();
        let count = tokens.len();
        let mut st = self.state.lock().unwrap();
        st.last_prompt = tokens.clone();
        Self::record_snapshot(&mut st, tokens);
        Ok((count, n_read, 1.0))
    }

    fn erase_slot(&self, _slot_id: usize) -> Result<usize, EngineError> {
        let mut st = self.state.lock().unwrap();
        let n = st.cache_snapshots.len();
        st.cache_snapshots.clear();
        st.last_prompt.clear();
        Ok(n)
    }
}

/// Parse `SCORE <top_k> <prompt ids>|<continuation ids>` (the mock engine's side of E2).
fn parse_score_cmd(line: &str) -> Result<ScoreRequest, String> {
    let rest = line
        .strip_prefix("SCORE ")
        .ok_or_else(|| "malformed SCORE command".to_string())?;
    let (k, ids) = rest
        .trim()
        .split_once(' ')
        .ok_or_else(|| "malformed SCORE command".to_string())?;
    let top_k = k
        .parse::<usize>()
        .map_err(|_| "malformed SCORE top_k".to_string())?;
    let (p, c) = ids
        .split_once('|')
        .ok_or_else(|| "malformed SCORE ids".to_string())?;
    let parse = |s: &str| -> Vec<u32> {
        s.split(',')
            .filter_map(|x| x.trim().parse::<u32>().ok())
            .collect()
    };
    Ok(ScoreRequest {
        prompt_ids: parse(p),
        continuation_ids: parse(c),
        top_k,
    })
}

#[cfg(feature = "mixed_batch")]
/// Events routed to a single batch slot by the background stdout demuxer.
#[derive(Debug)]
enum SlotEvent {
    Token(u32),
    Done {
        #[allow(dead_code)]
        produced: usize,
        finish: String,
        ms: f64,
    },
    Eof,
}

#[cfg(feature = "mixed_batch")]
/// Child stdout reader: direct `BufReader` for 1-slot engines, or background-demuxed channels for `--batch N >= 2`.
enum StdoutChannel {
    Direct(BufReader<ChildStdout>),
    Demuxed {
        ctl_rx: mpsc::Receiver<Option<String>>,
        slot_rxs: Vec<Arc<Mutex<mpsc::Receiver<SlotEvent>>>>,
    },
}

#[cfg(feature = "mixed_batch")]
impl StdoutChannel {
    /// Read one control-plane line (blocking). Returns `Ok(None)` on EOF.
    fn read_ctl_line(&mut self) -> Result<Option<String>, EngineError> {
        match self {
            StdoutChannel::Direct(r) => {
                let mut line = String::new();
                let n = r.read_line(&mut line).map_err(|e| {
                    EngineError::EngineDied(format!("engine stdout read failed: {e}"))
                })?;
                if n == 0 {
                    Ok(None)
                } else {
                    Ok(Some(line))
                }
            }
            StdoutChannel::Demuxed { ctl_rx, .. } => match ctl_rx.recv() {
                Ok(Some(line)) => Ok(Some(line)),
                Ok(None) | Err(_) => Ok(None),
            },
        }
    }

    /// Read one control-plane line with a timeout (only meaningful in `Demuxed` mode; `Direct` blocks).
    /// Returns `Ok(Some(Some(line)))` on line, `Ok(Some(None))` on EOF, `Ok(None)` on timeout.
    fn read_ctl_line_timeout(
        &mut self,
        timeout: Duration,
    ) -> Result<Option<Option<String>>, EngineError> {
        match self {
            StdoutChannel::Direct(_) => self.read_ctl_line().map(Some),
            StdoutChannel::Demuxed { ctl_rx, .. } => match ctl_rx.recv_timeout(timeout) {
                Ok(line) => Ok(Some(line)),
                Err(mpsc::RecvTimeoutError::Timeout) => Ok(None),
                Err(mpsc::RecvTimeoutError::Disconnected) => Ok(Some(None)),
            },
        }
    }

    fn slot_rx(&self, slot: usize) -> Option<Arc<Mutex<mpsc::Receiver<SlotEvent>>>> {
        match self {
            StdoutChannel::Direct(_) => None,
            StdoutChannel::Demuxed { slot_rxs, .. } => slot_rxs.get(slot).cloned(),
        }
    }
}

#[cfg(feature = "mixed_batch")]
/// Spawn the background stdout demuxer thread for multi-slot (`batch_slots >= 2`) engines.
fn spawn_stdout_demux(mut reader: BufReader<ChildStdout>, n_slots: usize) -> StdoutChannel {
    let (ctl_tx, ctl_rx) = mpsc::channel::<Option<String>>();
    let mut slot_txs = Vec::with_capacity(n_slots);
    let mut slot_rxs = Vec::with_capacity(n_slots);
    for _ in 0..n_slots {
        let (tx, rx) = mpsc::channel::<SlotEvent>();
        slot_txs.push(tx);
        slot_rxs.push(Arc::new(Mutex::new(rx)));
    }
    let spawned = thread::Builder::new()
        .name("engine-stdout-demux".to_string())
        .spawn(move || {
            let mut line = String::new();
            loop {
                line.clear();
                match reader.read_line(&mut line) {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {
                        let trimmed = line.trim();
                        if let Some(rest) = trimmed.strip_prefix("BT ") {
                            let mut f = rest.split_whitespace();
                            if let (Some(sb), Some(st)) = (f.next(), f.next()) {
                                if let (Ok(slot), Ok(tok)) =
                                    (sb.parse::<usize>(), st.parse::<u32>())
                                {
                                    if let Some(tx) = slot_txs.get(slot) {
                                        let _ = tx.send(SlotEvent::Token(tok));
                                    }
                                    continue;
                                }
                            }
                        } else if let Some(rest) = trimmed.strip_prefix("BDONE ") {
                            let f: Vec<&str> = rest.split_whitespace().collect();
                            if let Some(slot) = f.first().and_then(|s| s.parse::<usize>().ok()) {
                                let produced =
                                    f.get(1).and_then(|s| s.parse::<usize>().ok()).unwrap_or(0);
                                let finish = f.get(2).copied().unwrap_or("stop").to_string();
                                let ms =
                                    f.get(3).and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
                                if let Some(tx) = slot_txs.get(slot) {
                                    let _ = tx.send(SlotEvent::Done {
                                        produced,
                                        finish,
                                        ms,
                                    });
                                }
                                continue;
                            }
                        }
                        if ctl_tx.send(Some(line.clone())).is_err() {
                            break;
                        }
                    }
                }
            }
            let _ = ctl_tx.send(None);
            for tx in &slot_txs {
                let _ = tx.send(SlotEvent::Eof);
            }
        });
    if let Err(e) = spawned {
        eprintln!("[talus-server] warning: cannot start stdout demux thread: {e}");
    }
    StdoutChannel::Demuxed { ctl_rx, slot_rxs }
}

#[cfg(feature = "mixed_batch")]
/// Multi-slot pool bookkeeping (guarded by `Mutex<SlotPool>` + `Condvar`).
struct SlotPool {
    busy: Vec<bool>,
    held_prefix: Vec<Vec<u32>>,
    last_used: Vec<u64>,
    live: Vec<SlotInfo>,
    use_seq: u64,
    /// Number of requests currently waiting to enter the control plane or waiting for a free slot.
    waiting: usize,
}

#[cfg(feature = "mixed_batch")]
impl SlotPool {
    fn new(n_slots: usize) -> Self {
        let live = (0..n_slots)
            .map(|id| SlotInfo {
                id,
                ..SlotInfo::default()
            })
            .collect();
        Self {
            busy: vec![false; n_slots],
            held_prefix: vec![Vec::new(); n_slots],
            last_used: vec![0; n_slots],
            live,
            use_seq: 0,
            waiting: 0,
        }
    }

    fn busy_count(&self) -> usize {
        self.busy.iter().filter(|&&b| b).count()
    }

    /// Pick a free slot: longest common prefix match with `prompt`, else least-recently used.
    fn pick_slot(&self, prompt: &[u32]) -> Option<usize> {
        let mut best_match: Option<(usize, usize)> = None; // (slot, common_prefix_len)
        let mut lru: Option<(usize, u64)> = None;
        for (i, &is_busy) in self.busy.iter().enumerate() {
            if is_busy {
                continue;
            }
            let held = &self.held_prefix[i];
            if !held.is_empty() {
                let common = held
                    .iter()
                    .zip(prompt.iter())
                    .take_while(|(a, b)| a == b)
                    .count();
                if common > 0 && best_match.is_none_or(|(_, bl)| common > bl) {
                    best_match = Some((i, common));
                }
            }
            if lru.is_none_or(|(_, lu)| self.last_used[i] < lu) {
                lru = Some((i, self.last_used[i]));
            }
        }
        best_match.map(|(i, _)| i).or_else(|| lru.map(|(i, _)| i))
    }

    fn mark_busy(&mut self, slot: usize, n_prompt: usize) {
        self.busy[slot] = true;
        self.held_prefix[slot].clear();
        self.live[slot] = SlotInfo {
            id: slot,
            is_processing: true,
            n_prompt,
            n_decoded: 0,
            cache_n: 0,
            t_start: Some(crate::json::unix_timestamp_secs().max(0) as u64),
        };
    }

    fn mark_free(&mut self, slot: usize, held: Vec<u32>) {
        self.use_seq += 1;
        self.last_used[slot] = self.use_seq;
        self.busy[slot] = false;
        self.held_prefix[slot] = held;
        self.live[slot].is_processing = false;
        self.live[slot].t_start = None;
    }

    fn reset_all(&mut self) {
        for i in 0..self.busy.len() {
            self.busy[i] = false;
            self.held_prefix[i].clear();
            self.live[i].is_processing = false;
            self.live[i].t_start = None;
        }
    }
}

struct SubprocessHandle {
    child: Child,
    stdin: Arc<Mutex<EngineStdin>>,
    #[cfg(not(feature = "mixed_batch"))]
    stdout: BufReader<ChildStdout>,
    #[cfg(feature = "mixed_batch")]
    stdout: StdoutChannel,
    /// Keeps the engine's keeper thread alive (see [`spawn_kept`]); declared last, so it drops after `child`.
    _keeper: std::sync::mpsc::Sender<()>,
}

/// The engine's stdin; `close` sends EOF (the 27B serve loop has no QUIT command and ends at EOF).
pub(crate) struct EngineStdin(Option<ChildStdin>);

impl EngineStdin {
    fn close(&mut self) {
        self.0 = None;
    }

    fn open(&mut self) -> std::io::Result<&mut ChildStdin> {
        self.0
            .as_mut()
            .ok_or_else(|| std::io::Error::from(std::io::ErrorKind::BrokenPipe))
    }
}

impl Write for EngineStdin {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.open()?.write(buf)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.open()?.flush()
    }
}

/// Spawn `cmd` from a dedicated thread that lives as long as the returned sender. The child is started with
/// PR_SET_PDEATHSIG, which fires when the spawning THREAD exits, not the process: a respawn from a short-lived HTTP
/// connection thread got SIGTERM as soon as that request ended. The keeper thread ends when the sender is dropped,
/// which happens only after the child has been stopped and reaped (or when talus-server exits).
fn spawn_kept(mut cmd: Command) -> std::io::Result<(Child, std::sync::mpsc::Sender<()>)> {
    let (child_tx, child_rx) = std::sync::mpsc::channel();
    let (keep_tx, keep_rx) = std::sync::mpsc::channel::<()>();
    thread::Builder::new()
        .name("engine-keeper".to_string())
        .spawn(move || {
            let _ = child_tx.send(cmd.spawn());
            // blocks until the handle (and its sender) is dropped
            let _ = keep_rx.recv();
        })?;
    let child = child_rx
        .recv()
        .map_err(|_| std::io::Error::other("engine keeper thread ended before spawning"))??;
    Ok((child, keep_tx))
}

/// Subprocess engine that spawns an external executable speaking the Strata/Talus stdio protocol:
/// `INFO ...`, `READY <ctx> [stop]`, `GEN <max_new> [keys] <ids>`, `PP`, `RESUME`, `T`, `DONE`, `STOP`, `QUIT`.
pub struct StdioSubprocessEngine {
    exe: PathBuf,
    args: Vec<String>,
    env: Vec<(String, String)>,
    cwd: Option<PathBuf>,
    log: Option<PathBuf>,
    default_ctx: usize,
    tok: ByteTokenizer,
    max_context: usize,
    stop_token: Option<u32>,
    info: HashMap<String, String>,
    /// Number of concurrent batch slots announced via `INFO batch_slots=N` (1 = solo only).
    #[cfg(feature = "mixed_batch")]
    batch_slots: usize,
    /// Whether the engine supports restoring a slot's KV cache back to the solo path (`INFO slot_cache=1`).
    #[cfg(feature = "mixed_batch")]
    slot_cache: bool,
    /// Multi-slot pool state (used when `batch_slots >= 2`).
    #[cfg(feature = "mixed_batch")]
    slot_pool: Mutex<SlotPool>,
    #[cfg(feature = "mixed_batch")]
    slot_cv: Condvar,
    /// T21-U50 guard: generated tokens that continuation legs re-read through the prompt path (should stay 0).
    #[cfg(feature = "mixed_batch")]
    reread_generated: AtomicUsize,
    /// The running engine process; None after `unload` until the next `load` or request.
    /// In batch mode (`batch_slots >= 2`), this mutex serializes ONLY control-plane operations (prompt read /
    /// `GEN` / `BGEN` admission / `SAVE` / `SCORE`), NOT decoding slots!
    proc: Mutex<Option<SubprocessHandle>>,
    /// Pid of the running process, 0 while unloaded.
    pid: std::sync::atomic::AtomicU32,
    /// The running process's stdin for `STOP` while a request holds `proc`.
    stdin_cancel: Mutex<Option<Arc<Mutex<EngineStdin>>>>,
    /// The engine's last stderr lines (filled by the stderr tee; read when it crashes).
    stderr_tail: Arc<Mutex<std::collections::VecDeque<String>>>,
    crash: Mutex<CrashState>,
    /// Active requests inside the engine (control-plane + decoding batch slots).
    busy: AtomicUsize,
}

#[cfg(feature = "mixed_batch")]
/// T21-U50 guard: how many already-generated tokens a continuation leg (a request's prompt plus its tokens so far, sent again
/// after a promotion / demotion / re-admission) read through the prompt path instead of resuming from the engine's state.
/// `orig` = the request's own prompt, `prompt_tokens` / `reused` = the leg's DONE fields. The leg's last token is always read
/// (it was emitted but not fed), so a healthy continuation gives 0. More means the slot's history did not prefix the leg and
/// the generated tokens went through prefill numerics: greedy output can change (the cause of the the desktop divergences).
pub fn generated_reread(orig: usize, prompt_tokens: usize, reused: usize) -> usize {
    if prompt_tokens <= orig {
        return 0;
    }
    prompt_tokens
        .saturating_sub(reused.max(orig))
        .saturating_sub(1)
}

#[cfg(feature = "mixed_batch")]
fn join_u32_csv(ids: &[u32]) -> String {
    ids.iter()
        .map(|id| id.to_string())
        .collect::<Vec<_>>()
        .join(",")
}

#[cfg(feature = "mixed_batch")]
fn send_bstop(stdin: &Arc<Mutex<EngineStdin>>, slot: usize) {
    if let Ok(mut s) = stdin.lock() {
        let _ = writeln!(s, "BSTOP {slot}");
        let _ = s.flush();
    }
}

/// Prefix of the error when the command could not be written: the engine never saw the request, so it can be sent again
/// to the restarted engine. (Later failures are not retried: the engine may have started generating.)
const STDIN_WRITE_FAILED: &str = "engine stdin write failed";
/// The pipe took the command and the engine exited at once without a word: it was killed just before, usually (seen on
/// Flash-Next, whose 91 threads take a moment to go). The client has seen nothing of this request, so it is sent once more.
/// A prompt that itself crashes the engine this fast must not reach the cap sooner for it: a death on the resend costs no
/// entry in the restart window (`free_restart`). An exit later than `RESEND_WINDOW` is an ordinary crash, with no resend.
const ENDED_BEFORE_ANSWERING: &str = "the engine process ended before answering";

const RESEND_WINDOW: Duration = Duration::from_secs(2);

fn never_reached_engine(err: Option<&EngineError>) -> bool {
    matches!(err, Some(EngineError::EngineDied(m))
        if m.starts_with(STDIN_WRITE_FAILED) || m == ENDED_BEFORE_ANSWERING)
}

/// Prefix of the error a request gets while the engine is down (the server answers 503 `engine_down`).
pub const ENGINE_DOWN: &str = "the engine is down";

/// At most this many automatic restarts within [`RESTART_WINDOW`]; one more crash and the engine stays down.
pub const MAX_RESTARTS: usize = 3;
pub const RESTART_WINDOW: Duration = Duration::from_secs(600);
/// Least time from a crash to its restart, so a crash loop does not spend the whole cap in an instant.
pub const RESTART_DELAY: Duration = Duration::from_secs(2);
/// Longest wait for a dying engine to finish exiting (its GPU memory is torn down before it can be waited for).
const EXIT_WAIT: Duration = Duration::from_secs(60);
/// Stderr lines kept for a crash report.
const STDERR_TAIL_LINES: usize = 20;

#[derive(Default)]
struct CrashState {
    crashes: u64,
    restarts_total: u64,
    /// When the automatic restarts within the window happened.
    restarts: std::collections::VecDeque<Instant>,
    /// The process crashed and has not been restarted yet.
    pending_restart: bool,
    crashed_at: Option<Instant>,
    /// An automatic restart is starting the engine.
    restarting: bool,
    /// Stopped for good (`shutdown`): nothing restarts it.
    stopped: bool,
    /// The engine died on a request's one resend: that request already paid for a restart, so the next is not counted
    /// against the cap.
    free_restart: bool,
    down: Option<String>,
    last_crash: Option<String>,
}

impl CrashState {
    /// Crash-loop cap: with MAX_RESTARTS automatic restarts already used within RESTART_WINDOW, the engine stays down.
    /// Returns the reason once down.
    fn trip_if_over_cap(&mut self) -> Option<String> {
        if let Some(ref why) = self.down {
            return Some(why.clone());
        }
        if self.free_restart {
            return None;
        }
        let now = Instant::now();
        while self
            .restarts
            .front()
            .is_some_and(|t| now.duration_since(*t) > RESTART_WINDOW)
        {
            self.restarts.pop_front();
        }
        if self.restarts.len() < MAX_RESTARTS {
            return None;
        }
        let why = format!(
            "crashed again after {} restarts in {} min, not restarting (POST /load or a server restart tries again); \
             last crash: {}",
            self.restarts.len(),
            RESTART_WINDOW.as_secs() / 60,
            self.last_crash.as_deref().unwrap_or("?")
        );
        eprintln!("[talus-server] engine down: {why}");
        self.down = Some(why.clone());
        Some(why)
    }
}

/// Holds `busy` up for one request inside the engine.
struct BusyGuard<'a>(&'a AtomicUsize);

impl Drop for BusyGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// What an engine announces before `READY`.
struct Ready {
    max_context: usize,
    stop_token: Option<u32>,
    info: HashMap<String, String>,
}

impl StdioSubprocessEngine {
    pub fn spawn(
        exe: impl AsRef<Path>,
        args: &[String],
        env: &[(String, String)],
        default_ctx: usize,
    ) -> Result<Self, EngineError> {
        Self::spawn_with_cwd(exe, args, env, None, default_ctx)
    }

    pub fn spawn_with_cwd(
        exe: impl AsRef<Path>,
        args: &[String],
        env: &[(String, String)],
        cwd: Option<&Path>,
        default_ctx: usize,
    ) -> Result<Self, EngineError> {
        Self::spawn_with_log(exe, args, env, cwd, None, default_ctx)
    }

    /// As [`Self::spawn_with_cwd`], and with `log` set the engine's stderr is also appended to that file (the run
    /// config's `"log"`, talus#58). The file is opened for append (created if missing) before the engine starts; the
    /// stderr passthrough to talus-server's own stderr stays. A log that cannot be opened is a warning, not an error.
    pub fn spawn_with_log(
        exe: impl AsRef<Path>,
        args: &[String],
        env: &[(String, String)],
        cwd: Option<&Path>,
        log: Option<&Path>,
        default_ctx: usize,
    ) -> Result<Self, EngineError> {
        let exe_path = exe.as_ref().to_path_buf();
        let stderr_tail = Arc::new(Mutex::new(std::collections::VecDeque::new()));
        let (handle, ready) =
            Self::start(&exe_path, args, env, cwd, log, default_ctx, &stderr_tail)?;
        let mut tok = ByteTokenizer::new();
        tok.stop_tokens = ready.stop_token.into_iter().collect();
        #[cfg(feature = "mixed_batch")]
        let batch_slots = ready
            .info
            .get("batch_slots")
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(1)
            .max(1);
        #[cfg(feature = "mixed_batch")]
        let slot_cache = ready.info.get("slot_cache").is_some_and(|v| v == "1");
        let engine = Self {
            exe: exe_path,
            args: args.to_vec(),
            env: env.to_vec(),
            cwd: cwd.map(|p| p.to_path_buf()),
            log: log.map(|p| p.to_path_buf()),
            default_ctx,
            tok,
            max_context: ready.max_context,
            stop_token: ready.stop_token,
            info: ready.info,
            #[cfg(feature = "mixed_batch")]
            batch_slots,
            #[cfg(feature = "mixed_batch")]
            slot_cache,
            #[cfg(feature = "mixed_batch")]
            slot_pool: Mutex::new(SlotPool::new(batch_slots)),
            #[cfg(feature = "mixed_batch")]
            slot_cv: Condvar::new(),
            #[cfg(feature = "mixed_batch")]
            reread_generated: AtomicUsize::new(0),
            proc: Mutex::new(None),
            pid: std::sync::atomic::AtomicU32::new(0),
            stdin_cancel: Mutex::new(None),
            stderr_tail,
            crash: Mutex::new(CrashState::default()),
            busy: AtomicUsize::new(0),
        };
        engine.install(&mut engine.proc.lock().unwrap(), handle);
        Ok(engine)
    }

    /// Start the engine process and read its `INFO` lines up to `READY`.
    fn start(
        exe_path: &Path,
        args: &[String],
        env: &[(String, String)],
        cwd: Option<&Path>,
        log: Option<&Path>,
        default_ctx: usize,
        stderr_tail: &Arc<Mutex<std::collections::VecDeque<String>>>,
    ) -> Result<(SubprocessHandle, Ready), EngineError> {
        let log_file = log.and_then(|p| match open_engine_log(p) {
            Ok(f) => Some(f),
            Err(e) => {
                eprintln!(
                    "[talus-server] warning: cannot open engine log {}: {e}; engine stderr goes to stderr only",
                    p.display()
                );
                None
            }
        });
        let mut cmd = Command::new(exe_path);
        cmd.args(args);
        if !args
            .iter()
            .any(|a| a == "--serve" || a == "--mock-stdio-worker")
        {
            cmd.arg("--serve");
        }
        if let Some(dir) = cwd {
            cmd.current_dir(dir);
        }
        for (k, v) in env {
            cmd.env(k, v);
        }
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            // always piped: the tee keeps the last lines for a crash report (and copies to our stderr and the log)
            .stderr(Stdio::piped());
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::process::CommandExt;
            extern "C" {
                fn prctl(option: i32, arg2: usize, arg3: usize, arg4: usize, arg5: usize) -> i32;
            }
            const PR_SET_PDEATHSIG: i32 = 1;
            const SIGTERM: usize = 15;
            unsafe {
                cmd.pre_exec(|| {
                    let _ = prctl(PR_SET_PDEATHSIG, SIGTERM, 0, 0, 0);
                    Ok(())
                });
            }
        }

        let (mut child, keeper) = spawn_kept(cmd)
            .map_err(|e| EngineError::EngineDied(format!("failed to spawn {:?}: {e}", exe_path)))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| EngineError::EngineDied("missing child stdin".to_string()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| EngineError::EngineDied("missing child stdout".to_string()))?;
        if let Some(stderr) = child.stderr.take() {
            stderr_tail.lock().unwrap().clear();
            tee_engine_stderr(stderr, log_file, Arc::clone(stderr_tail));
        }
        let mut reader = BufReader::new(stdout);

        let mut max_context = default_ctx.max(1);
        let mut stop_token = None;
        let mut info = HashMap::new();
        let mut line = String::new();
        loop {
            line.clear();
            let n = reader
                .read_line(&mut line)
                .map_err(|e| EngineError::EngineDied(format!("reading engine stdout: {e}")))?;
            if n == 0 {
                return Err(EngineError::EngineDied(
                    "engine exited before READY".to_string(),
                ));
            }
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("INFO ") {
                for kv in rest.split_whitespace() {
                    if let Some((k, v)) = kv.split_once('=') {
                        info.insert(k.to_string(), v.to_string());
                    }
                }
            } else if let Some(rest) = trimmed.strip_prefix("READY") {
                let parts: Vec<&str> = rest.split_whitespace().collect();
                if let Some(first) = parts.first() {
                    if let Ok(ctx) = first.parse::<usize>() {
                        max_context = ctx;
                    }
                }
                if let Some(second) = parts.get(1) {
                    if let Ok(st) = second.parse::<u32>() {
                        stop_token = Some(st);
                    }
                }
                break;
            } else if let Some(rest) = trimmed.strip_prefix("ERR") {
                return Err(EngineError::EngineDied(rest.trim().to_string()));
            }
        }

        #[cfg(feature = "mixed_batch")]
        let batch_slots = info
            .get("batch_slots")
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(1)
            .max(1);
        #[cfg(feature = "mixed_batch")]
        let stdout_ch = if batch_slots >= 2 {
            spawn_stdout_demux(reader, batch_slots)
        } else {
            StdoutChannel::Direct(reader)
        };

        Ok((
            SubprocessHandle {
                child,
                stdin: Arc::new(Mutex::new(EngineStdin(Some(stdin)))),
                #[cfg(not(feature = "mixed_batch"))]
                stdout: reader,
                #[cfg(feature = "mixed_batch")]
                stdout: stdout_ch,
                _keeper: keeper,
            },
            Ready {
                max_context,
                stop_token,
                info,
            },
        ))
    }

    /// Make `handle` the running process.
    fn install(&self, slot: &mut Option<SubprocessHandle>, handle: SubprocessHandle) {
        *self.stdin_cancel.lock().unwrap() = Some(handle.stdin.clone());
        self.pid.store(handle.child.id(), Ordering::SeqCst);
        #[cfg(feature = "mixed_batch")]
        self.slot_pool.lock().unwrap().reset_all();
        #[cfg(feature = "mixed_batch")]
        self.slot_cv.notify_all();
        *slot = Some(handle);
    }

    /// The running process, started again first if it was unloaded. A restart must come back with the context and
    /// stop token it started with: the server sized its requests and tokenizer to them.
    fn running<'a>(
        &self,
        slot: &'a mut Option<SubprocessHandle>,
    ) -> Result<&'a mut SubprocessHandle, EngineError> {
        self.finish_exit_if_dying(slot);
        self.reap_if_crashed(slot);
        if slot.is_none() {
            let delay = {
                let mut c = self.crash.lock().unwrap();
                if let Some(ref why) = c.down {
                    return Err(EngineError::EngineDied(format!("{ENGINE_DOWN}: {why}")));
                }
                if !c.pending_restart {
                    Duration::ZERO
                } else {
                    if let Some(why) = c.trip_if_over_cap() {
                        return Err(EngineError::EngineDied(format!("{ENGINE_DOWN}: {why}")));
                    }
                    c.crashed_at.map_or(Duration::ZERO, |t| {
                        RESTART_DELAY.saturating_sub(t.elapsed())
                    })
                }
            };
            std::thread::sleep(delay);
            let was_restart = {
                let mut c = self.crash.lock().unwrap();
                let was = c.pending_restart;
                if was {
                    if !std::mem::take(&mut c.free_restart) {
                        c.restarts.push_back(Instant::now());
                    }
                    c.restarts_total += 1;
                    c.pending_restart = false;
                    c.restarting = true;
                    eprintln!(
                        "[talus-server] restarting the engine after a crash ({} of {} within {} min)",
                        c.restarts.len(),
                        MAX_RESTARTS,
                        RESTART_WINDOW.as_secs() / 60
                    );
                }
                was
            };
            let started = Self::start(
                &self.exe,
                &self.args,
                &self.env,
                self.cwd.as_deref(),
                self.log.as_deref(),
                self.default_ctx,
                &self.stderr_tail,
            )
            .and_then(|(mut handle, ready)| {
                if ready.max_context != self.max_context || ready.stop_token != self.stop_token {
                    stop_process(&mut handle, Duration::from_secs(15));
                    return Err(EngineError::EngineDied(format!(
                        "the engine came back with READY {} {:?}, it started with READY {} {:?}",
                        ready.max_context, ready.stop_token, self.max_context, self.stop_token
                    )));
                }
                Ok(handle)
            });
            {
                let mut c = self.crash.lock().unwrap();
                c.restarting = false;
                if let (true, Err(e)) = (was_restart, started.as_ref()) {
                    // a restart that does not come up counts against the cap like a crash
                    eprintln!("[talus-server] engine restart failed: {e}");
                    c.last_crash = Some(format!("restart failed: {e}"));
                    c.pending_restart = true;
                    c.crashed_at = Some(Instant::now());
                    let _ = c.trip_if_over_cap();
                }
            }
            let handle = started?;
            self.install(slot, handle);
        }
        Ok(slot.as_mut().expect("installed above"))
    }

    /// The process leader is gone and the rest of the process is being torn down: a killed engine shows this at once,
    /// but can only be waited for when its GPU memory is free, seconds later. Its stdin is already closed.
    fn dying(&self) -> bool {
        let pid = self.pid.load(Ordering::SeqCst);
        pid != 0
            && std::fs::read_to_string(format!("/proc/{pid}/stat")).is_ok_and(|stat| {
                stat.rsplit(") ")
                    .next()
                    .is_some_and(|rest| rest.starts_with(['Z', 'X']))
            })
    }

    /// A request that finds the engine dying waits for its exit instead of writing to a dead pipe (it can then restart
    /// it and be served; it used to get a 500).
    fn finish_exit_if_dying(&self, slot: &mut Option<SubprocessHandle>) {
        if self.dying() {
            self.wait_for_exit(slot, EXIT_WAIT);
        }
    }

    fn wait_for_exit(&self, slot: &mut Option<SubprocessHandle>, limit: Duration) {
        let deadline = Instant::now() + limit;
        while let Some(h) = slot.as_mut() {
            if !matches!(h.child.try_wait(), Ok(None)) || Instant::now() >= deadline {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    /// The engine process exited on its own: log it (exit status, last stderr lines), forget the handle, and mark it
    /// for a restart on the next request. A live process (or none) is left alone.
    fn reap_if_crashed(&self, slot: &mut Option<SubprocessHandle>) {
        let status = match slot.as_mut().map(|h| h.child.try_wait()) {
            Some(Ok(Some(st))) => st,
            _ => return,
        };
        let pid = slot.as_ref().map(|h| h.child.id()).unwrap_or(0);
        *slot = None;
        *self.stdin_cancel.lock().unwrap() = None;
        self.pid.store(0, Ordering::SeqCst);
        // noted before the pause below, so /health never reads "unloaded" in between
        self.crash.lock().unwrap().pending_restart = true;
        // the stderr tee may still be draining the pipe: give it a moment
        std::thread::sleep(Duration::from_millis(100));
        let tail: Vec<String> = self.stderr_tail.lock().unwrap().iter().cloned().collect();
        let report = format!(
            "engine pid {pid} exited ({status}) at unix {}; last stderr: {}",
            crate::json::unix_timestamp_secs(),
            if tail.is_empty() {
                "(none)".to_string()
            } else {
                tail.join(" | ")
            }
        );
        eprintln!("[talus-server] engine crash: {report}");
        let mut c = self.crash.lock().unwrap();
        c.crashes += 1;
        c.last_crash = Some(report);
        c.pending_restart = true;
        c.crashed_at = Some(Instant::now());
        let _ = c.trip_if_over_cap();
    }

    pub fn stop_token(&self) -> Option<u32> {
        self.stop_token
    }

    pub fn cwd(&self) -> Option<&Path> {
        self.cwd.as_deref()
    }

    pub fn info(&self) -> &HashMap<String, String> {
        &self.info
    }

    pub fn exe(&self) -> &Path {
        &self.exe
    }

    pub fn args(&self) -> &[String] {
        &self.args
    }

    pub fn env(&self) -> &[(String, String)] {
        &self.env
    }
}

impl StdioSubprocessEngine {
    fn score_on(
        handle: &mut SubprocessHandle,
        req: &ScoreRequest,
    ) -> Result<ScoreResult, EngineError> {
        let csv = |ids: &[u32]| {
            ids.iter()
                .map(|id| id.to_string())
                .collect::<Vec<_>>()
                .join(",")
        };
        let cmd = format!(
            "SCORE {} {}|{}\n",
            req.top_k,
            csv(&req.prompt_ids),
            csv(&req.continuation_ids)
        );
        {
            let mut stdin = handle.stdin.lock().unwrap();
            stdin
                .write_all(cmd.as_bytes())
                .and_then(|_| stdin.flush())
                .map_err(|e| EngineError::EngineDied(format!("{STDIN_WRITE_FAILED}: {e}")))?;
        }
        let mut positions = Vec::with_capacity(req.continuation_ids.len());
        #[cfg(not(feature = "mixed_batch"))]
        let mut line = String::new();
        loop {
            #[cfg(not(feature = "mixed_batch"))]
            line.clear();
            #[cfg(not(feature = "mixed_batch"))]
            let n = handle
                .stdout
                .read_line(&mut line)
                .map_err(|e| EngineError::EngineDied(format!("engine stdout read failed: {e}")))?;
            #[cfg(not(feature = "mixed_batch"))]
            if n == 0 {
                return Err(EngineError::EngineDied(
                    "the engine process ended unexpectedly".to_string(),
                ));
            }
            #[cfg(feature = "mixed_batch")]
            let Some(line) = handle.stdout.read_ctl_line()?
            else {
                return Err(EngineError::EngineDied(
                    "the engine process ended unexpectedly".to_string(),
                ));
            };
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("S ") {
                let p = ScorePosition::parse_s(rest).ok_or_else(|| {
                    EngineError::EngineDied(format!("malformed S line: {trimmed}"))
                })?;
                positions.push(p);
            } else if let Some(rest) = trimmed.strip_prefix("DONE ") {
                let f: Vec<&str> = rest.split_whitespace().collect();
                let prompt_ms = f.get(2).and_then(|x| x.parse().ok()).unwrap_or(0.0);
                let total_ms = f.get(3).and_then(|x| x.parse().ok()).unwrap_or(0.0);
                if f.get(4) == Some(&"nonfinite") {
                    return Err(EngineError::NonFinite(
                        "the engine encountered non-finite logits".to_string(),
                    ));
                }
                return Ok(ScoreResult {
                    positions,
                    prompt_ms,
                    total_ms,
                });
            } else if let Some(rest) = trimmed.strip_prefix("ERR") {
                return Err(EngineError::InvalidRequest(rest.trim().to_string()));
            }
            // progress lines (PP ...) and anything else are ignored
        }
    }

    fn generate_on(
        &self,
        handle: &mut SubprocessHandle,
        req: &GenerateRequest,
        cancel: Arc<AtomicBool>,
        on_token: &mut dyn FnMut(u32, Option<TokenLogprob>) -> bool,
        on_progress: &mut dyn FnMut(usize, usize),
    ) -> Result<EngineTimings, EngineError> {
        let keys = req.sampling.to_gen_keys();
        let csv_ids: String = req
            .prompt_ids
            .iter()
            .map(|id| id.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let cmd = match req.images.as_deref() {
            Some(im) => format!(
                "GENI {}{} {} {}\n",
                req.max_new_tokens,
                keys,
                im.geni_args(),
                csv_ids
            ),
            None => format!("GEN {}{} {}\n", req.max_new_tokens, keys, csv_ids),
        };
        {
            let mut stdin = handle.stdin.lock().unwrap();
            stdin
                .write_all(cmd.as_bytes())
                .and_then(|_| {
                    if let Some(im) = req.images.as_deref() {
                        stdin.write_all(&im.frame)?;
                    }
                    stdin.flush()
                })
                .map_err(|e| EngineError::EngineDied(format!("{STDIN_WRITE_FAILED}: {e}")))?;
        }

        let mut reused = 0usize;
        let mut stop_sent = false;
        #[cfg(not(feature = "mixed_batch"))]
        let mut line = String::new();
        let mut pending_lp: Option<TokenLogprob> = None;
        let mut vision_ms: Option<f64> = None;

        // nothing from the engine for this request yet
        let mut answered = false;
        let written_at = Instant::now();
        loop {
            if cancel.load(Ordering::Relaxed) && !stop_sent {
                if let Ok(mut stdin) = handle.stdin.lock() {
                    let _ = stdin.write_all(b"STOP\n");
                    let _ = stdin.flush();
                }
                stop_sent = true;
            }
            #[cfg(not(feature = "mixed_batch"))]
            line.clear();
            #[cfg(not(feature = "mixed_batch"))]
            let n = handle
                .stdout
                .read_line(&mut line)
                .map_err(|e| EngineError::EngineDied(format!("engine stdout read failed: {e}")))?;
            #[cfg(not(feature = "mixed_batch"))]
            if n == 0 {
                // no word from the engine right after the write: it was on its way out when the command arrived
                let resend = !answered && written_at.elapsed() <= RESEND_WINDOW;
                return Err(EngineError::EngineDied(if resend {
                    ENDED_BEFORE_ANSWERING.to_string()
                } else {
                    "the engine process ended unexpectedly".to_string()
                }));
            }
            #[cfg(feature = "mixed_batch")]
            let Some(line) = handle.stdout.read_ctl_line()?
            else {
                // no word from the engine right after the write: it was on its way out when the command arrived
                let resend = !answered && written_at.elapsed() <= RESEND_WINDOW;
                return Err(EngineError::EngineDied(if resend {
                    ENDED_BEFORE_ANSWERING.to_string()
                } else {
                    "the engine process ended unexpectedly".to_string()
                }));
            };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            answered = true;
            if let Some(rest) = trimmed.strip_prefix("L ") {
                pending_lp = TokenLogprob::parse_l(rest);
            } else if let Some(rest) = trimmed.strip_prefix("VMS ") {
                vision_ms = rest.trim().parse::<f64>().ok();
            } else if let Some(rest) = trimmed.strip_prefix("RESUME ") {
                reused = rest.trim().parse::<usize>().unwrap_or(0);
            } else if let Some(rest) = trimmed.strip_prefix("PP ") {
                let f: Vec<&str> = rest.split_whitespace().collect();
                if f.len() >= 2 {
                    let read = f[0].parse::<usize>().unwrap_or(0);
                    let total = f[1].parse::<usize>().unwrap_or(0);
                    on_progress(reused + read, total);
                }
            } else if let Some(rest) = trimmed.strip_prefix("T ") {
                let lp = pending_lp.take();
                if let Ok(tok_id) = rest.trim().parse::<u32>() {
                    if (self.tok.is_stop_token(tok_id) || req.stop_tokens.contains(&tok_id))
                        && !req.sampling.ignore_eos
                    {
                        if !stop_sent {
                            if let Ok(mut stdin) = handle.stdin.lock() {
                                let _ = stdin.write_all(b"STOP\n");
                                let _ = stdin.flush();
                            }
                            stop_sent = true;
                        }
                    } else if !stop_sent && !on_token(tok_id, lp) {
                        if let Ok(mut stdin) = handle.stdin.lock() {
                            let _ = stdin.write_all(b"STOP\n");
                            let _ = stdin.flush();
                        }
                        stop_sent = true;
                    }
                }
            } else if let Some(rest) = trimmed.strip_prefix("DONE ") {
                let f: Vec<&str> = rest.split_whitespace().collect();
                if f.len() < 5 {
                    return Err(EngineError::EngineDied(format!(
                        "malformed DONE line: {trimmed}"
                    )));
                }
                let predicted_n = f[0].parse::<usize>().unwrap_or(0);
                let prompt_tokens = f[1].parse::<usize>().unwrap_or(req.prompt_ids.len());
                let prompt_ms = f[2].parse::<f64>().unwrap_or(0.0);
                let predicted_ms = f[3].parse::<f64>().unwrap_or(0.0);
                let finish = f[4].to_string();
                if finish == "nonfinite" {
                    return Err(EngineError::NonFinite(
                        "the engine encountered non-finite logits".to_string(),
                    ));
                }
                let (draft_accepted, draft_n, done_reused) = if f.len() >= 8 {
                    (
                        Some(f[5].parse::<usize>().unwrap_or(0)),
                        Some(f[6].parse::<usize>().unwrap_or(0)),
                        f[7].parse::<usize>().unwrap_or(reused),
                    )
                } else {
                    (None, None, reused)
                };
                for tok in &f[5..] {
                    if let Some(v) = tok.strip_prefix("vision_ms=") {
                        if let Ok(ms) = v.parse::<f64>() {
                            vision_ms = Some(ms);
                        }
                    }
                }
                let cache_n = done_reused.min(prompt_tokens);
                let prompt_n = prompt_tokens.saturating_sub(cache_n);
                return Ok(EngineTimings {
                    cache_n,
                    prompt_n,
                    prompt_ms,
                    predicted_n,
                    predicted_ms,
                    draft_n,
                    draft_accepted,
                    vision_ms,
                    finish_reason: if stop_sent && finish == "cancel" {
                        if cancel.load(Ordering::Relaxed) {
                            "cancel".to_string()
                        } else {
                            "stop".to_string()
                        }
                    } else {
                        finish
                    },
                });
            } else if let Some(rest) = trimmed.strip_prefix("ERR") {
                return Err(EngineError::InvalidRequest(rest.trim().to_string()));
            }
        }
    }

    #[cfg(feature = "mixed_batch")]
    /// True if a request uses features not supported in multi-slot batch windows (logprobs, JSON schema grammar,
    /// or non-default repetition/frequency/presence penalties) and must run on the solo `GEN` path.
    fn needs_solo_path(req: &GenerateRequest) -> bool {
        // T21-U50: a seeded sampled request too. Batch windows draw each row from the target logits with
        // Philox(seed, position) and keep the drafts that match; the solo windows sample with the drafts' rejection
        // rule, so the same seed gives other text in a batch slot (desktop check: 0/6 beside other clients,
        // first difference 0-25 tokens into the batch leg). On the solo path (where the batch slots wait for it) the
        // same seed and request repeat whatever the other clients do.
        let seeded_sampled =
            req.sampling.temperature > 0.0 && req.sampling.seed.is_some_and(|s| s >= 0);
        seeded_sampled
            || req.sampling.logprobs.is_some()
            || req.sampling.json_schema.is_some()
            || (req.sampling.repeat_penalty - 1.0).abs() > f64::EPSILON
            || req.sampling.frequency_penalty.abs() > f64::EPSILON
            || req.sampling.presence_penalty.abs() > f64::EPSILON
    }

    #[cfg(feature = "mixed_batch")]
    fn may_go_solo(&self, left: usize, solo_again: usize, has_images: bool) -> bool {
        const SOLO_AGAIN_MAX: usize = 2;
        const SOLO_AGAIN_MIN_LEFT: usize = 32;
        if has_images
            || solo_again >= SOLO_AGAIN_MAX
            || left < SOLO_AGAIN_MIN_LEFT
            || !self.slot_cache
        {
            return false;
        }
        if std::env::var("STRATA_PARALLEL_SOLO").is_ok_and(|v| v == "0") {
            return false;
        }
        let pool = self.slot_pool.lock().unwrap();
        pool.busy_count() == 1 && pool.waiting == 0
    }

    #[cfg(feature = "mixed_batch")]
    /// Multi-slot (`--batch N >= 2`) generation with dynamic solo↔batch promotion/demotion, per-slot `BT`/`BDONE`
    /// streaming, per-slot `BSTOP` cancellation, and deadlock-free slot acquisition.
    fn generate_batched(
        &self,
        req: &GenerateRequest,
        cancel: Arc<AtomicBool>,
        on_token: &mut dyn FnMut(u32, Option<TokenLogprob>) -> bool,
        on_progress: &mut dyn FnMut(usize, usize),
    ) -> Result<EngineTimings, EngineError> {
        const BGEN_REFUSALS_MAX: usize = 6;

        self.busy.fetch_add(1, Ordering::SeqCst);
        let _busy = BusyGuard(&self.busy);

        // Unsupported batch features (logprobs, json_schema, penalties): run cleanly on solo GEN under ctl lock.
        if Self::needs_solo_path(req) || req.images.is_some() {
            let mut proc_guard = self.proc.lock().unwrap();
            if req.images.is_some() {
                // T21-U50: an image request runs alone. The engine keeps ONE position table (M-RoPE, 3-D positions for
                // picture cells) for every session, batch slots included: written for a picture, it moved the other
                // slots' rows (desktop check: the image answer was right, the text slots beside it 11/12 and
                // 9/12). With the control lock held no request is admitted; the slots decoding finish (or return to
                // solo, which needs this lock and so waits); then the picture request runs as a solo GEN, and the next
                // request resets the table before any batch window runs again.
                let mut pool = self.slot_pool.lock().unwrap();
                while pool.busy_count() > 0 {
                    if cancel.load(Ordering::Relaxed) {
                        return Err(EngineError::Cancelled);
                    }
                    pool = self
                        .slot_cv
                        .wait_timeout(pool, Duration::from_millis(50))
                        .unwrap()
                        .0;
                }
            }
            let handle = self.running(&mut proc_guard)?;
            let mut res = self.generate_on(handle, req, cancel.clone(), on_token, on_progress);
            self.settle_after_error(&mut proc_guard, res.as_ref().err());
            if never_reached_engine(res.as_ref().err()) {
                let handle = self.running(&mut proc_guard)?;
                res = self.generate_on(handle, req, cancel, on_token, on_progress);
                self.after_resend(&mut proc_guard, res.as_ref().err());
            }
            return res;
        }

        let keys = req.sampling.to_gen_keys();
        let mut out: Vec<u32> = Vec::new();
        let mut prompt: Vec<u32> = req.prompt_ids.clone();
        let mut left: usize = req.max_new_tokens;
        let mut solo_again: usize = 0;

        // Cumulative timings carried across solo↔batch legs.
        let mut first_cache_n: Option<usize> = None;
        let mut first_prompt_n: Option<usize> = None;
        let mut total_prompt_ms: f64 = 0.0;
        let mut total_predicted_ms: f64 = 0.0;
        let mut total_draft_n: Option<usize> = None;
        let mut total_draft_acc: Option<usize> = None;
        let mut vision_ms: Option<f64> = None;

        // Acquire control-plane lock (`self.proc`), announcing our presence in `slot_pool.waiting` while waiting
        // so an active solo `GEN` notices and promotes to a batch slot.
        let acquire_ctl = |cancel: &Arc<AtomicBool>| -> Result<
            std::sync::MutexGuard<'_, Option<SubprocessHandle>>,
            EngineError,
        > {
            {
                let mut pool = self.slot_pool.lock().unwrap();
                pool.waiting += 1;
                self.slot_cv.notify_all();
            }
            let guard = self.proc.lock().unwrap();
            {
                let mut pool = self.slot_pool.lock().unwrap();
                pool.waiting = pool.waiting.saturating_sub(1);
            }
            if cancel.load(Ordering::Relaxed) {
                drop(guard);
                return Err(EngineError::Cancelled);
            }
            Ok(guard)
        };

        loop {
            if cancel.load(Ordering::Relaxed) {
                return Err(EngineError::Cancelled);
            }

            let mut proc_guard = acquire_ctl(&cancel)?;
            // Ensure engine process is alive (restarts if unloaded/crashed).
            let _ = self.running(&mut proc_guard)?;

            let alone = {
                let pool = self.slot_pool.lock().unwrap();
                pool.busy_count() == 0 && pool.waiting == 0
            };

            // ── Solo leg: run plain GEN when alone for zero C=1 overhead ──────────────────────────
            if alone && left > 1 {
                let handle = proc_guard.as_mut().expect("running above");
                let csv_ids = join_u32_csv(&prompt);
                let cmd = match req.images.as_deref() {
                    Some(im) => format!("GENI {left}{keys} {} {csv_ids}\n", im.geni_args()),
                    None => format!("GEN {left}{keys} {csv_ids}\n"),
                };
                {
                    let mut stdin = handle.stdin.lock().unwrap();
                    stdin
                        .write_all(cmd.as_bytes())
                        .and_then(|_| {
                            if let Some(im) = req.images.as_deref() {
                                stdin.write_all(&im.frame)?;
                            }
                            stdin.flush()
                        })
                        .map_err(|e| {
                            EngineError::EngineDied(format!("{STDIN_WRITE_FAILED}: {e}"))
                        })?;
                }

                let mut reused = 0usize;
                let mut stop_sent = false;
                let mut saw_engine_line = false;
                let mut promoted = false;
                let mut consumer_stopped = false;
                let mut hit_eos = false;
                let leg_timings: EngineTimings;

                loop {
                    let others_waiting = self.slot_pool.lock().unwrap().waiting > 0;
                    // Wait until the engine has acknowledged this GEN (PP/RESUME/VMS/T) before sending
                    // promotion STOP, so generate.cpp's `stop_req.store(false)` at GEN entry cannot swallow it!
                    if !stop_sent
                        && (cancel.load(Ordering::Relaxed) || (others_waiting && saw_engine_line))
                    {
                        if let Ok(mut stdin) = handle.stdin.lock() {
                            let _ = stdin.write_all(b"STOP\n");
                            let _ = stdin.flush();
                        }
                        stop_sent = true;
                        if others_waiting && !cancel.load(Ordering::Relaxed) {
                            promoted = true;
                        }
                    }

                    let line_opt = match handle
                        .stdout
                        .read_ctl_line_timeout(Duration::from_millis(5))?
                    {
                        None => continue, // timeout: re-check cancel & waiting
                        Some(opt) => opt,
                    };
                    let Some(line) = line_opt else {
                        let err = EngineError::EngineDied(
                            "the engine process ended unexpectedly".to_string(),
                        );
                        self.settle_after_error(&mut proc_guard, Some(&err));
                        return Err(err);
                    };
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    saw_engine_line = true;
                    if let Some(rest) = trimmed.strip_prefix("VMS ") {
                        vision_ms = rest.trim().parse::<f64>().ok();
                    } else if let Some(rest) = trimmed.strip_prefix("RESUME ") {
                        reused = rest.trim().parse::<usize>().unwrap_or(0);
                    } else if let Some(rest) = trimmed.strip_prefix("PP ") {
                        let f: Vec<&str> = rest.split_whitespace().collect();
                        if f.len() >= 2 {
                            let read = f[0].parse::<usize>().unwrap_or(0);
                            let total = f[1].parse::<usize>().unwrap_or(0);
                            on_progress(reused + read, total);
                        }
                    } else if let Some(rest) = trimmed.strip_prefix("T ") {
                        if let Ok(tok_id) = rest.trim().parse::<u32>() {
                            if (self.tok.is_stop_token(tok_id) || req.stop_tokens.contains(&tok_id))
                                && !req.sampling.ignore_eos
                            {
                                hit_eos = true;
                                if !stop_sent {
                                    if let Ok(mut stdin) = handle.stdin.lock() {
                                        let _ = stdin.write_all(b"STOP\n");
                                        let _ = stdin.flush();
                                    }
                                    stop_sent = true;
                                }
                            } else if !consumer_stopped && !cancel.load(Ordering::Relaxed) {
                                out.push(tok_id);
                                if !on_token(tok_id, None) {
                                    consumer_stopped = true;
                                    if !stop_sent {
                                        if let Ok(mut stdin) = handle.stdin.lock() {
                                            let _ = stdin.write_all(b"STOP\n");
                                            let _ = stdin.flush();
                                        }
                                        stop_sent = true;
                                    }
                                }
                            }
                        }
                    } else if let Some(rest) = trimmed.strip_prefix("DONE ") {
                        let f: Vec<&str> = rest.split_whitespace().collect();
                        if f.len() < 5 {
                            return Err(EngineError::EngineDied(format!(
                                "malformed DONE line: {trimmed}"
                            )));
                        }
                        let predicted_n = f[0].parse::<usize>().unwrap_or(0);
                        let prompt_tokens = f[1].parse::<usize>().unwrap_or(prompt.len());
                        let prompt_ms = f[2].parse::<f64>().unwrap_or(0.0);
                        let predicted_ms = f[3].parse::<f64>().unwrap_or(0.0);
                        let finish = f[4].to_string();
                        if finish == "nonfinite" {
                            return Err(EngineError::NonFinite(
                                "the engine encountered non-finite logits".to_string(),
                            ));
                        }
                        let (da, dn, done_reused) = if f.len() >= 8 {
                            (
                                Some(f[5].parse::<usize>().unwrap_or(0)),
                                Some(f[6].parse::<usize>().unwrap_or(0)),
                                f[7].parse::<usize>().unwrap_or(reused),
                            )
                        } else {
                            (None, None, reused)
                        };
                        self.note_reread(
                            req.prompt_ids.len(),
                            prompt_tokens,
                            done_reused,
                            "solo GEN",
                        );
                        let cache_n = done_reused.min(prompt_tokens);
                        let prompt_n = prompt_tokens.saturating_sub(cache_n);
                        leg_timings = EngineTimings {
                            cache_n,
                            prompt_n,
                            prompt_ms,
                            predicted_n,
                            predicted_ms,
                            draft_n: dn,
                            draft_accepted: da,
                            vision_ms,
                            finish_reason: if consumer_stopped && finish == "cancel" {
                                "stop".to_string()
                            } else {
                                finish
                            },
                        };
                        break;
                    } else if let Some(rest) = trimmed.strip_prefix("ERR") {
                        return Err(EngineError::InvalidRequest(rest.trim().to_string()));
                    }
                }

                // Accumulate timings from solo leg.
                if first_cache_n.is_none() {
                    first_cache_n = Some(leg_timings.cache_n);
                    first_prompt_n = Some(leg_timings.prompt_n);
                }
                total_prompt_ms += leg_timings.prompt_ms;
                total_predicted_ms += leg_timings.predicted_ms;
                if let Some(dn) = leg_timings.draft_n {
                    *total_draft_n.get_or_insert(0) += dn;
                }
                if let Some(da) = leg_timings.draft_accepted {
                    *total_draft_acc.get_or_insert(0) += da;
                }

                left = req.max_new_tokens.saturating_sub(out.len());
                if !promoted
                    || cancel.load(Ordering::Relaxed)
                    || consumer_stopped
                    || hit_eos
                    || left == 0
                    || leg_timings.finish_reason == "stop"
                    || leg_timings.finish_reason == "length"
                {
                    return Ok(EngineTimings {
                        cache_n: first_cache_n.unwrap_or(0),
                        prompt_n: first_prompt_n.unwrap_or(req.prompt_ids.len()),
                        prompt_ms: total_prompt_ms,
                        predicted_n: out.len(),
                        predicted_ms: total_predicted_ms,
                        draft_n: total_draft_n,
                        draft_accepted: total_draft_acc,
                        vision_ms,
                        finish_reason: leg_timings.finish_reason,
                    });
                }

                // Promoted to batch slot: continue from orig prompt + tokens already generated.
                prompt = req.prompt_ids.clone();
                prompt.extend_from_slice(&out);
            }

            // ── Batch admission (`BGEN`) ──────────────────────────────────────────────────────────
            let mut refusals = 0usize;
            let chosen_slot: usize;
            let mut cont_in_slot = false;
            let mut admit_finish = "stop".to_string();
            let mut consumer_stopped = false;
            let mut hit_eos = false;

            loop {
                // Pick a free slot; if none free, MUST release `proc_guard` (`ctl_mu`) before waiting
                // on `slot_cv` so a yielded or finishing request is never deadlocked!
                let slot = loop {
                    if cancel.load(Ordering::Relaxed) {
                        return Err(EngineError::Cancelled);
                    }
                    {
                        let mut pool = self.slot_pool.lock().unwrap();
                        if let Some(s) = pool.pick_slot(&prompt) {
                            pool.mark_busy(s, prompt.len());
                            break s;
                        }
                    }
                    // No free slot: drop control-plane lock while waiting!
                    drop(proc_guard);
                    {
                        let pool = self.slot_pool.lock().unwrap();
                        if pool.pick_slot(&prompt).is_none() {
                            let _ = self
                                .slot_cv
                                .wait_timeout(pool, Duration::from_millis(50))
                                .unwrap();
                        }
                    }
                    if cancel.load(Ordering::Relaxed) {
                        return Err(EngineError::Cancelled);
                    }
                    proc_guard = acquire_ctl(&cancel)?;
                    let _ = self.running(&mut proc_guard)?;
                };

                let handle = proc_guard.as_mut().expect("running above");
                // Drain any stale events left in this slot's channel.
                if let Some(rx_arc) = handle.stdout.slot_rx(slot) {
                    if let Ok(rx) = rx_arc.lock() {
                        while rx.try_recv().is_ok() {}
                    }
                }

                let csv_ids = join_u32_csv(&prompt);
                let cmd = match req.images.as_deref() {
                    Some(im) => format!("BGENI {slot} {left}{keys} {} {csv_ids}\n", im.geni_args()),
                    None => format!("BGEN {slot} {left}{keys} {csv_ids}\n"),
                };
                if let Err(e) = {
                    let mut stdin = handle.stdin.lock().unwrap();
                    stdin.write_all(cmd.as_bytes()).and_then(|_| {
                        if let Some(im) = req.images.as_deref() {
                            stdin.write_all(&im.frame)?;
                        }
                        stdin.flush()
                    })
                } {
                    self.free_slot(slot, Vec::new());
                    let err = EngineError::EngineDied(format!("{STDIN_WRITE_FAILED}: {e}"));
                    self.settle_after_error(&mut proc_guard, Some(&err));
                    return Err(err);
                }

                let mut reused = 0usize;
                let mut stop_sent = false;
                let mut refused_slot = false;
                let mut yielded_pos: Option<usize> = None;
                let mut admit_done_finish: Option<String> = None;

                loop {
                    if cancel.load(Ordering::Relaxed) && !stop_sent {
                        if let Ok(mut stdin) = handle.stdin.lock() {
                            let _ = stdin.write_all(b"STOP\n");
                            let _ = stdin.flush();
                        }
                        stop_sent = true;
                    }
                    let line_opt = match handle
                        .stdout
                        .read_ctl_line_timeout(Duration::from_millis(10))?
                    {
                        None => continue,
                        Some(opt) => opt,
                    };
                    let Some(line) = line_opt else {
                        self.free_slot(slot, Vec::new());
                        let err = EngineError::EngineDied(
                            "the engine process ended unexpectedly".to_string(),
                        );
                        self.settle_after_error(&mut proc_guard, Some(&err));
                        return Err(err);
                    };
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    if let Some(rest) = trimmed.strip_prefix("VMS ") {
                        vision_ms = rest.trim().parse::<f64>().ok();
                    } else if let Some(rest) = trimmed.strip_prefix("RESUME ") {
                        reused = rest.trim().parse::<usize>().unwrap_or(0);
                        let mut pool = self.slot_pool.lock().unwrap();
                        pool.live[slot].cache_n = reused;
                    } else if let Some(rest) = trimmed.strip_prefix("PP ") {
                        let f: Vec<&str> = rest.split_whitespace().collect();
                        if f.len() >= 2 {
                            let read = f[0].parse::<usize>().unwrap_or(0);
                            let total = f[1].parse::<usize>().unwrap_or(0);
                            on_progress(reused + read, total);
                        }
                    } else if let Some(rest) = trimmed.strip_prefix("T ") {
                        if let Ok(tok_id) = rest.trim().parse::<u32>() {
                            if (self.tok.is_stop_token(tok_id) || req.stop_tokens.contains(&tok_id))
                                && !req.sampling.ignore_eos
                            {
                                hit_eos = true;
                            } else if !consumer_stopped && !cancel.load(Ordering::Relaxed) {
                                out.push(tok_id);
                                {
                                    let mut pool = self.slot_pool.lock().unwrap();
                                    pool.live[slot].n_decoded = out.len();
                                }
                                if !on_token(tok_id, None) {
                                    consumer_stopped = true;
                                }
                            }
                        }
                    } else if let Some(rest) = trimmed.strip_prefix("YIELDED ") {
                        let f: Vec<&str> = rest.split_whitespace().collect();
                        if f.len() >= 2 {
                            yielded_pos = f[1].parse::<usize>().ok();
                        }
                    } else if let Some(rest) = trimmed.strip_prefix("DONE ") {
                        let f: Vec<&str> = rest.split_whitespace().collect();
                        if f.len() >= 5 {
                            let prompt_tokens = f[1].parse::<usize>().unwrap_or(prompt.len());
                            let prompt_ms = f[2].parse::<f64>().unwrap_or(0.0);
                            let decode_ms = f[3].parse::<f64>().unwrap_or(0.0);
                            let finish = f[4].to_string();
                            let done_reused = if f.len() >= 8 {
                                f[7].parse::<usize>().unwrap_or(reused)
                            } else {
                                reused
                            };
                            self.note_reread(
                                req.prompt_ids.len(),
                                prompt_tokens,
                                done_reused,
                                "BGEN",
                            );
                            if first_cache_n.is_none() {
                                let cn = done_reused.min(prompt_tokens);
                                first_cache_n = Some(cn);
                                first_prompt_n = Some(prompt_tokens.saturating_sub(cn));
                            }
                            total_prompt_ms += prompt_ms;
                            total_predicted_ms += decode_ms;
                            admit_done_finish = Some(finish);
                        }
                    } else if let Some(rest) = trimmed.strip_prefix("BADM ") {
                        let f: Vec<&str> = rest.split_whitespace().collect();
                        cont_in_slot = f.get(1).is_some_and(|v| *v == "1");
                        admit_finish = admit_done_finish.unwrap_or_else(|| "stop".to_string());
                        break;
                    } else if let Some(rest) = trimmed.strip_prefix("ERR") {
                        let msg = rest.trim().to_string();
                        if msg.starts_with("BGEN:") && refusals < BGEN_REFUSALS_MAX {
                            refusals += 1;
                            refused_slot = true;
                            self.free_slot(slot, Vec::new());
                            break;
                        }
                        self.free_slot(slot, Vec::new());
                        return Err(EngineError::InvalidRequest(msg));
                    }
                }

                if refused_slot {
                    // Brief pause before retrying another slot.
                    drop(proc_guard);
                    std::thread::sleep(Duration::from_millis(10));
                    proc_guard = acquire_ctl(&cancel)?;
                    let _ = self.running(&mut proc_guard)?;
                    continue;
                }

                if let Some(yp) =
                    yielded_pos.filter(|_| !cont_in_slot && !cancel.load(Ordering::Relaxed))
                {
                    // Cooperative BYIELD: keep slot prefix cached, release ctl lock so shorter waiter goes first,
                    // then re-acquire ctl lock and resume BGEN into the same slot.
                    let yq = yp.min(prompt.len());
                    {
                        let mut pool = self.slot_pool.lock().unwrap();
                        pool.held_prefix[slot] = prompt[..yq].to_vec();
                    }
                    drop(proc_guard);
                    std::thread::yield_now();
                    proc_guard = acquire_ctl(&cancel)?;
                    let _ = self.running(&mut proc_guard)?;
                    // Free our reservation briefly and re-pick (will match our own held_prefix).
                    self.free_slot(slot, prompt[..yq].to_vec());
                    continue;
                }

                chosen_slot = slot;
                break;
            }

            let slot = chosen_slot;
            let stdin_arc = proc_guard.as_ref().expect("running").stdin.clone();
            let slot_rx_arc = proc_guard
                .as_ref()
                .expect("running")
                .stdout
                .slot_rx(slot)
                .expect("demuxed stdout in batch mode");

            // Release control-plane lock (`ctl_mu`) NOW so peer requests can admit concurrently!
            drop(proc_guard);

            if !cont_in_slot {
                self.free_slot(
                    slot,
                    if admit_finish == "nonfinite" {
                        Vec::new()
                    } else {
                        prompt.clone()
                    },
                );
                if admit_finish == "nonfinite" {
                    return Err(EngineError::NonFinite(
                        "the engine encountered non-finite logits".to_string(),
                    ));
                }
                return Ok(EngineTimings {
                    cache_n: first_cache_n.unwrap_or(0),
                    prompt_n: first_prompt_n.unwrap_or(req.prompt_ids.len()),
                    prompt_ms: total_prompt_ms,
                    predicted_n: out.len(),
                    predicted_ms: total_predicted_ms,
                    draft_n: total_draft_n,
                    draft_accepted: total_draft_acc,
                    vision_ms,
                    finish_reason: if consumer_stopped && admit_finish == "cancel" {
                        "stop".to_string()
                    } else {
                        admit_finish
                    },
                });
            }

            // ── Slot decoding phase (`BT` .. `BDONE`) without holding `ctl_mu` ────────────────────
            let mut stop_sent = false;
            let mut going_solo = false;
            let gen0 = out.len().saturating_sub(1);
            if consumer_stopped || hit_eos || cancel.load(Ordering::Relaxed) {
                send_bstop(&stdin_arc, slot);
                stop_sent = true;
            }

            let rx = slot_rx_arc.lock().unwrap();
            let (slot_finish, slot_ms) = loop {
                if !stop_sent && cancel.load(Ordering::Relaxed) {
                    send_bstop(&stdin_arc, slot);
                    stop_sent = true;
                }
                let ev = match rx.recv_timeout(Duration::from_millis(20)) {
                    Ok(ev) => ev,
                    Err(mpsc::RecvTimeoutError::Timeout) => continue,
                    Err(mpsc::RecvTimeoutError::Disconnected) => SlotEvent::Eof,
                };
                match ev {
                    SlotEvent::Token(tok_id) => {
                        if (self.tok.is_stop_token(tok_id) || req.stop_tokens.contains(&tok_id))
                            && !req.sampling.ignore_eos
                        {
                            hit_eos = true;
                            if !stop_sent {
                                send_bstop(&stdin_arc, slot);
                                stop_sent = true;
                            }
                        } else if (!stop_sent || going_solo)
                            && !consumer_stopped
                            && !cancel.load(Ordering::Relaxed)
                        {
                            // T21-U50: after the BSTOP that moves this request back to solo GEN (going_solo), the
                            // slot still emits the tokens of the windows already under way: they are this request's
                            // tokens and are kept. Dropping them left the slot's history longer than the next leg's
                            // prompt, so the engine could not resume from the slot and re-read every generated token
                            // through the prompt path, whose numerics are not the decode path's (greedy flips later).
                            out.push(tok_id);
                            {
                                let mut pool = self.slot_pool.lock().unwrap();
                                pool.live[slot].n_decoded = out.len();
                            }
                            if !on_token(tok_id, None) {
                                consumer_stopped = true;
                                if !stop_sent {
                                    send_bstop(&stdin_arc, slot);
                                }
                                stop_sent = true;
                            } else {
                                let rem = req.max_new_tokens.saturating_sub(out.len());
                                if !going_solo
                                    && self.may_go_solo(rem, solo_again, req.images.is_some())
                                {
                                    send_bstop(&stdin_arc, slot);
                                    going_solo = true;
                                    stop_sent = true;
                                }
                            }
                        }
                    }
                    SlotEvent::Done {
                        produced: _,
                        finish,
                        ms,
                    } => {
                        break (finish, ms);
                    }
                    SlotEvent::Eof => {
                        drop(rx);
                        self.free_slot(slot, Vec::new());
                        return Err(EngineError::EngineDied(
                            "the engine process ended unexpectedly".to_string(),
                        ));
                    }
                }
            };
            drop(rx);

            total_predicted_ms += slot_ms;

            // Update slot's cached prefix and release it.
            let held = if slot_finish == "nonfinite" {
                Vec::new()
            } else if out.len() > gen0 + 1 {
                let mut h = prompt.clone();
                h.extend_from_slice(&out[gen0..out.len() - 1]);
                h
            } else {
                prompt.clone()
            };
            self.free_slot(slot, held);

            if slot_finish == "nonfinite" {
                return Err(EngineError::NonFinite(
                    "the engine encountered non-finite logits".to_string(),
                ));
            }

            left = req.max_new_tokens.saturating_sub(out.len());
            if going_solo
                && slot_finish == "cancel"
                && !cancel.load(Ordering::Relaxed)
                && !consumer_stopped
                && !hit_eos
                && left > 0
            {
                // Demote back to solo GEN path with full drafting speed.
                prompt = req.prompt_ids.clone();
                prompt.extend_from_slice(&out);
                solo_again += 1;
                continue;
            }

            return Ok(EngineTimings {
                cache_n: first_cache_n.unwrap_or(0),
                prompt_n: first_prompt_n.unwrap_or(req.prompt_ids.len()),
                prompt_ms: total_prompt_ms,
                predicted_n: out.len(),
                predicted_ms: total_predicted_ms,
                draft_n: total_draft_n,
                draft_accepted: total_draft_acc,
                vision_ms,
                finish_reason: if (consumer_stopped || hit_eos) && slot_finish == "cancel" {
                    "stop".to_string()
                } else {
                    slot_finish
                },
            });
        }
    }

    #[cfg(feature = "mixed_batch")]
    fn note_reread(&self, orig: usize, prompt_tokens: usize, reused: usize, leg: &str) {
        let n = generated_reread(orig, prompt_tokens, reused);
        if n > 0 {
            let total = self.reread_generated.fetch_add(n, Ordering::Relaxed) + n;
            eprintln!(
                "[talus-server] T21-U50 WARNING: continuation leg ({leg}) re-read {n} generated tokens through the prompt path \
                 (prompt {prompt_tokens}, reused {reused}, request prompt {orig}); total {total}"
            );
        }
    }

    #[cfg(feature = "mixed_batch")]
    fn free_slot(&self, slot: usize, held: Vec<u32>) {
        let mut pool = self.slot_pool.lock().unwrap();
        pool.mark_free(slot, held);
        self.slot_cv.notify_all();
    }

    /// The resend's outcome: if the engine died again, that death costs no entry in the restart window.
    fn after_resend(&self, slot: &mut Option<SubprocessHandle>, err: Option<&EngineError>) {
        if matches!(err, Some(EngineError::EngineDied(_))) {
            self.crash.lock().unwrap().free_restart = true;
        }
        self.settle_after_error(slot, err);
        if slot.is_some() {
            // the process is alive (a bad reply, not a death): no later crash inherits the pass
            self.crash.lock().unwrap().free_restart = false;
        }
    }

    /// A request failed with `EngineDied`: the engine usually just exited, but its stdout closes a moment before it
    /// can be waited for. Wait briefly, so the crash is recorded now and the next request restarts it.
    fn settle_after_error(&self, slot: &mut Option<SubprocessHandle>, err: Option<&EngineError>) {
        if !matches!(err, Some(EngineError::EngineDied(_))) {
            return;
        }
        let limit = if self.dying() || never_reached_engine(err) {
            EXIT_WAIT
        } else {
            Duration::from_secs(2)
        };
        self.wait_for_exit(slot, limit);
        self.reap_if_crashed(slot);
    }
}

impl Engine for StdioSubprocessEngine {
    #[cfg(feature = "mixed_batch")]
    fn total_slots(&self) -> usize {
        self.batch_slots
    }

    #[cfg(feature = "mixed_batch")]
    fn slot_states(&self) -> Vec<SlotInfo> {
        if self.batch_slots >= 2 {
            self.slot_pool.lock().unwrap().live.clone()
        } else {
            vec![SlotInfo {
                id: 0,
                is_processing: self.busy.load(Ordering::SeqCst) > 0,
                ..SlotInfo::default()
            }]
        }
    }

    fn max_context(&self) -> usize {
        self.max_context
    }

    fn shutdown(&self) {
        // engines that ignore QUIT while idle (GLM was seen to) are killed after a short grace; the GPU driver frees
        // their memory either way
        self.quit_and_wait(Duration::from_secs(15));
    }

    fn build_version(&self) -> Option<&str> {
        self.info.get("version").map(|s| s.as_str())
    }

    fn pid(&self) -> Option<u32> {
        Some(self.pid.load(Ordering::SeqCst)).filter(|&p| p != 0)
    }

    fn is_loaded(&self) -> bool {
        self.pid.load(Ordering::SeqCst) != 0
    }

    /// Start the engine if it is not running. Also the manual override after the crash-loop cap: it clears the
    /// "down" state and the restart window.
    fn load(&self) -> Result<(), EngineError> {
        let mut slot = self.proc.lock().unwrap();
        {
            let mut c = self.crash.lock().unwrap();
            if c.down.take().is_some() {
                eprintln!(
                    "[talus-server] engine was down after a crash loop; POST /load starts it again"
                );
                c.restarts.clear();
                c.pending_restart = false;
            }
        }
        self.running(&mut slot).map(|_| ())
    }

    fn supervise(&self) {
        // a request or an unload holds the lock: it deals with a crash itself
        let Ok(mut slot) = self.proc.try_lock() else {
            return;
        };
        self.reap_if_crashed(&mut slot);
        let due = {
            let c = self.crash.lock().unwrap();
            c.pending_restart
                && c.down.is_none()
                && !c.stopped
                && c.crashed_at.is_none_or(|t| t.elapsed() >= RESTART_DELAY)
        };
        if due {
            if let Err(e) = self.running(&mut slot) {
                eprintln!("[talus-server] engine not restarted: {e}");
            }
        }
    }

    fn health(&self) -> EngineHealth {
        // notice a crash while idle (the lock is free then); a busy engine is alive
        if let Ok(mut slot) = self.proc.try_lock() {
            self.reap_if_crashed(&mut slot);
        }
        let dying = self.dying();
        let c = self.crash.lock().unwrap();
        EngineHealth {
            crashes: c.crashes,
            restarts: c.restarts_total,
            down: c.down.clone(),
            last_crash: c.last_crash.clone(),
            restart_pending: (c.pending_restart || dying) && c.down.is_none(),
            restarting: c.restarting,
        }
    }

    fn in_flight(&self) -> Option<usize> {
        Some(self.busy.load(Ordering::SeqCst))
    }

    /// Stop the engine process (QUIT, then a kill after a grace period) and wait for it, so its GPU memory is free.
    /// Waits for a running request (it holds the process lock). The next request or `load` starts it again.
    fn unload(&self) -> Result<(), EngineError> {
        let mut slot = self.proc.lock().unwrap();
        self.reap_if_crashed(&mut slot);
        // a deliberate unload: no automatic restart is owed
        {
            let mut c = self.crash.lock().unwrap();
            c.pending_restart = false;
            c.free_restart = false;
        }
        if let Some(mut handle) = slot.take() {
            *self.stdin_cancel.lock().unwrap() = None;
            self.pid.store(0, Ordering::SeqCst);
            stop_process(&mut handle, Duration::from_secs(15));
        }
        Ok(())
    }

    fn supports_lifecycle(&self) -> bool {
        true
    }

    fn info_value(&self, key: &str) -> Option<String> {
        self.info.get(key).cloned()
    }

    fn supports_json_schema(&self) -> bool {
        self.info
            .get("grammar")
            .is_some_and(|v| v.split(',').any(|g| g == "json_schema"))
    }

    fn generate(
        &self,
        req: &GenerateRequest,
        cancel: Arc<AtomicBool>,
        on_token: &mut dyn FnMut(u32) -> bool,
        on_progress: &mut dyn FnMut(usize, usize),
    ) -> Result<EngineTimings, EngineError> {
        self.generate_with_logprobs(req, cancel, &mut |t, _| on_token(t), on_progress)
    }

    fn supports_logprobs(&self) -> bool {
        self.info.get("logprobs").map(|v| v == "1").unwrap_or(false)
    }

    fn supports_score(&self) -> bool {
        self.info.get("score").map(|v| v == "1").unwrap_or(false)
    }

    fn score(&self, req: &ScoreRequest) -> Result<ScoreResult, EngineError> {
        if !self.supports_score() {
            return Err(EngineError::Unsupported(
                "scoring not supported by this engine".to_string(),
            ));
        }
        let mut slot = self.proc.lock().unwrap();
        self.busy.fetch_add(1, Ordering::SeqCst);
        let _busy = BusyGuard(&self.busy);
        let handle = self.running(&mut slot)?;
        let mut res = Self::score_on(handle, req);
        self.settle_after_error(&mut slot, res.as_ref().err());
        if never_reached_engine(res.as_ref().err()) {
            let handle = self.running(&mut slot)?;
            res = Self::score_on(handle, req);
            self.after_resend(&mut slot, res.as_ref().err());
        }
        res
    }

    fn generate_with_logprobs(
        &self,
        req: &GenerateRequest,
        cancel: Arc<AtomicBool>,
        on_token: &mut dyn FnMut(u32, Option<TokenLogprob>) -> bool,
        on_progress: &mut dyn FnMut(usize, usize),
    ) -> Result<EngineTimings, EngineError> {
        #[cfg(feature = "mixed_batch")]
        if self.batch_slots >= 2 {
            return self.generate_batched(req, cancel, on_token, on_progress);
        }
        let mut slot = self.proc.lock().unwrap();
        self.busy.fetch_add(1, Ordering::SeqCst);
        let _busy = BusyGuard(&self.busy);
        let handle = self.running(&mut slot)?;
        let mut res = self.generate_on(handle, req, cancel.clone(), on_token, on_progress);
        self.settle_after_error(&mut slot, res.as_ref().err());
        if never_reached_engine(res.as_ref().err()) {
            let handle = self.running(&mut slot)?;
            res = self.generate_on(handle, req, cancel, on_token, on_progress);
            self.after_resend(&mut slot, res.as_ref().err());
        }
        res
    }

    fn tokenize(&self, text: &str, parse_special: bool) -> Vec<u32> {
        self.tok.encode(text, parse_special)
    }

    fn detokenize(&self, ids: &[u32]) -> String {
        self.tok.decode(ids)
    }

    fn cancel(&self) {
        let stdin = self.stdin_cancel.lock().ok().and_then(|s| s.clone());
        if let Some(stdin) = stdin {
            if let Ok(mut stdin) = stdin.lock() {
                let _ = stdin.write_all(b"STOP\n");
                let _ = stdin.flush();
            }
        }
    }

    fn save_slot(&self, _slot_id: usize, path: &Path) -> Result<(usize, usize, f64), EngineError> {
        let mut slot = self.proc.lock().unwrap();
        self.busy.fetch_add(1, Ordering::SeqCst);
        let _busy = BusyGuard(&self.busy);
        let handle = self.running(&mut slot)?;
        let cmd = format!("SAVE {}\n", path.display());
        {
            let mut stdin = handle.stdin.lock().unwrap();
            stdin
                .write_all(cmd.as_bytes())
                .and_then(|_| stdin.flush())
                .map_err(|e| EngineError::EngineDied(format!("SAVE write failed: {e}")))?;
        }
        #[cfg(not(feature = "mixed_batch"))]
        let (n, bytes, ms) = read_session_reply(&mut handle.stdout, "SAVE", "SAVED")?;
        #[cfg(feature = "mixed_batch")]
        let (n, bytes, ms) = read_session_reply_ctl(&mut handle.stdout, "SAVE", "SAVED")?;
        let written = bytes.unwrap_or_else(|| {
            std::fs::metadata(path)
                .map(|m| m.len() as usize)
                .unwrap_or(0)
        });
        Ok((n, written, ms.unwrap_or(1.0)))
    }

    fn restore_slot(
        &self,
        _slot_id: usize,
        path: &Path,
    ) -> Result<(usize, usize, f64), EngineError> {
        let mut slot = self.proc.lock().unwrap();
        self.busy.fetch_add(1, Ordering::SeqCst);
        let _busy = BusyGuard(&self.busy);
        let handle = self.running(&mut slot)?;
        let cmd = format!("RESTORE {}\n", path.display());
        {
            let mut stdin = handle.stdin.lock().unwrap();
            stdin
                .write_all(cmd.as_bytes())
                .and_then(|_| stdin.flush())
                .map_err(|e| EngineError::EngineDied(format!("RESTORE write failed: {e}")))?;
        }
        #[cfg(not(feature = "mixed_batch"))]
        let (n, bytes, ms) = read_session_reply(&mut handle.stdout, "RESTORE", "RESTORED")?;
        #[cfg(feature = "mixed_batch")]
        let (n, bytes, ms) = read_session_reply_ctl(&mut handle.stdout, "RESTORE", "RESTORED")?;
        let read_bytes = bytes.unwrap_or_else(|| {
            std::fs::metadata(path)
                .map(|m| m.len() as usize)
                .unwrap_or(0)
        });
        Ok((n, read_bytes, ms.unwrap_or(1.0)))
    }

    fn erase_slot(&self, _slot_id: usize) -> Result<usize, EngineError> {
        let mut slot = self.proc.lock().unwrap();
        self.busy.fetch_add(1, Ordering::SeqCst);
        let _busy = BusyGuard(&self.busy);
        let handle = self.running(&mut slot)?;
        {
            let mut stdin = handle.stdin.lock().unwrap();
            stdin
                .write_all(b"CLEAR\n")
                .and_then(|_| stdin.flush())
                .map_err(|e| EngineError::EngineDied(format!("CLEAR write failed: {e}")))?;
        }
        #[cfg(not(feature = "mixed_batch"))]
        let mut line = String::new();
        #[cfg(not(feature = "mixed_batch"))]
        handle
            .stdout
            .read_line(&mut line)
            .map_err(|e| EngineError::EngineDied(format!("CLEAR read failed: {e}")))?;
        #[cfg(feature = "mixed_batch")]
        let line = handle
            .stdout
            .read_ctl_line()
            .map_err(|e| EngineError::EngineDied(format!("CLEAR read failed: {e}")))?
            .unwrap_or_default();
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("CLEARED") {
            Ok(rest.trim().parse::<usize>().unwrap_or(0))
        } else {
            Ok(0)
        }
    }
}

/// The message for `/slots/N?action=save|restore` on a model whose engine has no session save (HTTP 501).
pub const SLOT_UNSUPPORTED: &str = "slot save and restore are not supported for this model";

/// Same as [`read_session_reply`] but reads control lines through [`StdoutChannel`].
#[cfg(feature = "mixed_batch")]
fn read_session_reply_ctl(
    ch: &mut StdoutChannel,
    cmd: &str,
    ok: &str,
) -> Result<(usize, Option<usize>, Option<f64>), EngineError> {
    loop {
        let Some(line) = ch.read_ctl_line()? else {
            return Err(EngineError::EngineDied(format!(
                "engine exited during {cmd}"
            )));
        };
        let trimmed = line.trim();
        let word = trimmed.split_whitespace().next().unwrap_or("");
        if word.is_empty() || word == "SESSION" || word == "SWAIT" {
            continue;
        }
        let rest = trimmed[word.len()..].trim();
        if word == ok {
            let mut f = rest.split_whitespace();
            let n = f.next().and_then(|x| x.parse::<usize>().ok()).unwrap_or(0);
            let bytes = f.next().and_then(|x| x.parse::<usize>().ok());
            let ms = f.next().and_then(|x| x.parse::<f64>().ok());
            return Ok((n, bytes, ms));
        }
        if word == "ERR" {
            if rest.starts_with("expected: GEN") {
                return Err(EngineError::Unsupported(SLOT_UNSUPPORTED.to_string()));
            }
            return Err(EngineError::InvalidRequest(rest.to_string()));
        }
        if word == "SERR" {
            let mut f = rest.splitn(3, ' ');
            let kind = f.next().unwrap_or("io");
            let _ = f.next();
            let why = f.next().unwrap_or("").trim();
            return Err(EngineError::InvalidRequest(format!("{kind}: {why}")));
        }
        return Err(EngineError::EngineDied(format!(
            "unexpected {cmd} reply: {trimmed}"
        )));
    }
}

/// Read the engine's reply to `SAVE` / `RESTORE` (`ok` = `SAVED` / `RESTORED`, followed by the token count and
/// optionally the bytes and milliseconds). Engines with a session manager (Laguna, Flash-Next) print progress lines
/// first (`SESSION done total`, `SWAIT ...`) and answer failures with `SERR kind 0 why`; others answer `ERR why`.
#[cfg(any(test, not(feature = "mixed_batch")))]
fn read_session_reply<R: BufRead>(
    r: &mut R,
    cmd: &str,
    ok: &str,
) -> Result<(usize, Option<usize>, Option<f64>), EngineError> {
    let mut line = String::new();
    loop {
        line.clear();
        let n = r
            .read_line(&mut line)
            .map_err(|e| EngineError::EngineDied(format!("{cmd} read failed: {e}")))?;
        if n == 0 {
            return Err(EngineError::EngineDied(format!(
                "engine exited during {cmd}"
            )));
        }
        let trimmed = line.trim();
        let word = trimmed.split_whitespace().next().unwrap_or("");
        if word.is_empty() || word == "SESSION" || word == "SWAIT" {
            continue;
        }
        let rest = trimmed[word.len()..].trim();
        if word == ok {
            let mut f = rest.split_whitespace();
            let n = f.next().and_then(|x| x.parse::<usize>().ok()).unwrap_or(0);
            let bytes = f.next().and_then(|x| x.parse::<usize>().ok());
            let ms = f.next().and_then(|x| x.parse::<f64>().ok());
            return Ok((n, bytes, ms));
        }
        if word == "ERR" {
            // an engine without a session manager does not know SAVE / RESTORE and answers with its GEN usage line:
            // say what that means instead of passing the protocol text on
            if rest.starts_with("expected: GEN") {
                return Err(EngineError::Unsupported(SLOT_UNSUPPORTED.to_string()));
            }
            return Err(EngineError::InvalidRequest(rest.to_string()));
        }
        if word == "SERR" {
            // `SERR <kind> <tokens> <why>`
            let mut f = rest.splitn(3, ' ');
            let kind = f.next().unwrap_or("io");
            let _ = f.next();
            let why = f.next().unwrap_or("").trim();
            return Err(EngineError::InvalidRequest(format!("{kind}: {why}")));
        }
        return Err(EngineError::EngineDied(format!(
            "unexpected {cmd} reply: {trimmed}"
        )));
    }
}

impl StdioSubprocessEngine {
    /// Send QUIT, wait up to `grace` for the engine to exit, then kill it. Idempotent.
    pub fn quit_and_wait(&self, grace: Duration) {
        if let Ok(mut slot) = self.proc.lock() {
            {
                let mut c = self.crash.lock().unwrap();
                c.stopped = true;
                c.pending_restart = false;
            }
            if let Some(mut handle) = slot.take() {
                self.pid.store(0, Ordering::SeqCst);
                stop_process(&mut handle, grace);
            }
        }
    }
}

/// Send QUIT, wait up to `grace` for the process to exit, then kill it and reap it.
fn stop_process(handle: &mut SubprocessHandle, grace: Duration) {
    if let Ok(mut stdin) = handle.stdin.lock() {
        let _ = stdin.write_all(b"QUIT\n");
        let _ = stdin.flush();
        // and EOF: the 27B serve loop has no QUIT command (it waited out the whole grace period, then the kill)
        stdin.close();
    }
    let deadline = Instant::now() + grace;
    loop {
        match handle.child.try_wait() {
            Ok(Some(_)) | Err(_) => return,
            Ok(None) if Instant::now() >= deadline => break,
            Ok(None) => std::thread::sleep(Duration::from_millis(50)),
        }
    }
    let _ = handle.child.kill();
    let _ = handle.child.wait();
}

/// Open the engine log for append, creating it (and its parent directory) if missing.
fn open_engine_log(path: &Path) -> std::io::Result<std::fs::File> {
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
}

/// Copy the engine's stderr to talus-server's stderr and to `log` until the engine closes it (exits). Write errors
/// on either side are ignored so the engine never blocks on a full stderr pipe.
fn tee_engine_stderr(
    mut src: std::process::ChildStderr,
    mut log: Option<std::fs::File>,
    tail: Arc<Mutex<std::collections::VecDeque<String>>>,
) {
    let spawned = thread::Builder::new()
        .name("engine-stderr".to_string())
        .spawn(move || {
            use std::io::Read;
            let mut buf = [0u8; 8192];
            let mut line: Vec<u8> = Vec::new();
            loop {
                match src.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        if let Some(f) = log.as_mut() {
                            let _ = f.write_all(&buf[..n]);
                        }
                        let mut err = std::io::stderr().lock();
                        let _ = err.write_all(&buf[..n]);
                        let _ = err.flush();
                        drop(err);
                        for &b in &buf[..n] {
                            if b == b'\n' {
                                push_tail(&tail, &line);
                                line.clear();
                            } else if line.len() < 512 {
                                line.push(b);
                            }
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                    Err(_) => break,
                }
            }
            if !line.is_empty() {
                push_tail(&tail, &line);
            }
        });
    if let Err(e) = spawned {
        eprintln!("[talus-server] warning: cannot start the engine log thread: {e}");
    }
}

fn push_tail(tail: &Mutex<std::collections::VecDeque<String>>, line: &[u8]) {
    let text = String::from_utf8_lossy(line).trim_end().to_string();
    if text.is_empty() {
        return;
    }
    let mut t = tail.lock().unwrap();
    if t.len() == STDERR_TAIL_LINES {
        t.pop_front();
    }
    t.push_back(text);
}

impl Drop for StdioSubprocessEngine {
    fn drop(&mut self) {
        if let Some(handle) = self.proc.get_mut().ok().and_then(Option::as_mut) {
            if let Ok(mut stdin) = handle.stdin.lock() {
                let _ = stdin.write_all(b"QUIT\n");
                let _ = stdin.flush();
            }
            let _ = handle.child.kill();
            let _ = handle.child.wait();
        }
    }
}

#[cfg(test)]
mod session_reply_tests {
    use super::{read_session_reply, EngineError};
    use std::io::Cursor;

    #[test]
    fn plain_reply() {
        let mut r = Cursor::new("SAVED 120\n");
        assert_eq!(
            read_session_reply(&mut r, "SAVE", "SAVED").unwrap(),
            (120, None, None)
        );
    }

    #[test]
    fn progress_lines_are_skipped_and_fields_parsed() {
        // Laguna: SESSION progress, then `SAVED <tokens> <bytes> <ms>`; Flash-Next adds SWAIT.
        let mut r = Cursor::new(
            "SESSION 1 4\nSWAIT commit\nSESSION 4 4\n\nRESTORED 9024 441253888 113.3\n",
        );
        let (n, b, ms) = read_session_reply(&mut r, "RESTORE", "RESTORED").unwrap();
        assert_eq!((n, b), (9024, Some(441253888)));
        assert!((ms.unwrap() - 113.3).abs() < 1e-9);
    }

    #[test]
    fn serr_and_err_are_request_errors() {
        let mut r = Cursor::new("SESSION 0 4\nSERR invalid 0 nothing to save\n");
        match read_session_reply(&mut r, "SAVE", "SAVED") {
            Err(EngineError::InvalidRequest(m)) => assert_eq!(m, "invalid: nothing to save"),
            other => panic!("{other:?}"),
        }
        let mut r = Cursor::new("ERR no such file\n");
        match read_session_reply(&mut r, "RESTORE", "RESTORED") {
            Err(EngineError::InvalidRequest(m)) => assert_eq!(m, "no such file"),
            other => panic!("{other:?}"),
        }
        // an engine that does not know the command answers with its GEN usage line (three spellings in the engines)
        for usage in [
            "ERR expected: GEN <max_new> [key=value ...] <id,id,...>\n",
            "ERR expected: GEN <max_new> <id,id,...>\n",
            "ERR expected: GEN <max_new> <id,id,...> or GENI <max_new> <file> <id,id,...>\n",
        ] {
            for (cmd, ok) in [("SAVE", "SAVED"), ("RESTORE", "RESTORED")] {
                let mut r = Cursor::new(usage);
                match read_session_reply(&mut r, cmd, ok) {
                    Err(EngineError::Unsupported(m)) => assert_eq!(m, super::SLOT_UNSUPPORTED),
                    other => panic!("{other:?}"),
                }
            }
        }
    }

    #[test]
    fn eof_and_garbage_are_engine_errors() {
        let mut r = Cursor::new("SESSION 1 2\n");
        assert!(matches!(
            read_session_reply(&mut r, "SAVE", "SAVED"),
            Err(EngineError::EngineDied(_))
        ));
        let mut r = Cursor::new("T 5\n");
        assert!(matches!(
            read_session_reply(&mut r, "SAVE", "SAVED"),
            Err(EngineError::EngineDied(_))
        ));
    }
}

#[cfg(all(test, feature = "mixed_batch"))]
mod t21_u50_solo_route {
    use super::*;

    fn req(temperature: f64, seed: Option<i64>) -> GenerateRequest {
        let mut r = GenerateRequest {
            prompt_ids: vec![1, 2, 3],
            images: None,
            max_new_tokens: 8,
            sampling: SamplingParams::default(),
            stop_tokens: Vec::new(),
            stop_strings: Vec::new(),
        };
        r.sampling.temperature = temperature;
        r.sampling.seed = seed;
        r
    }

    #[test]
    fn continuation_reread_counts_generated_tokens_only() {
        assert_eq!(generated_reread(56, 56, 0), 0); // first leg: the prompt itself
        assert_eq!(generated_reread(56, 74, 73), 0); // promotion: only the last emitted token is read
        assert_eq!(generated_reread(55, 322, 0), 266); // slot not reused, everything re-read
        assert_eq!(generated_reread(2369, 2838, 2368), 468); // jobF: resumed at the prompt checkpoint
        assert_eq!(generated_reread(57, 300, 10), 242); // reuse inside the prompt counts from the prompt end
    }

    #[test]
    fn seeded_sampled_requests_take_the_solo_path() {
        assert!(StdioSubprocessEngine::needs_solo_path(&req(1.0, Some(1))));
        assert!(StdioSubprocessEngine::needs_solo_path(&req(0.7, Some(0))));
        assert!(!StdioSubprocessEngine::needs_solo_path(&req(1.0, None)));
        assert!(!StdioSubprocessEngine::needs_solo_path(&req(1.0, Some(-1))));
        assert!(!StdioSubprocessEngine::needs_solo_path(&req(0.0, Some(3))));
    }
}
