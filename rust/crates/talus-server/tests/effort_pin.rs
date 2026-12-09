//! Reasoning-effort handling per model family, pinned for every client value on every entry point that carries an
//! effort: Chat Completions `reasoning_effort`, `reasoning.effort` and `chat_template_kwargs.reasoning_effort`;
//! Anthropic `output_config.effort` and `reasoning_effort` (thinking enabled); Responses `reasoning.effort` (with the
//! server's default effort, as `/v1/responses` passes it).
//!
//! The effort semantics follow from the chat template the model ships (the dialect). Qwen3.8-27B and
//! Qwen3.8-Flash-Next ship `serve/chat_template.jinja`; its dialect is detected here. The other templates are not in
//! the tree: set `TALUS_EFFORT_TEMPLATES` to a folder with `glm53.jinja`, `mimo26.jinja`, `laguna21.jinja` and
//! `ds41.jinja` (each model's embedded `tokenizer.chat_template`) to check their detected dialect too.

use talus_server::frontend::{
    anthropic_to_messages_with_effort, openai_to_messages_with_effort, EffortDialect,
    TemplateKwargs,
};
use talus_server::json::JsonValue;
use talus_server::responses::template_kwargs as responses_template_kwargs;

const VALUES: &[Option<&str>] = &[
    None,
    Some("low"),
    Some("medium"),
    Some("high"),
    Some("xhigh"),
    Some("max"),
    Some("maximum"),
    Some("none"),
    Some("off"),
    Some("minimal"),
    Some("disabled"),
    Some("false"),
    Some("bogus"),
];

const ENTRIES: &[&str] = &[
    "oa.reasoning_effort",
    "oa.reasoning.effort",
    "oa.ctk",
    "an.output_config",
    "an.reasoning_effort",
    "rs.reasoning.effort",
];

/// The server's default `reasoning_effort` (config), which `/v1/responses` passes as the default.
const SERVER_DEFAULT_EFFORT: &str = "high";

fn kw_str(kw: &TemplateKwargs) -> String {
    format!(
        "think={:?} effort={:?}",
        kw.enable_thinking, kw.reasoning_effort
    )
}

fn body(entry: &str, v: Option<&str>) -> JsonValue {
    let mut s =
        String::from(r#"{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi"}]"#);
    if let Some(v) = v {
        let q = format!("{v:?}");
        s += &match entry {
            "oa.reasoning_effort" | "an.reasoning_effort" => format!(r#","reasoning_effort":{q}"#),
            "oa.reasoning.effort" | "rs.reasoning.effort" => {
                format!(r#","reasoning":{{"effort":{q}}}"#)
            }
            "oa.ctk" => format!(r#","chat_template_kwargs":{{"reasoning_effort":{q}}}"#),
            "an.output_config" => format!(r#","output_config":{{"effort":{q}}}"#),
            _ => unreachable!(),
        };
    }
    if entry.starts_with("an.") {
        s += r#","thinking":{"type":"enabled","budget_tokens":1024}"#;
    }
    s.push('}');
    JsonValue::parse(&s).unwrap()
}

fn outcome(d: EffortDialect, entry: &str, v: Option<&str>) -> String {
    let req = body(entry, v);
    let r = match &entry[..3] {
        "oa." => openai_to_messages_with_effort(&req, None, d).map(|(_, _, kw)| kw),
        "an." => anthropic_to_messages_with_effort(&req, false, None, d).map(|(_, _, kw)| kw),
        _ => responses_template_kwargs(&req, Some(SERVER_DEFAULT_EFFORT), d).map_err(|e| e.message),
    };
    match r {
        Ok(kw) => kw_str(&kw),
        Err(e) => format!("400 {e}"),
    }
}

fn table(d: EffortDialect) -> String {
    let mut out = String::new();
    for e in ENTRIES {
        for v in VALUES {
            out += &format!("{e} {} => {}\n", v.unwrap_or("(absent)"), outcome(d, e, *v));
        }
    }
    out
}

fn check(family: &str, d: EffortDialect, want: &str) {
    let got = table(d);
    if got != want {
        panic!("{family}: effort table changed\n--- got ---\n{got}--- want ---\n{want}");
    }
}

fn template_dir_dialect(name: &str) -> Option<EffortDialect> {
    let dir = std::env::var("TALUS_EFFORT_TEMPLATES").ok()?;
    let src = std::fs::read_to_string(std::path::Path::new(&dir).join(name))
        .expect("template in TALUS_EFFORT_TEMPLATES");
    Some(EffortDialect::of_template(&src))
}

const GENERIC: &str = concat!(
    "oa.reasoning_effort (absent) => think=None effort=None\n",
    "oa.reasoning_effort low => think=None effort=Some(\"low\")\n",
    "oa.reasoning_effort medium => think=None effort=Some(\"medium\")\n",
    "oa.reasoning_effort high => think=None effort=Some(\"xhigh\")\n",
    "oa.reasoning_effort xhigh => think=None effort=Some(\"xhigh\")\n",
    "oa.reasoning_effort max => 400 Unexpected reasoning effort max. Supported types are xhigh (default), high, medium, low, and none.\n",
    "oa.reasoning_effort maximum => 400 Unexpected reasoning effort maximum. Supported types are xhigh (default), high, medium, low, and none.\n",
    "oa.reasoning_effort none => think=Some(false) effort=None\n",
    "oa.reasoning_effort off => think=Some(false) effort=None\n",
    "oa.reasoning_effort minimal => think=Some(false) effort=None\n",
    "oa.reasoning_effort disabled => think=Some(false) effort=None\n",
    "oa.reasoning_effort false => 400 Unexpected reasoning effort false. Supported types are xhigh (default), high, medium, low, and none.\n",
    "oa.reasoning_effort bogus => 400 Unexpected reasoning effort bogus. Supported types are xhigh (default), high, medium, low, and none.\n",
    "oa.reasoning.effort (absent) => think=None effort=None\n",
    "oa.reasoning.effort low => think=None effort=Some(\"low\")\n",
    "oa.reasoning.effort medium => think=None effort=Some(\"medium\")\n",
    "oa.reasoning.effort high => think=None effort=Some(\"xhigh\")\n",
    "oa.reasoning.effort xhigh => think=None effort=Some(\"xhigh\")\n",
    "oa.reasoning.effort max => 400 Unexpected reasoning effort max. Supported types are xhigh (default), high, medium, low, and none.\n",
    "oa.reasoning.effort maximum => 400 Unexpected reasoning effort maximum. Supported types are xhigh (default), high, medium, low, and none.\n",
    "oa.reasoning.effort none => think=Some(false) effort=None\n",
    "oa.reasoning.effort off => think=Some(false) effort=None\n",
    "oa.reasoning.effort minimal => think=Some(false) effort=None\n",
    "oa.reasoning.effort disabled => think=Some(false) effort=None\n",
    "oa.reasoning.effort false => 400 Unexpected reasoning effort false. Supported types are xhigh (default), high, medium, low, and none.\n",
    "oa.reasoning.effort bogus => 400 Unexpected reasoning effort bogus. Supported types are xhigh (default), high, medium, low, and none.\n",
    "oa.ctk (absent) => think=None effort=None\n",
    "oa.ctk low => think=None effort=Some(\"low\")\n",
    "oa.ctk medium => think=None effort=Some(\"medium\")\n",
    "oa.ctk high => think=None effort=Some(\"xhigh\")\n",
    "oa.ctk xhigh => think=None effort=Some(\"xhigh\")\n",
    "oa.ctk max => 400 Unexpected reasoning effort max. Supported types are xhigh (default), high, medium, low, and none.\n",
    "oa.ctk maximum => 400 Unexpected reasoning effort maximum. Supported types are xhigh (default), high, medium, low, and none.\n",
    "oa.ctk none => think=Some(false) effort=None\n",
    "oa.ctk off => think=Some(false) effort=None\n",
    "oa.ctk minimal => think=Some(false) effort=None\n",
    "oa.ctk disabled => think=Some(false) effort=None\n",
    "oa.ctk false => 400 Unexpected reasoning effort false. Supported types are xhigh (default), high, medium, low, and none.\n",
    "oa.ctk bogus => 400 Unexpected reasoning effort bogus. Supported types are xhigh (default), high, medium, low, and none.\n",
    "an.output_config (absent) => think=None effort=None\n",
    "an.output_config low => think=None effort=Some(\"low\")\n",
    "an.output_config medium => think=None effort=Some(\"medium\")\n",
    "an.output_config high => think=None effort=Some(\"xhigh\")\n",
    "an.output_config xhigh => think=None effort=Some(\"xhigh\")\n",
    "an.output_config max => think=None effort=Some(\"xhigh\")\n",
    "an.output_config maximum => 400 Unexpected reasoning effort maximum\n",
    "an.output_config none => think=Some(false) effort=None\n",
    "an.output_config off => think=Some(false) effort=None\n",
    "an.output_config minimal => think=Some(false) effort=None\n",
    "an.output_config disabled => think=Some(false) effort=None\n",
    "an.output_config false => 400 Unexpected reasoning effort false\n",
    "an.output_config bogus => 400 Unexpected reasoning effort bogus\n",
    "an.reasoning_effort (absent) => think=None effort=None\n",
    "an.reasoning_effort low => think=None effort=Some(\"low\")\n",
    "an.reasoning_effort medium => think=None effort=Some(\"medium\")\n",
    "an.reasoning_effort high => think=None effort=Some(\"xhigh\")\n",
    "an.reasoning_effort xhigh => think=None effort=Some(\"xhigh\")\n",
    "an.reasoning_effort max => think=None effort=Some(\"xhigh\")\n",
    "an.reasoning_effort maximum => 400 Unexpected reasoning effort maximum\n",
    "an.reasoning_effort none => think=Some(false) effort=None\n",
    "an.reasoning_effort off => think=Some(false) effort=None\n",
    "an.reasoning_effort minimal => think=Some(false) effort=None\n",
    "an.reasoning_effort disabled => think=Some(false) effort=None\n",
    "an.reasoning_effort false => 400 Unexpected reasoning effort false\n",
    "an.reasoning_effort bogus => 400 Unexpected reasoning effort bogus\n",
    "rs.reasoning.effort (absent) => think=None effort=Some(\"high\")\n",
    "rs.reasoning.effort low => think=None effort=Some(\"low\")\n",
    "rs.reasoning.effort medium => think=None effort=Some(\"medium\")\n",
    "rs.reasoning.effort high => think=None effort=Some(\"xhigh\")\n",
    "rs.reasoning.effort xhigh => think=None effort=Some(\"xhigh\")\n",
    "rs.reasoning.effort max => 400 reasoning.effort: unsupported value \"max\" (expected low, medium, high, xhigh, or none)\n",
    "rs.reasoning.effort maximum => 400 reasoning.effort: unsupported value \"maximum\" (expected low, medium, high, xhigh, or none)\n",
    "rs.reasoning.effort none => think=Some(false) effort=None\n",
    "rs.reasoning.effort off => think=Some(false) effort=None\n",
    "rs.reasoning.effort minimal => think=Some(false) effort=None\n",
    "rs.reasoning.effort disabled => think=Some(false) effort=None\n",
    "rs.reasoning.effort false => 400 reasoning.effort: unsupported value \"false\" (expected low, medium, high, xhigh, or none)\n",
    "rs.reasoning.effort bogus => 400 reasoning.effort: unsupported value \"bogus\" (expected low, medium, high, xhigh, or none)\n",
);

const QWEN4: &str = concat!(
    "oa.reasoning_effort (absent) => think=None effort=None\n",
    "oa.reasoning_effort low => think=None effort=Some(\"low\")\n",
    "oa.reasoning_effort medium => think=None effort=Some(\"high\")\n",
    "oa.reasoning_effort high => think=None effort=Some(\"high\")\n",
    "oa.reasoning_effort xhigh => think=None effort=Some(\"xhigh\")\n",
    "oa.reasoning_effort max => think=None effort=Some(\"xhigh\")\n",
    "oa.reasoning_effort maximum => think=None effort=Some(\"xhigh\")\n",
    "oa.reasoning_effort none => think=Some(false) effort=None\n",
    "oa.reasoning_effort off => think=Some(false) effort=None\n",
    "oa.reasoning_effort minimal => think=Some(false) effort=None\n",
    "oa.reasoning_effort disabled => think=Some(false) effort=None\n",
    "oa.reasoning_effort false => think=Some(false) effort=None\n",
    "oa.reasoning_effort bogus => 400 Unexpected reasoning effort bogus. Supported types for this model are low, medium (runs as high), high (default), xhigh, max (runs as xhigh), and none.\n",
    "oa.reasoning.effort (absent) => think=None effort=None\n",
    "oa.reasoning.effort low => think=None effort=Some(\"low\")\n",
    "oa.reasoning.effort medium => think=None effort=Some(\"high\")\n",
    "oa.reasoning.effort high => think=None effort=Some(\"high\")\n",
    "oa.reasoning.effort xhigh => think=None effort=Some(\"xhigh\")\n",
    "oa.reasoning.effort max => think=None effort=Some(\"xhigh\")\n",
    "oa.reasoning.effort maximum => think=None effort=Some(\"xhigh\")\n",
    "oa.reasoning.effort none => think=Some(false) effort=None\n",
    "oa.reasoning.effort off => think=Some(false) effort=None\n",
    "oa.reasoning.effort minimal => think=Some(false) effort=None\n",
    "oa.reasoning.effort disabled => think=Some(false) effort=None\n",
    "oa.reasoning.effort false => think=Some(false) effort=None\n",
    "oa.reasoning.effort bogus => 400 Unexpected reasoning effort bogus. Supported types for this model are low, medium (runs as high), high (default), xhigh, max (runs as xhigh), and none.\n",
    "oa.ctk (absent) => think=None effort=None\n",
    "oa.ctk low => think=None effort=Some(\"low\")\n",
    "oa.ctk medium => think=None effort=Some(\"high\")\n",
    "oa.ctk high => think=None effort=Some(\"high\")\n",
    "oa.ctk xhigh => think=None effort=Some(\"xhigh\")\n",
    "oa.ctk max => think=None effort=Some(\"xhigh\")\n",
    "oa.ctk maximum => think=None effort=Some(\"xhigh\")\n",
    "oa.ctk none => think=Some(false) effort=None\n",
    "oa.ctk off => think=Some(false) effort=None\n",
    "oa.ctk minimal => think=Some(false) effort=None\n",
    "oa.ctk disabled => think=Some(false) effort=None\n",
    "oa.ctk false => think=Some(false) effort=None\n",
    "oa.ctk bogus => 400 Unexpected reasoning effort bogus. Supported types for this model are low, medium (runs as high), high (default), xhigh, max (runs as xhigh), and none.\n",
    "an.output_config (absent) => think=None effort=None\n",
    "an.output_config low => think=None effort=Some(\"low\")\n",
    "an.output_config medium => think=None effort=Some(\"high\")\n",
    "an.output_config high => think=None effort=Some(\"high\")\n",
    "an.output_config xhigh => think=None effort=Some(\"xhigh\")\n",
    "an.output_config max => think=None effort=Some(\"xhigh\")\n",
    "an.output_config maximum => think=None effort=Some(\"xhigh\")\n",
    "an.output_config none => think=Some(false) effort=None\n",
    "an.output_config off => think=Some(false) effort=None\n",
    "an.output_config minimal => think=Some(false) effort=None\n",
    "an.output_config disabled => think=Some(false) effort=None\n",
    "an.output_config false => think=Some(false) effort=None\n",
    "an.output_config bogus => 400 Unexpected reasoning effort bogus. Supported types for this model are low, medium (runs as high), high (default), xhigh, max (runs as xhigh), and none.\n",
    "an.reasoning_effort (absent) => think=None effort=None\n",
    "an.reasoning_effort low => think=None effort=Some(\"low\")\n",
    "an.reasoning_effort medium => think=None effort=Some(\"high\")\n",
    "an.reasoning_effort high => think=None effort=Some(\"high\")\n",
    "an.reasoning_effort xhigh => think=None effort=Some(\"xhigh\")\n",
    "an.reasoning_effort max => think=None effort=Some(\"xhigh\")\n",
    "an.reasoning_effort maximum => think=None effort=Some(\"xhigh\")\n",
    "an.reasoning_effort none => think=Some(false) effort=None\n",
    "an.reasoning_effort off => think=Some(false) effort=None\n",
    "an.reasoning_effort minimal => think=Some(false) effort=None\n",
    "an.reasoning_effort disabled => think=Some(false) effort=None\n",
    "an.reasoning_effort false => think=Some(false) effort=None\n",
    "an.reasoning_effort bogus => 400 Unexpected reasoning effort bogus. Supported types for this model are low, medium (runs as high), high (default), xhigh, max (runs as xhigh), and none.\n",
    "rs.reasoning.effort (absent) => think=None effort=Some(\"high\")\n",
    "rs.reasoning.effort low => think=None effort=Some(\"low\")\n",
    "rs.reasoning.effort medium => think=None effort=Some(\"high\")\n",
    "rs.reasoning.effort high => think=None effort=Some(\"high\")\n",
    "rs.reasoning.effort xhigh => think=None effort=Some(\"xhigh\")\n",
    "rs.reasoning.effort max => think=None effort=Some(\"xhigh\")\n",
    "rs.reasoning.effort maximum => think=None effort=Some(\"xhigh\")\n",
    "rs.reasoning.effort none => think=Some(false) effort=None\n",
    "rs.reasoning.effort off => think=Some(false) effort=None\n",
    "rs.reasoning.effort minimal => think=Some(false) effort=None\n",
    "rs.reasoning.effort disabled => think=Some(false) effort=None\n",
    "rs.reasoning.effort false => think=Some(false) effort=None\n",
    "rs.reasoning.effort bogus => 400 reasoning.effort: Unexpected reasoning effort bogus. Supported types for this model are low, medium (runs as high), high (default), xhigh, max (runs as xhigh), and none.\n",
);

const DS41: &str = concat!(
    "oa.reasoning_effort (absent) => think=None effort=None\n",
    "oa.reasoning_effort low => think=None effort=Some(\"low\")\n",
    "oa.reasoning_effort medium => think=None effort=Some(\"high\")\n",
    "oa.reasoning_effort high => think=None effort=Some(\"high\")\n",
    "oa.reasoning_effort xhigh => think=None effort=Some(\"high\")\n",
    "oa.reasoning_effort max => think=None effort=Some(\"max\")\n",
    "oa.reasoning_effort maximum => 400 Unexpected reasoning effort maximum. Supported types are low, high (default), max, and none.\n",
    "oa.reasoning_effort none => think=Some(false) effort=None\n",
    "oa.reasoning_effort off => think=Some(false) effort=None\n",
    "oa.reasoning_effort minimal => think=None effort=Some(\"low\")\n",
    "oa.reasoning_effort disabled => think=Some(false) effort=None\n",
    "oa.reasoning_effort false => 400 Unexpected reasoning effort false. Supported types are low, high (default), max, and none.\n",
    "oa.reasoning_effort bogus => 400 Unexpected reasoning effort bogus. Supported types are low, high (default), max, and none.\n",
    "oa.reasoning.effort (absent) => think=None effort=None\n",
    "oa.reasoning.effort low => think=None effort=Some(\"low\")\n",
    "oa.reasoning.effort medium => think=None effort=Some(\"high\")\n",
    "oa.reasoning.effort high => think=None effort=Some(\"high\")\n",
    "oa.reasoning.effort xhigh => think=None effort=Some(\"high\")\n",
    "oa.reasoning.effort max => think=None effort=Some(\"max\")\n",
    "oa.reasoning.effort maximum => 400 Unexpected reasoning effort maximum. Supported types are low, high (default), max, and none.\n",
    "oa.reasoning.effort none => think=Some(false) effort=None\n",
    "oa.reasoning.effort off => think=Some(false) effort=None\n",
    "oa.reasoning.effort minimal => think=None effort=Some(\"low\")\n",
    "oa.reasoning.effort disabled => think=Some(false) effort=None\n",
    "oa.reasoning.effort false => 400 Unexpected reasoning effort false. Supported types are low, high (default), max, and none.\n",
    "oa.reasoning.effort bogus => 400 Unexpected reasoning effort bogus. Supported types are low, high (default), max, and none.\n",
    "oa.ctk (absent) => think=None effort=None\n",
    "oa.ctk low => think=None effort=Some(\"low\")\n",
    "oa.ctk medium => think=None effort=Some(\"high\")\n",
    "oa.ctk high => think=None effort=Some(\"high\")\n",
    "oa.ctk xhigh => think=None effort=Some(\"high\")\n",
    "oa.ctk max => think=None effort=Some(\"max\")\n",
    "oa.ctk maximum => 400 Unexpected reasoning effort maximum. Supported types are low, high (default), max, and none.\n",
    "oa.ctk none => think=Some(false) effort=None\n",
    "oa.ctk off => think=Some(false) effort=None\n",
    "oa.ctk minimal => think=None effort=Some(\"low\")\n",
    "oa.ctk disabled => think=Some(false) effort=None\n",
    "oa.ctk false => 400 Unexpected reasoning effort false. Supported types are low, high (default), max, and none.\n",
    "oa.ctk bogus => 400 Unexpected reasoning effort bogus. Supported types are low, high (default), max, and none.\n",
    "an.output_config (absent) => think=None effort=None\n",
    "an.output_config low => think=None effort=Some(\"low\")\n",
    "an.output_config medium => think=None effort=Some(\"high\")\n",
    "an.output_config high => think=None effort=Some(\"high\")\n",
    "an.output_config xhigh => think=None effort=Some(\"high\")\n",
    "an.output_config max => think=None effort=Some(\"max\")\n",
    "an.output_config maximum => 400 Unexpected reasoning effort maximum. Supported types are low, high (default), max, and none.\n",
    "an.output_config none => think=Some(false) effort=None\n",
    "an.output_config off => think=Some(false) effort=None\n",
    "an.output_config minimal => think=None effort=Some(\"low\")\n",
    "an.output_config disabled => think=Some(false) effort=None\n",
    "an.output_config false => 400 Unexpected reasoning effort false. Supported types are low, high (default), max, and none.\n",
    "an.output_config bogus => 400 Unexpected reasoning effort bogus. Supported types are low, high (default), max, and none.\n",
    "an.reasoning_effort (absent) => think=None effort=None\n",
    "an.reasoning_effort low => think=None effort=Some(\"low\")\n",
    "an.reasoning_effort medium => think=None effort=Some(\"high\")\n",
    "an.reasoning_effort high => think=None effort=Some(\"high\")\n",
    "an.reasoning_effort xhigh => think=None effort=Some(\"high\")\n",
    "an.reasoning_effort max => think=None effort=Some(\"max\")\n",
    "an.reasoning_effort maximum => 400 Unexpected reasoning effort maximum. Supported types are low, high (default), max, and none.\n",
    "an.reasoning_effort none => think=Some(false) effort=None\n",
    "an.reasoning_effort off => think=Some(false) effort=None\n",
    "an.reasoning_effort minimal => think=None effort=Some(\"low\")\n",
    "an.reasoning_effort disabled => think=Some(false) effort=None\n",
    "an.reasoning_effort false => 400 Unexpected reasoning effort false. Supported types are low, high (default), max, and none.\n",
    "an.reasoning_effort bogus => 400 Unexpected reasoning effort bogus. Supported types are low, high (default), max, and none.\n",
    "rs.reasoning.effort (absent) => think=None effort=Some(\"high\")\n",
    "rs.reasoning.effort low => think=None effort=Some(\"low\")\n",
    "rs.reasoning.effort medium => think=None effort=Some(\"medium\")\n",
    "rs.reasoning.effort high => think=None effort=Some(\"xhigh\")\n",
    "rs.reasoning.effort xhigh => think=None effort=Some(\"xhigh\")\n",
    "rs.reasoning.effort max => 400 reasoning.effort: unsupported value \"max\" (expected low, medium, high, xhigh, or none)\n",
    "rs.reasoning.effort maximum => 400 reasoning.effort: unsupported value \"maximum\" (expected low, medium, high, xhigh, or none)\n",
    "rs.reasoning.effort none => think=Some(false) effort=None\n",
    "rs.reasoning.effort off => think=Some(false) effort=None\n",
    "rs.reasoning.effort minimal => think=Some(false) effort=None\n",
    "rs.reasoning.effort disabled => think=Some(false) effort=None\n",
    "rs.reasoning.effort false => 400 reasoning.effort: unsupported value \"false\" (expected low, medium, high, xhigh, or none)\n",
    "rs.reasoning.effort bogus => 400 reasoning.effort: unsupported value \"bogus\" (expected low, medium, high, xhigh, or none)\n",
);

#[test]
fn effort_pin_qwen38_27b_and_flash_next() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let src = std::fs::read_to_string(root.join("serve/chat_template.jinja")).unwrap();
    check("qwen3.8", EffortDialect::of_template(&src), GENERIC);
}

#[test]
fn effort_pin_glm53() {
    let d = template_dir_dialect("glm53.jinja").unwrap_or(EffortDialect::Generic);
    check("glm-5.3", d, GENERIC);
}

#[test]
fn effort_pin_mimo26() {
    let d = template_dir_dialect("mimo26.jinja").unwrap_or(EffortDialect::Generic);
    check("mimo-v2.6", d, GENERIC);
}

#[test]
fn effort_pin_laguna21() {
    let d = template_dir_dialect("laguna21.jinja").unwrap_or(EffortDialect::Generic);
    check("laguna-s-2.1", d, GENERIC);
}

#[test]
fn effort_pin_ds41() {
    let d = template_dir_dialect("ds41.jinja").unwrap_or(EffortDialect::Ds41);
    check("deepseek-v4.1", d, DS41);
}

/// Qwen4-35B-A3B's template (`tests/data`, the GGUF's embedded `tokenizer.chat_template`).
fn qwen4_template() -> String {
    std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/data/qwen4-35b-a3b.chat_template.jinja"),
    )
    .unwrap()
}

#[test]
fn effort_pin_qwen4() {
    check(
        "qwen4-35b-a3b",
        EffortDialect::of_template(&qwen4_template()),
        QWEN4,
    );
}

fn kwargs(
    d: EffortDialect,
    entry: &str,
    v: Option<&str>,
) -> Result<(Vec<JsonValue>, TemplateKwargs), String> {
    let req = body(entry, v);
    match &entry[..3] {
        "oa." => openai_to_messages_with_effort(&req, None, d).map(|(m, _, kw)| (m, kw)),
        "an." => anthropic_to_messages_with_effort(&req, false, None, d).map(|(m, _, kw)| (m, kw)),
        _ => responses_template_kwargs(&req, Some(SERVER_DEFAULT_EFFORT), d)
            .map(|kw| {
                (
                    vec![JsonValue::parse(r#"{"role":"user","content":"hi"}"#).unwrap()],
                    kw,
                )
            })
            .map_err(|e| e.message),
    }
}

/// Every client value the server accepts for Qwen4 renders with the real Qwen4 template (no template raise), on
/// every entry point; values it refuses are a 400 naming the accepted ones, before the template is reached.
#[test]
fn qwen4_template_renders_every_accepted_effort() {
    let tpl = talus_text::ChatTemplate::from_str(&qwen4_template()).expect("template compiles");
    let d = EffortDialect::of_template(&qwen4_template());
    assert_eq!(d, EffortDialect::Qwen4);
    for e in ENTRIES {
        for v in VALUES {
            let label = format!("{e} {}", v.unwrap_or("(absent)"));
            let (msgs, kw) = match kwargs(d, e, *v) {
                Ok(x) => x,
                Err(err) => {
                    assert_eq!(*v, Some("bogus"), "{label}: {err}");
                    assert!(
                        err.contains("low, medium (runs as high), high (default), xhigh"),
                        "{label}: {err}"
                    );
                    continue;
                }
            };
            let s_msgs: Vec<serde_json::Value> = msgs
                .iter()
                .map(talus_server::frontend::to_serde_value)
                .collect();
            let out = tpl
                .render(&s_msgs, None, true, Some(&kw.template_map()))
                .unwrap_or_else(|err| panic!("{label}: template raised: {err}"));
            let want = if kw.enable_thinking == Some(false) {
                "off"
            } else {
                kw.reasoning_effort.as_deref().unwrap_or("high")
            };
            assert!(
                out.contains(&format!("Reasoning effort is set to {want}.")),
                "{label}\n{out}"
            );
            assert_eq!(
                out.ends_with("<think></think>"),
                want == "off",
                "{label}\n{out}"
            );
        }
    }
    // The generic mapping (before this change) reached the template with values it refuses.
    let (msgs, kw) = kwargs(
        EffortDialect::Generic,
        "oa.reasoning_effort",
        Some("medium"),
    )
    .unwrap();
    let s_msgs: Vec<serde_json::Value> = msgs
        .iter()
        .map(talus_server::frontend::to_serde_value)
        .collect();
    assert!(tpl
        .render(&s_msgs, None, true, Some(&kw.template_map()))
        .is_err());
}

/// The Qwen4 key matches only the Qwen4 template among the shipped ones in the tree.
#[test]
fn qwen4_dialect_is_keyed_on_its_template() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let fnx = std::fs::read_to_string(root.join("serve/chat_template.jinja")).unwrap();
    assert_eq!(EffortDialect::of_template(&fnx), EffortDialect::Generic);
    assert_eq!(
        EffortDialect::of_template(&qwen4_template()),
        EffortDialect::Qwen4
    );
}

/// The server's configured default effort (`reasoning_effort` in the run config, "high" unless set) reaches only the
/// Responses path (Chat Completions and Anthropic get no server default; the template's own default, high, applies).
/// For Qwen4 with no client value it goes through the same mapping: mapped, or a clean 400, never a template raise.
#[test]
fn qwen4_server_default_effort_on_responses() {
    let tpl = talus_text::ChatTemplate::from_str(&qwen4_template()).expect("template compiles");
    let req = body("rs.reasoning.effort", None);
    let user = vec![talus_server::frontend::to_serde_value(
        &JsonValue::parse(r#"{"role":"user","content":"hi"}"#).unwrap(),
    )];
    let mut got = String::new();
    for d in [
        "high", "medium", "max", "maximum", "xhigh", "low", "none", "false", "bogus",
    ] {
        match responses_template_kwargs(&req, Some(d), EffortDialect::Qwen4) {
            Ok(kw) => {
                tpl.render(&user, None, true, Some(&kw.template_map()))
                    .unwrap_or_else(|e| panic!("default {d}: template raised: {e}"));
                got += &format!("default {d} => {}\n", kw_str(&kw));
            }
            Err(e) => got += &format!("default {d} => {} {}\n", e.status, e.message),
        }
    }
    let want = concat!(
        "default high => think=None effort=Some(\"high\")\n",
        "default medium => think=None effort=Some(\"high\")\n",
        "default max => think=None effort=Some(\"xhigh\")\n",
        "default maximum => think=None effort=Some(\"xhigh\")\n",
        "default xhigh => think=None effort=Some(\"xhigh\")\n",
        "default low => think=None effort=Some(\"low\")\n",
        "default none => think=Some(false) effort=None\n",
        "default false => think=Some(false) effort=None\n",
        "default bogus => 400 server reasoning_effort setting: Unexpected reasoning effort bogus. Supported types for \
         this model are low, medium (runs as high), high (default), xhigh, max (runs as xhigh), and none.\n",
    );
    assert_eq!(got, want);
    // a client value still wins over the configured default
    let kw = responses_template_kwargs(
        &body("rs.reasoning.effort", Some("low")),
        Some("bogus"),
        EffortDialect::Qwen4,
    )
    .unwrap();
    assert_eq!(kw.reasoning_effort.as_deref(), Some("low"));
    // before: the generic path passed a configured "medium" straight to the template, which raised
    let kw = responses_template_kwargs(&req, Some("medium"), EffortDialect::Generic).unwrap();
    assert!(tpl
        .render(&user, None, true, Some(&kw.template_map()))
        .is_err());
}
