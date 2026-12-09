//! Chat template rendering, OpenAI & Anthropic request normalization, and streaming `OutputParser`
//! (`<think>` reasoning, Qwen XML `<function=...><parameter=...>`, JSON tool calls, and GLM `<arg_key>...<arg_value>`).

use crate::code_span::CodeSpans;
use crate::json::{next_hex_id, JsonValue};

pub const THINK_OPEN: &str = "<think>";
pub const THINK_CLOSE: &str = "</think>";
pub const TOOL_OPEN: &str = "<tool_call>";
pub const TOOL_CLOSE: &str = "</tool_call>";
pub const FUNC_OPEN: &str = "<function=";
pub const FUNC_CLOSE: &str = "</function>";
pub const ARG_KEY_OPEN: &str = "<arg_key>";
pub const ARG_KEY_CLOSE: &str = "</arg_key>";
pub const ARG_VAL_OPEN: &str = "<arg_value>";
pub const ARG_VAL_CLOSE: &str = "</arg_value>";

#[derive(Clone, Debug, PartialEq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: JsonValue,
}

#[derive(Clone, Debug, PartialEq)]
pub enum EventKind {
    Reasoning,
    Content,
    ToolStart,
    ToolArgs,
    ToolCall,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Event {
    pub kind: EventKind,
    pub text: String,
    pub call: Option<ToolCall>,
}

impl Event {
    pub fn reasoning(text: impl Into<String>) -> Self {
        Self {
            kind: EventKind::Reasoning,
            text: text.into(),
            call: None,
        }
    }

    pub fn content(text: impl Into<String>) -> Self {
        Self {
            kind: EventKind::Content,
            text: text.into(),
            call: None,
        }
    }

    pub fn tool_start(call: ToolCall) -> Self {
        Self {
            kind: EventKind::ToolStart,
            text: String::new(),
            call: Some(call),
        }
    }

    pub fn tool_args(text: impl Into<String>, call: ToolCall) -> Self {
        Self {
            kind: EventKind::ToolArgs,
            text: text.into(),
            call: Some(call),
        }
    }

    pub fn tool_call(call: ToolCall) -> Self {
        Self {
            kind: EventKind::ToolCall,
            text: String::new(),
            call: Some(call),
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct TemplateKwargs {
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<String>,
    pub preserve_thinking: Option<bool>,
    pub add_generation_prompt: bool,
}

impl TemplateKwargs {
    pub fn thinking_enabled(&self) -> bool {
        self.enable_thinking != Some(false)
    }

    /// The kwargs the chat template is rendered with.
    pub fn template_map(&self) -> serde_json::Map<String, serde_json::Value> {
        let mut m = serde_json::Map::new();
        if let Some(et) = self.enable_thinking {
            m.insert("enable_thinking".to_string(), serde_json::Value::Bool(et));
        }
        if let Some(ref eff) = self.reasoning_effort {
            m.insert(
                "reasoning_effort".to_string(),
                serde_json::Value::String(eff.clone()),
            );
        }
        if let Some(pt) = self.preserve_thinking {
            m.insert("preserve_thinking".to_string(), serde_json::Value::Bool(pt));
        }
        m
    }
}

/// Message suffix of a non-text content part refusal; `content_err_code` maps it to `unsupported_content`.
pub const UNSUPPORTED_CONTENT_SUFFIX: &str = " input is not supported by this model";

/// The 400 message for a non-text content part (`image input is not supported by this model`, ...).
pub fn unsupported_content_msg(part_type: &str, part: &JsonValue) -> String {
    let t = part_type.to_ascii_lowercase();
    let kind = if t.contains("image")
        || part.contains_key("image")
        || part.contains_key("image_url")
        || part.contains_key("source")
    {
        "image"
    } else if t.contains("audio") {
        "audio"
    } else if t.contains("video") {
        "video"
    } else if t.contains("file") || t == "document" {
        "file"
    } else {
        "non-text"
    };
    format!("{kind}{UNSUPPORTED_CONTENT_SUFFIX}")
}

/// The OpenAI error `code` for a request error message: `unsupported_content` for a refused non-text part.
pub fn content_err_code(msg: &str) -> Option<&'static str> {
    msg.ends_with(UNSUPPORTED_CONTENT_SUFFIX)
        .then_some("unsupported_content")
        .or_else(|| crate::vision::err_code(msg))
}

/// Extract text from a content field (string, array of content parts, or null).
pub fn text_of_content(content: Option<&JsonValue>) -> Result<String, String> {
    match content {
        None | Some(JsonValue::Null) => Ok(String::new()),
        Some(JsonValue::Str(s)) => Ok(s.clone()),
        Some(JsonValue::Array(parts)) => {
            let mut out = Vec::new();
            for p in parts {
                match p {
                    JsonValue::Str(s) => out.push(s.clone()),
                    JsonValue::Object(_) => {
                        let t = p.get_str("type").unwrap_or("text");
                        if t == "text"
                            || t == "input_text"
                            || t == "output_text"
                            || p.contains_key("text")
                        {
                            let txt = p.get_str("text").ok_or_else(|| {
                                "content part is missing string 'text'".to_string()
                            })?;
                            out.push(txt.to_string());
                        } else if t == "refusal" {
                            // an assistant refusal part replayed from history: text-only, nothing to render (as before)
                        } else {
                            // image_url / input_image when vision is enabled: insert marker expanded before tokenization
                            if let Some(marker) = crate::vision::image_part_text(t, p)? {
                                out.push(marker);
                                continue;
                            }
                            // image_url / input_image / input_audio / file / ...: no encoder for it, so
                            // refuse (HTTP 400 unsupported_content) instead of answering without the input
                            return Err(unsupported_content_msg(t, p));
                        }
                    }
                    _ => return Err("content part must be an object or string".to_string()),
                }
            }
            Ok(out.join(""))
        }
        _ => Err("message content must be a string, array, or null".to_string()),
    }
}

/// Normalize a tools list (OpenAI or Anthropic style) into the template's `[{"name", "description", "parameters"}]`.
pub fn clean_tools(raw_tools: Option<&JsonValue>) -> Result<Option<Vec<JsonValue>>, String> {
    let tools_val = match raw_tools {
        None | Some(JsonValue::Null) => return Ok(None),
        Some(JsonValue::Str(s)) => {
            if s.trim().is_empty() {
                return Ok(None);
            }
            let parsed = JsonValue::parse(s)
                .map_err(|_| "tools: must be a list of tool definitions".to_string())?;
            return clean_tools(Some(&parsed));
        }
        Some(v) => v,
    };
    let arr = tools_val
        .as_array()
        .ok_or_else(|| "tools: must be a list of tool definitions".to_string())?;
    if arr.is_empty() {
        return Ok(None);
    }
    let mut out = Vec::with_capacity(arr.len());
    for t in arr {
        let obj = if let Some(inner) = t.get("function") {
            if inner.is_object() {
                inner
            } else {
                t
            }
        } else {
            t
        };
        if !obj.is_object() {
            return Err("tool definition must be an object".to_string());
        }
        let name = obj
            .get_str("name")
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "tool definition is missing a non-empty 'name'".to_string())?;
        let desc = obj.get_str("description").unwrap_or("");
        let params_raw = obj.get("parameters").or_else(|| obj.get("input_schema"));
        let params = match params_raw {
            None | Some(JsonValue::Null) => JsonValue::empty_obj(),
            Some(JsonValue::Str(s)) => {
                if s.trim().is_empty() {
                    JsonValue::empty_obj()
                } else {
                    let p = JsonValue::parse(s).map_err(|_| {
                        format!("tool {name:?}: parameters must be a JSON Schema object")
                    })?;
                    if !p.is_object() {
                        return Err(format!(
                            "tool {name:?}: parameters must be a JSON Schema object"
                        ));
                    }
                    p
                }
            }
            Some(v) if v.is_object() => v.clone(),
            _ => {
                return Err(format!(
                    "tool {name:?}: parameters must be a JSON Schema object"
                ));
            }
        };
        out.push(JsonValue::obj(vec![
            ("name", JsonValue::from(name)),
            ("description", JsonValue::from(desc)),
            ("parameters", params),
        ]));
    }
    Ok(Some(out))
}

/// Normalize `tool_choice` into `("auto" | "none" | "required" | "function", Option<name>)`.
pub fn tool_choice_of(
    choice: Option<&JsonValue>,
) -> Result<(&'static str, Option<String>), String> {
    let c = match choice {
        None | Some(JsonValue::Null) => return Ok(("auto", None)),
        Some(v) => v,
    };
    if let Some(s) = c.as_str() {
        return match s {
            "auto" => Ok(("auto", None)),
            "none" => Ok(("none", None)),
            "required" | "any" => Ok(("required", None)),
            _ => Err(format!(
                "tool_choice: expected 'auto', 'none', or 'required', got {s:?}"
            )),
        };
    }
    if c.is_object() {
        let kind = c.get_str("type").unwrap_or("");
        match kind {
            "auto" => return Ok(("auto", None)),
            "none" => return Ok(("none", None)),
            "any" | "required" => return Ok(("required", None)),
            "function" | "tool" | "custom" => {
                let name = c
                    .get("function")
                    .and_then(|f| f.get_str("name"))
                    .or_else(|| c.get_str("name"))
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| "tool_choice is missing a tool name".to_string())?;
                return Ok(("function", Some(name.to_string())));
            }
            _ => {}
        }
    }
    Err("invalid tool_choice".to_string())
}

/// Compute forced tool call opening if `tool_choice` requires a specific tool or any tool.
pub fn forced_call(
    choice: Option<&JsonValue>,
    tools: Option<&[JsonValue]>,
) -> Result<Option<String>, String> {
    let (mode, name) = tool_choice_of(choice)?;
    match mode {
        "auto" | "none" => Ok(None),
        "required" => {
            let list = tools.filter(|t| !t.is_empty()).ok_or_else(|| {
                "tool_choice requires a tool call, but the request has no tools".to_string()
            })?;
            if list.len() == 1 {
                let n = list[0].get_str("name").unwrap_or("");
                Ok(Some(format!("{TOOL_OPEN}\n{FUNC_OPEN}{n}>\n")))
            } else {
                Ok(Some(format!("{TOOL_OPEN}\n{FUNC_OPEN}")))
            }
        }
        "function" => {
            let target = name.unwrap();
            let list = tools.unwrap_or(&[]);
            if !list
                .iter()
                .any(|t| t.get_str("name") == Some(target.as_str()))
            {
                return Err(format!("tool_choice names unknown tool {target:?}"));
            }
            Ok(Some(format!("{TOOL_OPEN}\n{FUNC_OPEN}{target}>\n")))
        }
        _ => Ok(None),
    }
}

pub type NormalizedMessages = (Vec<JsonValue>, Option<Vec<JsonValue>>, TemplateKwargs);

/// Convert OpenAI `/v1/chat/completions` request into normalized messages, tools, and template kwargs.
pub fn openai_to_messages(req: &JsonValue) -> Result<NormalizedMessages, String> {
    openai_to_messages_with_effort(req, None, EffortDialect::Generic)
}

/// DeepSeek V4.x chat templates (DSML tool calls) take system turns anywhere in the conversation and the efforts
/// low / high / max (official encoding: low 50, high and xhigh 75, max 100). Templates that contain the DSML marker
/// get these semantics; all others keep the generic ones.
pub fn is_ds41_template(src: &str) -> bool {
    src.contains("\u{ff5c}DSML\u{ff5c}")
}

/// Qwen4-35B-A3B's chat template takes the efforts xhigh, high (its default), low and off, and raises on any other
/// value. Keyed on the template's own check of that list, so it follows the loaded template, not a build feature.
pub fn is_qwen4_template(src: &str) -> bool {
    src.contains("Supported efforts are xhigh, high, low and off")
}

/// Which effort semantics the loaded chat template gets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EffortDialect {
    Generic,
    /// DeepSeek V4.x ([`is_ds41_template`]): also takes system turns anywhere in the conversation.
    Ds41,
    /// Qwen4-35B-A3B ([`is_qwen4_template`]).
    Qwen4,
}

impl EffortDialect {
    pub fn of_template(src: &str) -> Self {
        if is_ds41_template(src) {
            Self::Ds41
        } else if is_qwen4_template(src) {
            Self::Qwen4
        } else {
            Self::Generic
        }
    }

    fn is_ds41(self) -> bool {
        self == Self::Ds41
    }

    /// The template effort for a client value: `Ok(None)` turns thinking off. `Generic` is not handled here (its
    /// per-endpoint mappings predate this and stay as they are).
    fn map(self, eff: &str) -> Option<Result<Option<String>, String>> {
        match self {
            Self::Generic => None,
            Self::Ds41 => Some(ds41_effort(eff)),
            Self::Qwen4 => Some(qwen4_effort(eff)),
        }
    }
}

/// Effort for the Qwen4 template: the common client values land on the four it takes; `Ok(None)` turns thinking off.
pub(crate) fn qwen4_effort(eff: &str) -> Result<Option<String>, String> {
    match eff {
        "none" | "off" | "minimal" | "disabled" | "false" => Ok(None),
        "low" | "high" | "xhigh" => Ok(Some(eff.to_string())),
        "medium" => Ok(Some("high".to_string())),
        "max" | "maximum" => Ok(Some("xhigh".to_string())),
        other => Err(format!(
            "Unexpected reasoning effort {other}. Supported types for this model are low, medium (runs as high), \
             high (default), xhigh, max (runs as xhigh), and none."
        )),
    }
}

/// Effort for a DeepSeek V4.x template: `Ok(None)` turns thinking off.
fn ds41_effort(eff: &str) -> Result<Option<String>, String> {
    match eff {
        "none" | "off" | "disabled" => Ok(None),
        "low" | "high" | "max" => Ok(Some(eff.to_string())),
        "minimal" => Ok(Some("low".to_string())),
        // Not in the official encoding: medium takes the default (as llama.cpp does), xhigh is high there.
        "medium" | "xhigh" => Ok(Some("high".to_string())),
        other => Err(format!(
            "Unexpected reasoning effort {other}. Supported types are low, high (default), max, and none."
        )),
    }
}

pub fn openai_to_messages_with_effort(
    req: &JsonValue,
    default_effort: Option<&str>,
    dialect: EffortDialect,
) -> Result<NormalizedMessages, String> {
    if !req.is_object() {
        return Err("request body must be a JSON object".to_string());
    }
    let raw_msgs = req
        .get("messages")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "messages: expected a non-empty list of messages".to_string())?;
    if raw_msgs.is_empty() {
        return Err("messages: expected a non-empty list of messages".to_string());
    }

    let mut sys_parts: Vec<String> = Vec::new();
    let mut rest_msgs: Vec<JsonValue> = Vec::new();

    for m in raw_msgs {
        if !m.is_object() {
            return Err("each message must be a JSON object".to_string());
        }
        let role = m
            .get_str("role")
            .ok_or_else(|| "message is missing 'role'".to_string())?;
        if role == "system" || role == "developer" {
            let txt = text_of_content(m.get("content"))?;
            if !txt.trim().is_empty() {
                if rest_msgs.is_empty() {
                    sys_parts.push(txt);
                } else if dialect.is_ds41() {
                    rest_msgs.push(JsonValue::obj(vec![
                        ("role", JsonValue::from("system")),
                        ("content", JsonValue::from(txt)),
                    ]));
                } else {
                    rest_msgs.push(JsonValue::obj(vec![
                        ("role", JsonValue::from("user")),
                        ("content", JsonValue::from(txt)),
                    ]));
                }
            }
            continue;
        }
        let content_txt = text_of_content(m.get("content"))?;
        let mut msg = JsonValue::obj(vec![
            ("role", JsonValue::from(role)),
            ("content", JsonValue::from(content_txt.as_str())),
        ]);
        if role == "assistant" {
            if let Some(rc) = m
                .get_str("reasoning_content")
                .or_else(|| m.get_str("reasoning"))
            {
                msg.insert("reasoning_content", JsonValue::from(rc));
            }
            if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array()) {
                let mut norm_calls = Vec::new();
                for tc in tcs {
                    let fn_obj = tc.get("function").unwrap_or(tc);
                    let name = fn_obj
                        .get_str("name")
                        .ok_or_else(|| "tool_call is missing function.name".to_string())?;
                    let args_val = match fn_obj.get("arguments") {
                        None | Some(JsonValue::Null) => JsonValue::empty_obj(),
                        Some(JsonValue::Str(s)) => {
                            if s.trim().is_empty() {
                                JsonValue::empty_obj()
                            } else {
                                match JsonValue::parse(s) {
                                    Ok(v) if v.is_object() => v,
                                    _ => {
                                        JsonValue::obj(vec![("_raw", JsonValue::from(s.as_str()))])
                                    }
                                }
                            }
                        }
                        Some(v) if v.is_object() => v.clone(),
                        _ => {
                            return Err(
                                "tool_call arguments must be an object or JSON string".to_string()
                            );
                        }
                    };
                    let fn_entry = JsonValue::obj(vec![
                        ("name", JsonValue::from(name)),
                        ("arguments", args_val.clone()),
                    ]);
                    norm_calls.push(JsonValue::obj(vec![
                        ("name", JsonValue::from(name)),
                        ("arguments", args_val),
                        ("function", fn_entry),
                    ]));
                }
                if !norm_calls.is_empty() {
                    msg.insert("tool_calls", JsonValue::Array(norm_calls));
                }
            } else if let Some(fc) = m.get("function_call") {
                if let Some(name) = fc.get_str("name") {
                    let args_val = fc
                        .get_str("arguments")
                        .and_then(|s| JsonValue::parse(s).ok())
                        .filter(|v| v.is_object())
                        .unwrap_or_else(JsonValue::empty_obj);
                    let fn_entry = JsonValue::obj(vec![
                        ("name", JsonValue::from(name)),
                        ("arguments", args_val.clone()),
                    ]);
                    msg.insert(
                        "tool_calls",
                        JsonValue::Array(vec![JsonValue::obj(vec![
                            ("name", JsonValue::from(name)),
                            ("arguments", args_val),
                            ("function", fn_entry),
                        ])]),
                    );
                }
            }
            if content_txt.contains(THINK_CLOSE) && !msg.contains_key("reasoning_content") {
                if let Some((before, after)) = content_txt.split_once(THINK_CLOSE) {
                    let r = before.trim_start_matches(THINK_OPEN).trim();
                    msg.insert("reasoning_content", JsonValue::from(r));
                    msg.insert("content", JsonValue::from(after.trim_start()));
                }
            }
        }
        rest_msgs.push(msg);
    }

    let mut out = Vec::new();
    if !sys_parts.is_empty() {
        out.push(JsonValue::obj(vec![
            ("role", JsonValue::from("system")),
            ("content", JsonValue::from(sys_parts.join("\n\n"))),
        ]));
    }
    out.extend(rest_msgs);
    if out.is_empty() {
        return Err("messages: expected at least one message".to_string());
    }

    let tools = clean_tools(req.get("tools"))?;

    let mut kw = TemplateKwargs {
        enable_thinking: None,
        reasoning_effort: default_effort.map(|s| s.to_string()),
        preserve_thinking: None,
        add_generation_prompt: true,
    };

    if let Some(ctk) = req.get("chat_template_kwargs") {
        if let Some(et) = ctk.get_bool("enable_thinking") {
            kw.enable_thinking = Some(et);
        }
        if let Some(re) = ctk.get_str("reasoning_effort") {
            kw.reasoning_effort = Some(re.to_string());
        }
        if let Some(pt) = ctk.get_bool("preserve_thinking") {
            kw.preserve_thinking = Some(pt);
        }
    }
    if let Some(et) = req.get_bool("enable_thinking") {
        kw.enable_thinking = Some(et);
    }
    if let Some(thinking_obj) = req.get("thinking") {
        if let Some(t) = thinking_obj.get_str("type") {
            if t == "disabled" {
                kw.enable_thinking = Some(false);
            } else if t == "enabled" || t == "adaptive" {
                kw.enable_thinking = Some(true);
            }
        }
    }
    let effort = req
        .get_str("reasoning_effort")
        .or_else(|| req.get("reasoning").and_then(|r| r.get_str("effort")))
        .or_else(|| {
            req.get("chat_template_kwargs")
                .and_then(|c| c.get_str("reasoning_effort"))
        });
    if let Some(mapped) = effort.and_then(|eff| dialect.map(eff)) {
        match mapped? {
            None => {
                kw.enable_thinking = Some(false);
                kw.reasoning_effort = None;
            }
            e => kw.reasoning_effort = e,
        }
    } else if let Some(eff) = effort {
        match eff {
            "none" | "minimal" | "off" | "disabled" => {
                kw.enable_thinking = Some(false);
                kw.reasoning_effort = None;
            }
            "high" => {
                kw.reasoning_effort = Some("xhigh".to_string());
            }
            "xhigh" | "medium" | "low" => {
                kw.reasoning_effort = Some(eff.to_string());
            }
            other => {
                return Err(format!(
                    "Unexpected reasoning effort {other}. Supported types are xhigh (default), high, medium, low, and none."
                ));
            }
        }
    }
    if kw.enable_thinking == Some(false) {
        kw.reasoning_effort = None;
    }

    Ok((out, tools, kw))
}

/// Convert Anthropic `/v1/messages` request into normalized messages, tools, and template kwargs.
pub fn anthropic_to_messages(
    req: &JsonValue,
    think_unasked: bool,
) -> Result<NormalizedMessages, String> {
    anthropic_to_messages_with_effort(req, think_unasked, None, EffortDialect::Generic)
}

pub fn anthropic_to_messages_with_effort(
    req: &JsonValue,
    think_unasked: bool,
    default_effort: Option<&str>,
    dialect: EffortDialect,
) -> Result<NormalizedMessages, String> {
    if !req.is_object() {
        return Err("request body must be a JSON object".to_string());
    }
    let raw_msgs = req
        .get("messages")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "messages: expected a non-empty list of messages".to_string())?;
    if raw_msgs.is_empty() {
        return Err("messages: expected a non-empty list of messages".to_string());
    }

    let mut out = Vec::new();
    if let Some(sys) = req.get("system") {
        let sys_text = text_of_content(Some(sys))?;
        if !sys_text.trim().is_empty() {
            out.push(JsonValue::obj(vec![
                ("role", JsonValue::from("system")),
                ("content", JsonValue::from(sys_text)),
            ]));
        }
    }

    for m in raw_msgs {
        if !m.is_object() {
            return Err("each message must be a JSON object".to_string());
        }
        let role = m
            .get_str("role")
            .ok_or_else(|| "message is missing 'role'".to_string())?;
        if role == "system" || role == "developer" {
            // Anthropic's own system prompt is the top-level `system`, but clients send system messages in `messages`
            // too: Claude Code puts its "# Environment" block there as messages[1], after the first user turn.  Passed
            // through, that is a system turn in the middle of the conversation, which Qwen's chat templates refuse
            // ("System message must be at the beginning.", a 400 for every such request).  The same rule as
            // openai_to_messages: before the first conversation turn the text joins the system prompt, after it the
            // message becomes a user turn, in its place.
            let txt = text_of_content(m.get("content"))?;
            if !txt.trim().is_empty() {
                if out.is_empty() {
                    out.push(JsonValue::obj(vec![
                        ("role", JsonValue::from("system")),
                        ("content", JsonValue::from(txt)),
                    ]));
                } else if out.len() == 1 && out[0].get_str("role") == Some("system") {
                    let joined = format!("{}\n\n{}", out[0].get_str("content").unwrap_or(""), txt);
                    out[0].insert("content", JsonValue::from(joined));
                } else if dialect.is_ds41() {
                    out.push(JsonValue::obj(vec![
                        ("role", JsonValue::from("system")),
                        ("content", JsonValue::from(txt)),
                    ]));
                } else {
                    out.push(JsonValue::obj(vec![
                        ("role", JsonValue::from("user")),
                        ("content", JsonValue::from(txt)),
                    ]));
                }
            }
            continue;
        }
        let blocks = match m.get("content") {
            None | Some(JsonValue::Null) => Vec::new(),
            Some(JsonValue::Str(s)) => {
                vec![JsonValue::obj(vec![
                    ("type", JsonValue::from("text")),
                    ("text", JsonValue::from(s.as_str())),
                ])]
            }
            Some(JsonValue::Array(arr)) => arr.clone(),
            _ => return Err("message content must be a string or list of blocks".to_string()),
        };

        let mut text_parts: Vec<String> = Vec::new();
        let mut thinking_parts: Vec<String> = Vec::new();
        let mut calls: Vec<JsonValue> = Vec::new();
        let mut tool_results: Vec<String> = Vec::new();

        for b in &blocks {
            if let Some(s) = b.as_str() {
                text_parts.push(s.to_string());
                continue;
            }
            if !b.is_object() {
                return Err("content block must be an object".to_string());
            }
            let btype = b.get_str("type").unwrap_or("text");
            match btype {
                "text" => {
                    let t = b
                        .get_str("text")
                        .ok_or_else(|| "text block is missing 'text'".to_string())?;
                    text_parts.push(t.to_string());
                }
                "thinking" => {
                    if let Some(th) = b.get_str("thinking") {
                        thinking_parts.push(th.to_string());
                    }
                }
                "tool_use" => {
                    let name = b
                        .get_str("name")
                        .ok_or_else(|| "tool_use block is missing 'name'".to_string())?;
                    let input = b.get("input").cloned().unwrap_or_else(JsonValue::empty_obj);
                    let fn_entry = JsonValue::obj(vec![
                        ("name", JsonValue::from(name)),
                        ("arguments", input.clone()),
                    ]);
                    calls.push(JsonValue::obj(vec![
                        ("name", JsonValue::from(name)),
                        ("arguments", input),
                        ("function", fn_entry),
                    ]));
                }
                "tool_result" => {
                    let c = b.get("content");
                    let txt = match c {
                        None | Some(JsonValue::Null) => String::new(),
                        Some(JsonValue::Str(s)) => s.clone(),
                        Some(JsonValue::Array(_)) => text_of_content(c)?,
                        Some(other) => other.to_json_string(),
                    };
                    tool_results.push(txt);
                }
                "image" | "document" | "audio" | "video" | "file" => {
                    let Some(marker) = crate::vision::image_part_text(btype, b)? else {
                        return Err(unsupported_content_msg(btype, b));
                    };
                    text_parts.push(marker);
                }
                _ => {}
            }
        }

        for tr in tool_results {
            out.push(JsonValue::obj(vec![
                ("role", JsonValue::from("tool")),
                ("content", JsonValue::from(tr)),
            ]));
        }

        if !text_parts.is_empty()
            || !thinking_parts.is_empty()
            || !calls.is_empty()
            || blocks.is_empty()
        {
            let mut msg = JsonValue::obj(vec![
                ("role", JsonValue::from(role)),
                ("content", JsonValue::from(text_parts.join(""))),
            ]);
            if !thinking_parts.is_empty() {
                msg.insert(
                    "reasoning_content",
                    JsonValue::from(thinking_parts.join("\n")),
                );
            }
            if !calls.is_empty() {
                msg.insert("tool_calls", JsonValue::Array(calls));
            }
            out.push(msg);
        }
    }

    let tools = clean_tools(req.get("tools"))?;
    let mut kw = TemplateKwargs {
        enable_thinking: None,
        reasoning_effort: default_effort.map(|s| s.to_string()),
        preserve_thinking: None,
        add_generation_prompt: true,
    };

    let ttype = req
        .get("thinking")
        .and_then(|t| t.get_str("type"))
        .unwrap_or(if think_unasked { "enabled" } else { "disabled" });
    if ttype == "disabled" {
        kw.enable_thinking = Some(false);
        kw.reasoning_effort = None;
    } else if let Some(eff) = req
        .get("output_config")
        .and_then(|o| o.get_str("effort"))
        .or_else(|| req.get_str("reasoning_effort"))
    {
        if let Some(mapped) = dialect.map(eff) {
            match mapped? {
                None => {
                    kw.enable_thinking = Some(false);
                    kw.reasoning_effort = None;
                }
                e => kw.reasoning_effort = e,
            }
        } else {
            match eff {
                "none" | "minimal" | "off" | "disabled" => {
                    kw.enable_thinking = Some(false);
                    kw.reasoning_effort = None;
                }
                "max" | "xhigh" | "high" => {
                    kw.reasoning_effort = Some("xhigh".to_string());
                }
                "medium" | "low" => {
                    kw.reasoning_effort = Some(eff.to_string());
                }
                other => {
                    return Err(format!("Unexpected reasoning effort {other}"));
                }
            }
        }
    }

    Ok((out, tools, kw))
}

const MARK_OPEN: &str = "\x00STRATA_LIT_OPEN\x00";
const MARK_CLOSE: &str = "\x00STRATA_LIT_CLOSE\x00";

const TEMPLATE_SPECIALS: &[&str] = &[
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<think>",
    "</think>",
    "<|image_pad|>",
    "<|vision_start|>",
    "<|vision_end|>",
];

/// Render chat messages and tools into a Qwen/Strata chat template prompt string
/// with sentinel markers around user/tool literal special tokens.
pub fn render_chat_prompt(
    messages: &[JsonValue],
    tools: Option<&[JsonValue]>,
    kwargs: &TemplateKwargs,
) -> String {
    if messages.is_empty() {
        return String::new();
    }

    let mark_str = |s: &str| -> String {
        let mut res = s.to_string();
        for &tok in TEMPLATE_SPECIALS {
            if res.contains(tok) {
                let replacement = format!("{MARK_OPEN}{tok}{MARK_CLOSE}");
                res = res.replace(tok, &replacement);
            }
        }
        res
    };

    let mut sys_count = 0usize;
    let mut merged_system = String::new();
    for (idx, m) in messages.iter().enumerate() {
        let role = m.get_str("role").unwrap_or("");
        if idx == sys_count && (role == "system" || role == "developer") {
            let content = m.get_str("content").unwrap_or("").trim();
            if !content.is_empty() {
                if !merged_system.is_empty() {
                    merged_system.push('\n');
                }
                merged_system.push_str(&mark_str(content));
            }
            sys_count += 1;
        }
    }

    let mut reasoning_instructions = "";
    if kwargs.thinking_enabled() {
        let eff = kwargs.reasoning_effort.as_deref().unwrap_or("xhigh");
        let resolved = if eff == "high" { "xhigh" } else { eff };
        match resolved {
            "xhigh" => {
                reasoning_instructions = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
            }
            "low" => {
                reasoning_instructions = "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.";
            }
            _ => {
                reasoning_instructions = "";
            }
        }
    }

    let mut out = String::with_capacity(512);
    if let Some(tool_list) = tools.filter(|t| !t.is_empty()) {
        out.push_str("<|im_start|>system\n");
        if !reasoning_instructions.is_empty() {
            out.push_str(reasoning_instructions);
            out.push_str("\n\n");
        }
        out.push_str("# Tools\n\nYou have access to the following functions:\n\n<tools>");
        for t in tool_list {
            out.push('\n');
            out.push_str(&mark_str(&t.to_json_string()));
        }
        out.push_str("\n</tools>");
        out.push_str("\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>");
        if !merged_system.is_empty() {
            out.push_str("\n\n");
            out.push_str(&merged_system);
        }
        out.push_str("<|im_end|>\n");
    } else if !merged_system.is_empty() {
        out.push_str("<|im_start|>system\n");
        if !reasoning_instructions.is_empty() {
            out.push_str(reasoning_instructions);
            out.push_str("\n\n");
        }
        out.push_str(&merged_system);
        out.push_str("<|im_end|>\n");
    } else if !reasoning_instructions.is_empty() {
        out.push_str("<|im_start|>system\n");
        out.push_str(reasoning_instructions);
        out.push_str("<|im_end|>\n");
    }

    let mut last_query_index = messages.len().saturating_sub(1);
    for (idx, m) in messages.iter().enumerate().rev() {
        if m.get_str("role") == Some("user") {
            let c = m.get_str("content").unwrap_or("").trim();
            if !(c.starts_with("<tool_response>") && c.ends_with("</tool_response>")) {
                last_query_index = idx;
                break;
            }
        }
    }

    for (idx, m) in messages.iter().enumerate().skip(sys_count) {
        let role = m.get_str("role").unwrap_or("");
        let raw_content = m.get_str("content").unwrap_or("").trim();
        let content = mark_str(raw_content);
        match role {
            "user" | "system" | "developer" => {
                out.push_str("<|im_start|>user\n");
                out.push_str(&content);
                out.push_str("<|im_end|>\n");
            }
            "assistant" => {
                let rc = mark_str(m.get_str("reasoning_content").unwrap_or("").trim());
                let preserve = kwargs.preserve_thinking.unwrap_or(true) || idx > last_query_index;
                if preserve {
                    out.push_str("<|im_start|>assistant\n<think>\n");
                    out.push_str(&rc);
                    out.push_str("\n</think>\n\n");
                    out.push_str(&content);
                } else {
                    out.push_str("<|im_start|>assistant\n");
                    out.push_str(&content);
                }
                if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array()) {
                    for (tc_idx, tc) in tcs.iter().enumerate() {
                        let fn_obj = tc.get("function").unwrap_or(tc);
                        let name = fn_obj.get_str("name").unwrap_or("");
                        if tc_idx == 0 {
                            if !content.is_empty() {
                                out.push_str("\n\n<tool_call>\n<function=");
                            } else {
                                out.push_str("<tool_call>\n<function=");
                            }
                        } else {
                            out.push_str("\n<tool_call>\n<function=");
                        }
                        out.push_str(name);
                        out.push_str(">\n");
                        if let Some(args) = fn_obj.get("arguments").and_then(|a| a.as_object()) {
                            for (k, v) in args {
                                out.push_str("<parameter=");
                                out.push_str(k);
                                out.push_str(">\n");
                                let val_str = match v {
                                    JsonValue::Str(s) => mark_str(s),
                                    other => mark_str(&other.to_json_string()),
                                };
                                out.push_str(&val_str);
                                out.push_str("\n</parameter>\n");
                            }
                        }
                        out.push_str("</function>\n</tool_call>");
                    }
                }
                out.push_str("<|im_end|>\n");
            }
            "tool" => {
                let prev_role = if idx > sys_count {
                    messages.get(idx - 1).and_then(|p| p.get_str("role"))
                } else {
                    None
                };
                if prev_role != Some("tool") {
                    out.push_str("<|im_start|>user");
                }
                out.push_str("\n<tool_response>\n");
                out.push_str(&content);
                out.push_str("\n</tool_response>");
                let next_role = messages.get(idx + 1).and_then(|n| n.get_str("role"));
                if next_role != Some("tool") {
                    out.push_str("<|im_end|>\n");
                }
            }
            _ => {}
        }
    }

    if kwargs.add_generation_prompt {
        out.push_str("<|im_start|>assistant\n");
        if kwargs.enable_thinking == Some(false) {
            out.push_str("<think>\n\n</think>\n\n");
        } else {
            out.push_str("<think>\n");
        }
    }

    out
}

/// Convert a `JsonValue` to `serde_json::Value` for `talus_text::ChatTemplate` rendering.
pub fn to_serde_value(val: &JsonValue) -> serde_json::Value {
    match val {
        JsonValue::Null => serde_json::Value::Null,
        JsonValue::Bool(b) => serde_json::Value::Bool(*b),
        JsonValue::Int(i) => serde_json::Value::Number((*i).into()),
        JsonValue::Float(f) => serde_json::Number::from_f64(*f)
            .map(serde_json::Value::Number)
            .unwrap_or(serde_json::Value::Null),
        JsonValue::Str(s) => serde_json::Value::String(s.clone()),
        JsonValue::Array(arr) => serde_json::Value::Array(arr.iter().map(to_serde_value).collect()),
        JsonValue::Object(entries) => {
            let mut map = serde_json::Map::with_capacity(entries.len());
            for (k, v) in entries {
                map.insert(k.clone(), to_serde_value(v));
            }
            serde_json::Value::Object(map)
        }
    }
}

/// Split a rendered prompt into `(segment, is_plain_user_literal)` pairs so `ByteTokenizer::encode_with_plain`
/// encodes user-supplied `<think>` / `<|im_end|>` literals as plain UTF-8 bytes rather than special token IDs.
pub fn unmark_think_literals(rendered: &str) -> Vec<(String, bool)> {
    let mut out = Vec::new();
    let mut rest = rendered;
    while let Some(open_pos) = rest.find(MARK_OPEN) {
        if open_pos > 0 {
            out.push((rest[..open_pos].to_string(), false));
        }
        let after_open = &rest[open_pos + MARK_OPEN.len()..];
        if let Some(close_pos) = after_open.find(MARK_CLOSE) {
            let lit = &after_open[..close_pos];
            out.push((lit.to_string(), true));
            rest = &after_open[close_pos + MARK_CLOSE.len()..];
        } else {
            out.push((after_open.to_string(), false));
            rest = "";
            break;
        }
    }
    if !rest.is_empty() {
        out.push((rest.to_string(), false));
    }
    out
}

fn schema_types(prop: Option<&JsonValue>) -> Vec<String> {
    let p = match prop {
        Some(v) if v.is_object() => v,
        _ => return Vec::new(),
    };
    let mut out = Vec::new();
    match p.get("type") {
        Some(JsonValue::Str(s)) => out.push(s.clone()),
        Some(JsonValue::Array(arr)) => {
            for item in arr {
                if let Some(s) = item.as_str() {
                    out.push(s.to_string());
                }
            }
        }
        _ => {}
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(arr) = p.get(key).and_then(|v| v.as_array()) {
            for sub in arr {
                out.extend(schema_types(Some(sub)));
            }
        }
    }
    out
}

pub fn coerce_param_value(raw: &str, prop_schema: Option<&JsonValue>) -> JsonValue {
    let want = schema_types(prop_schema);
    if want.iter().any(|t| t == "string")
        && !want.iter().any(|t| {
            matches!(
                t.as_str(),
                "integer" | "number" | "boolean" | "array" | "object"
            )
        })
    {
        return JsonValue::Str(raw.to_string());
    }
    let trimmed = raw.trim();
    if let Ok(parsed) = JsonValue::parse(trimmed) {
        let kind = match &parsed {
            JsonValue::Null => "null",
            JsonValue::Bool(_) => "boolean",
            JsonValue::Int(_) => "integer",
            JsonValue::Float(_) => "number",
            JsonValue::Str(_) => "string",
            JsonValue::Array(_) => "array",
            JsonValue::Object(_) => "object",
        };
        if want.is_empty()
            || want.iter().any(|t| t == kind)
            || (kind == "integer" && want.iter().any(|t| t == "number"))
        {
            return parsed;
        }
    }
    JsonValue::Str(raw.to_string())
}

/// Tool-call arguments: what `JsonValue::insert` does (a repeated name replaces the value and keeps its place), without
/// a scan per insert.
#[derive(Default)]
struct ArgsBuilder {
    entries: Vec<(String, JsonValue)>,
    index: std::collections::HashMap<String, usize>,
}

impl ArgsBuilder {
    fn insert(&mut self, key: String, val: JsonValue) {
        match self.index.get(&key) {
            Some(&i) => self.entries[i].1 = val,
            None => {
                self.index.insert(key.clone(), self.entries.len());
                self.entries.push((key, val));
            }
        }
    }

    fn finish(self) -> JsonValue {
        JsonValue::Object(self.entries)
    }
}

/// Parse the inner body of a `<tool_call>...</tool_call>` block.
/// Supports:
/// 1. Qwen XML `<function=NAME><parameter=K>V</parameter></function>`
/// 2. JSON `{"name": "NAME", "arguments": {...}}`
/// 3. GLM `<arg_key>` `NAME<arg_key>K</arg_key><arg_value>V</arg_value>`
pub fn parse_tool_call(body: &str, schemas: Option<&[JsonValue]>) -> Option<ToolCall> {
    let trimmed = body.trim();
    let get_schema_props = |fn_name: &str| -> Option<&JsonValue> {
        schemas?
            .iter()
            .find(|t| t.get_str("name") == Some(fn_name))
            .and_then(|t| t.get("parameters"))
            .and_then(|p| p.get("properties"))
    };

    // 1. Qwen XML: <function=NAME>...</function>
    if let Some(fn_start) = trimmed.find(FUNC_OPEN) {
        let after_fn = &trimmed[fn_start + FUNC_OPEN.len()..];
        if let Some(gt_pos) = after_fn.find('>') {
            let name = after_fn[..gt_pos].trim().to_string();
            let rest = &after_fn[gt_pos + 1..];
            let end_pos = rest.rfind(FUNC_CLOSE)?;
            let inner = &rest[..end_pos];
            let props = get_schema_props(&name);
            let mut args = ArgsBuilder::default();
            let mut cursor = inner;
            while let Some(p_start) = cursor.find("<parameter=") {
                let after_p = &cursor[p_start + "<parameter=".len()..];
                let Some(p_gt) = after_p.find('>') else {
                    break;
                };
                let key = after_p[..p_gt].trim().to_string();
                let val_rest = &after_p[p_gt + 1..];
                let Some(p_end) = val_rest.find("</parameter>") else {
                    break;
                };
                let mut raw_val = &val_rest[..p_end];
                if let Some(s) = raw_val.strip_prefix("\r\n") {
                    raw_val = s;
                } else if let Some(s) = raw_val.strip_prefix('\n') {
                    raw_val = s;
                }
                if let Some(s) = raw_val.strip_suffix("\r\n") {
                    raw_val = s;
                } else if let Some(s) = raw_val.strip_suffix('\n') {
                    raw_val = s;
                }
                let prop_schema = props.and_then(|p| p.get(&key));
                // XML has no typed bool token, and Qwen sometimes emits Python spelling.
                // Keep schemas that admit strings and literal JSON arguments untouched.
                let raw = match raw_val.trim() {
                    value @ ("True" | "False") => {
                        let types = schema_types(prop_schema);
                        if types.iter().any(|ty| ty == "boolean")
                            && types
                                .iter()
                                .all(|ty| matches!(ty.as_str(), "boolean" | "null"))
                        {
                            if value == "True" {
                                "true"
                            } else {
                                "false"
                            }
                        } else {
                            raw_val
                        }
                    }
                    _ => raw_val,
                };
                args.insert(key, coerce_param_value(raw, prop_schema));
                cursor = &val_rest[p_end + "</parameter>".len()..];
            }
            return Some(ToolCall {
                id: format!("call_{}", next_hex_id(24)),
                name,
                arguments: args.finish(),
            });
        }
    }

    // 2. GLM <arg_key>: NAME<arg_key>K</arg_key><arg_value>V</arg_value>
    if !trimmed.starts_with('{') && !trimmed.starts_with('<') {
        let name_end = trimmed.find('<').unwrap_or(trimmed.len());
        let name = trimmed[..name_end].trim().to_string();
        if !name.is_empty()
            && name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | ':'))
        {
            let rest = &trimmed[name_end..];
            if rest.trim().is_empty() || rest.contains(ARG_KEY_OPEN) {
                let props = get_schema_props(&name);
                let mut args = ArgsBuilder::default();
                let mut cursor = rest;
                while let Some(k_start) = cursor.find(ARG_KEY_OPEN) {
                    let after_k = &cursor[k_start + ARG_KEY_OPEN.len()..];
                    let Some(k_end) = after_k.find(ARG_KEY_CLOSE) else {
                        break;
                    };
                    let key = after_k[..k_end].trim().to_string();
                    let after_k_close = &after_k[k_end + ARG_KEY_CLOSE.len()..];
                    let Some(v_start) = after_k_close.find(ARG_VAL_OPEN) else {
                        break;
                    };
                    let after_v = &after_k_close[v_start + ARG_VAL_OPEN.len()..];
                    let Some(v_end) = after_v.find(ARG_VAL_CLOSE) else {
                        break;
                    };
                    let mut raw_val = &after_v[..v_end];
                    if let Some(s) = raw_val.strip_prefix("\r\n") {
                        raw_val = s;
                    } else if let Some(s) = raw_val.strip_prefix('\n') {
                        raw_val = s;
                    }
                    if let Some(s) = raw_val.strip_suffix("\r\n") {
                        raw_val = s;
                    } else if let Some(s) = raw_val.strip_suffix('\n') {
                        raw_val = s;
                    }
                    let prop_schema = props.and_then(|p| p.get(&key));
                    args.insert(key, coerce_param_value(raw_val, prop_schema));
                    cursor = &after_v[v_end + ARG_VAL_CLOSE.len()..];
                }
                return Some(ToolCall {
                    id: format!("call_{}", next_hex_id(24)),
                    name,
                    arguments: args.finish(),
                });
            }
        }
    }

    // 3. JSON tool call: {"name": "NAME", "arguments": {...}}
    if let Ok(obj) = JsonValue::parse(trimmed) {
        if let Some(name) = obj.get_str("name") {
            let args = match obj.get("arguments").or_else(|| obj.get("parameters")) {
                None | Some(JsonValue::Null) => JsonValue::empty_obj(),
                Some(JsonValue::Str(s)) => {
                    JsonValue::parse(s).unwrap_or_else(|_| JsonValue::empty_obj())
                }
                Some(v) if v.is_object() => v.clone(),
                _ => JsonValue::empty_obj(),
            };
            return Some(ToolCall {
                id: format!("call_{}", next_hex_id(24)),
                name: name.to_string(),
                arguments: args,
            });
        }
    }

    None
}

const DSML_OPEN: &str = "<\u{ff5c}DSML\u{ff5c} calls>";
const DSML_CLOSE: &str = "</\u{ff5c}DSML\u{ff5c} calls>";
const DSML_INVOKE: &str = "<\u{ff5c}DSML\u{ff5c} invoke name=\"";
const DSML_INVOKE_CLOSE: &str = "</\u{ff5c}DSML\u{ff5c} invoke>";
const DSML_PARAM: &str = "<\u{ff5c}DSML\u{ff5c} parameter name=\"";
const DSML_PARAM_CLOSE: &str = "</\u{ff5c}DSML\u{ff5c} parameter>";

/// The calls in the body of a DeepSeek V4.x `<｜DSML｜ calls>` block (what the chat template renders for assistant
/// tool calls, read back): `<｜DSML｜ invoke name="F">` holding `<｜DSML｜ parameter name="K" string="true|false">V
/// </｜DSML｜ parameter>` lines; `string="true"` values are the text as is, the others JSON (read as the schema
/// type if they do not parse). `None` when the block holds no complete invoke.
pub fn parse_dsml_calls(body: &str, schemas: Option<&[JsonValue]>) -> Option<Vec<ToolCall>> {
    let mut calls = Vec::new();
    let mut cur = body;
    while let Some(i) = cur.find(DSML_INVOKE) {
        let after = &cur[i + DSML_INVOKE.len()..];
        let q = after.find("\">")?;
        let name = after[..q].trim().to_string();
        let rest = &after[q + 2..];
        let end = rest.find(DSML_INVOKE_CLOSE)?;
        let props = schemas
            .and_then(|t| t.iter().find(|d| d.get_str("name") == Some(name.as_str())))
            .and_then(|t| t.get("parameters"))
            .and_then(|p| p.get("properties"));
        let mut args = ArgsBuilder::default();
        let mut pc = &rest[..end];
        while let Some(j) = pc.find(DSML_PARAM) {
            let a = &pc[j + DSML_PARAM.len()..];
            let Some(gt) = a.find('>') else { break };
            let attrs = &a[..gt];
            let (key, is_str) = match attrs.find('"') {
                Some(k) => (
                    attrs[..k].to_string(),
                    attrs[k..].contains("string=\"true\""),
                ),
                None => (attrs.to_string(), false),
            };
            let v = &a[gt + 1..];
            let Some(ve) = v.find(DSML_PARAM_CLOSE) else {
                break;
            };
            let raw = &v[..ve];
            let val = if is_str {
                JsonValue::from(raw)
            } else {
                JsonValue::parse(raw.trim())
                    .unwrap_or_else(|_| coerce_param_value(raw, props.and_then(|p| p.get(&key))))
            };
            args.insert(key, val);
            pc = &v[ve + DSML_PARAM_CLOSE.len()..];
        }
        calls.push(ToolCall {
            id: format!("call_{}", next_hex_id(24)),
            name,
            arguments: args.finish(),
        });
        cur = &rest[end + DSML_INVOKE_CLOSE.len()..];
    }
    (!calls.is_empty()).then_some(calls)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParserState {
    Reasoning,
    Content,
    Call,
    ReasoningCall,
}

/// A longer `<function=...` with no `>` is not a tool's name.
const MAX_TOOL_NAME: usize = 256;

/// Incremental streaming parser for `<think>...</think>` and `<tool_call>...</tool_call>`.
pub struct OutputParser {
    pub state: ParserState,
    buf: String,
    lead: bool,
    tools: Option<Vec<JsonValue>>,
    has_tools: bool,
    /// `tool_call_recovery`: a bare `<function=`, or a call whose `</tool_call>` is missing, is the call.
    recover: bool,
    /// `reasoning_recovery`: a whole tool call left inside an unclosed `<think>` on a natural stop is the call.
    reasoning_rescue: bool,
    /// The call being read opened without `<tool_call>`.
    bare: bool,
    /// Calls only for tools the request declared.
    strict: bool,
    /// `tool_call_recovery_tight`: a bare `<function=` opens a call only at the start of a line and outside code, a
    /// `<tool_call>` only outside code. `code` follows the answer text sent so far.
    tight: bool,
    code: CodeSpans,
    pub rescued: usize,
    pub refused: usize,
    pub recovered_from_reasoning: bool,
    /// What has been read of the open call, so a piece only costs its own length.
    scan: CallScan,
    /// DeepSeek V4.x: tool calls are `<｜DSML｜ calls>` blocks (see [`parse_dsml_calls`]).
    dsml: bool,
}

/// Progress through the open call held in `OutputParser::buf`. The buffer only grows while a call is open, so nothing
/// before these offsets needs reading again; every other change to the buffer resets this.
#[derive(Default)]
struct CallScan {
    /// No `</tool_call>` starts before this offset.
    tool_close_from: usize,
    /// No `</function>` starts before this offset.
    func_close_from: usize,
    /// Where the first `</function>` starts, once seen.
    func_close: Option<usize>,
    /// What follows that `</function>` is whitespace up to this offset.
    rest_from: usize,
    /// No newline follows that `</function>` before this offset.
    newline_from: usize,
    newline: bool,
}

/// First `tag` at or after `*from`; moves `*from` to where the next search has to start. A tag split between pieces is
/// found because the last `tag.len() - 1` bytes stay in range.
fn find_resuming(buf: &str, tag: &str, from: &mut usize) -> Option<usize> {
    let hit = buf[*from..].find(tag).map(|i| *from + i);
    let keep = buf.len().saturating_sub(tag.len() - 1);
    *from = (*from).max(buf.floor_char_boundary(keep));
    hit
}

impl OutputParser {
    pub fn new(
        thinking: bool,
        tools: Option<Vec<JsonValue>>,
        _stream_tool_args: bool,
        recover: bool,
        strict_tool_names: bool,
    ) -> Self {
        // strict: a request that declared no tools gets no tool calls, whatever the answer's text looks like
        let has_tools = tools
            .as_ref()
            .map(|t| !t.is_empty())
            .unwrap_or(!strict_tool_names);
        Self {
            state: if thinking {
                ParserState::Reasoning
            } else {
                ParserState::Content
            },
            buf: String::new(),
            lead: false,
            tools,
            has_tools,
            recover,
            reasoning_rescue: recover,
            bare: false,
            strict: strict_tool_names,
            tight: false,
            code: CodeSpans::default(),
            rescued: 0,
            refused: 0,
            recovered_from_reasoning: false,
            scan: CallScan::default(),
            dsml: false,
        }
    }

    /// DeepSeek V4.x DSML tool calls instead of the `<tool_call>` forms (no bare-call recovery).
    pub fn with_dsml(mut self, on: bool) -> Self {
        self.dsml = on;
        if on {
            self.recover = false;
            self.reasoning_rescue = false;
        }
        self
    }

    /// The tool-call events of each call.
    fn push_calls(&mut self, out: &mut Vec<Event>, calls: Vec<ToolCall>) {
        for call in calls {
            let start_call = ToolCall {
                id: call.id.clone(),
                name: call.name.clone(),
                arguments: JsonValue::empty_obj(),
            };
            out.push(Event::tool_start(start_call.clone()));
            out.push(Event::tool_args(
                call.arguments.to_json_string(),
                start_call,
            ));
            out.push(Event::tool_call(call));
        }
        self.call_ended();
    }

    /// DSML mode, answer text: open a calls block, or send the text on, holding back a possible opener and the
    /// newlines the template puts before a block.
    fn feed_dsml_content(&mut self, out: &mut Vec<Event>) -> bool {
        if self.has_tools {
            if let Some(pos) = self.buf.find(DSML_OPEN) {
                let before = self.buf[..pos].trim_end_matches(['\r', '\n']).to_string();
                if !before.is_empty() {
                    let ev = self.sent_content(before);
                    out.push(ev);
                }
                self.buf.drain(..pos + DSML_OPEN.len());
                self.scan = CallScan::default();
                self.state = ParserState::Call;
                return true;
            }
        }
        let hold = if self.has_tools {
            let h = partial_suffix_len(&self.buf, &[DSML_OPEN]);
            let t = self.buf[..self.buf.len() - h]
                .trim_end_matches(['\r', '\n'])
                .len();
            self.buf.len() - t
        } else {
            0
        };
        let emit_len = self.buf.len() - hold;
        if emit_len > 0 && self.buf.is_char_boundary(emit_len) {
            let text: String = self.buf.drain(..emit_len).collect();
            let ev = self.sent_content(text);
            out.push(ev);
        }
        false
    }

    /// DSML mode, inside a calls block: the calls once the block closes; a block that holds none is text.
    fn feed_dsml_call(&mut self, out: &mut Vec<Event>) -> bool {
        let Some(end) = find_resuming(&self.buf, DSML_CLOSE, &mut self.scan.tool_close_from) else {
            return false;
        };
        let body: String = self.buf.drain(..end + DSML_CLOSE.len()).collect();
        let body = &body[..end];
        match parse_dsml_calls(body, self.tools.as_deref()) {
            Some(calls) => self.push_calls(out, calls),
            None => {
                let ev = self.sent_content(format!("{DSML_OPEN}{body}{DSML_CLOSE}"));
                out.push(ev);
            }
        }
        let trimmed = self.buf.trim_start_matches(['\r', '\n']).to_string();
        self.buf = trimmed;
        self.state = ParserState::Content;
        true
    }

    /// Does the `</function>` of the open call end it, without its `</tool_call>`? Returns where it ends.
    ///
    /// Only once something other than that closer follows it. Streamed, the newline before `</tool_call>` often arrives
    /// in an earlier piece than the closer; deciding on the newline alone ended the call early and sent the closer on as
    /// content. A call that ends the stream without its closer is still recovered by `finish_with_reason`.
    fn recovered_call_end(&mut self) -> Option<usize> {
        let s = &mut self.scan;
        let close = match s.func_close {
            Some(p) => p,
            None => {
                let p = find_resuming(&self.buf, FUNC_CLOSE, &mut s.func_close_from)?;
                s.func_close = Some(p);
                s.rest_from = p + FUNC_CLOSE.len();
                s.newline_from = s.rest_from;
                p
            }
        };
        let rest = self.buf[s.rest_from..].trim_start();
        s.rest_from = self.buf.len() - rest.len();
        if !s.newline {
            s.newline = self.buf.as_bytes()[s.newline_from..].contains(&b'\n');
            s.newline_from = self.buf.len();
        }
        (!rest.is_empty() && !TOOL_CLOSE.starts_with(rest) && s.newline)
            .then_some(close + FUNC_CLOSE.len())
    }

    /// Where a bare `<function=` opens a call: (position of a call, position still waiting for its name). Strict: only a
    /// declared tool's name opens one; any other is the text it is.
    fn bare_opener(&self) -> (Option<usize>, Option<usize>) {
        if !self.strict && !self.tight {
            return (self.buf.find(FUNC_OPEN), None);
        }
        let mut code = self.code;
        let mut from = 0;
        let mut seen = 0;
        while let Some(i) = self.buf[from..].find(FUNC_OPEN) {
            let pos = from + i;
            code.push(&self.buf[seen..pos]);
            seen = pos;
            if self.tight && !code.at_line_start_outside_code() {
                from = pos + FUNC_OPEN.len();
                continue;
            }
            let after = &self.buf[pos + FUNC_OPEN.len()..];
            match after.find('>') {
                Some(gt) => {
                    let name = after[..gt].trim();
                    let declared = self
                        .tools
                        .as_deref()
                        .is_some_and(|t| t.iter().any(|d| d.get_str("name") == Some(name)));
                    if declared || !self.strict {
                        return (Some(pos), None);
                    }
                }
                None if after.len() <= MAX_TOOL_NAME => return (None, Some(pos)),
                None => {}
            }
            from = pos + FUNC_OPEN.len();
        }
        (None, None)
    }

    /// Where a `<tool_call>` opens a call. Tight: not inside code, where it is a quoted example.
    fn wrapped_opener(&self) -> Option<usize> {
        if !self.tight {
            return self.buf.find(TOOL_OPEN);
        }
        let mut code = self.code;
        let mut from = 0;
        let mut seen = 0;
        while let Some(i) = self.buf[from..].find(TOOL_OPEN) {
            let pos = from + i;
            code.push(&self.buf[seen..pos]);
            seen = pos;
            if !code.in_code() {
                return Some(pos);
            }
            from = pos + TOOL_OPEN.len();
        }
        None
    }

    /// What follows a call starts a new line of the answer.
    fn call_ended(&mut self) {
        if self.tight {
            self.code.push("\n");
        }
    }

    /// The answer text sent on from here (only tight reads it).
    fn sent_content(&mut self, text: String) -> Event {
        if self.tight {
            self.code.push(&text);
        }
        Event::content(text)
    }

    /// Tighter tool-call recovery; see the field. Off by default.
    pub fn with_tight_recovery(mut self, on: bool) -> Self {
        self.tight = on;
        self
    }

    /// Set the reasoning rescue on its own (by default it follows `recover`).
    pub fn with_reasoning_rescue(mut self, on: bool) -> Self {
        self.reasoning_rescue = on;
        self
    }

    /// Text fed but not emitted yet: a possible tag, or a tool call still being read.
    pub fn holds_text(&self) -> bool {
        !self.buf.is_empty()
    }

    pub fn feed(&mut self, piece: &str) -> Vec<Event> {
        self.buf.push_str(piece);
        let mut out = Vec::new();
        loop {
            match self.state {
                ParserState::Reasoning => {
                    if let Some(pos) = self.buf.find(THINK_CLOSE) {
                        let before = self.buf[..pos].to_string();
                        self.buf.drain(..pos + THINK_CLOSE.len());
                        let clean = before.strip_prefix(THINK_OPEN).unwrap_or(&before);
                        if !clean.is_empty() {
                            out.push(Event::reasoning(clean));
                        }
                        self.lead = true;
                        self.state = ParserState::Content;
                        continue;
                    }
                    // Strip leading <think> if model emitted it redundantly
                    if let Some(stripped) = self.buf.strip_prefix(THINK_OPEN) {
                        self.buf = stripped.to_string();
                    }
                    let hold = partial_suffix_len(&self.buf, &[THINK_CLOSE, THINK_OPEN]);
                    let emit_len = self.buf.len().saturating_sub(hold);
                    if emit_len > 0 && self.buf.is_char_boundary(emit_len) {
                        let text = self.buf[..emit_len].to_string();
                        self.buf.drain(..emit_len);
                        out.push(Event::reasoning(text));
                    }
                    break;
                }
                ParserState::Content => {
                    if self.lead {
                        let trimmed = self.buf.trim_start_matches(['\r', '\n']).to_string();
                        self.buf = trimmed;
                        if self.buf.is_empty() {
                            break;
                        }
                        self.lead = false;
                    }
                    if self.dsml {
                        if self.feed_dsml_content(&mut out) {
                            continue;
                        }
                        break;
                    }
                    // Check for <tool_call> or (when recover is true) bare <function=
                    let tc_pos = if self.has_tools {
                        self.wrapped_opener()
                    } else {
                        None
                    };
                    let (bare_pos, bare_wait) = if self.has_tools && self.recover {
                        self.bare_opener()
                    } else {
                        (None, None)
                    };
                    let open_match = match (tc_pos, bare_pos) {
                        (Some(a), Some(b)) => Some(a.min(b)),
                        (Some(a), None) => Some(a),
                        (None, Some(b)) => Some(b),
                        (None, None) => None,
                    };
                    if let Some(pos) = open_match {
                        if pos > 0 {
                            let before = self.buf[..pos].to_string();
                            let ev = self.sent_content(before);
                            out.push(ev);
                        }
                        let is_tc = self.buf[pos..].starts_with(TOOL_OPEN);
                        let skip = if is_tc { TOOL_OPEN.len() } else { 0 };
                        self.buf.drain(..pos + skip);
                        self.bare = !is_tc;
                        self.scan = CallScan::default();
                        self.state = ParserState::Call;
                        continue;
                    }
                    if let Some(pos) = bare_wait {
                        // `<function=` whose name has not arrived yet: hold it, emit what comes before
                        if pos > 0 {
                            let before: String = self.buf.drain(..pos).collect();
                            let ev = self.sent_content(before);
                            out.push(ev);
                        }
                        break;
                    }
                    let mut guards = vec![TOOL_OPEN];
                    if self.recover {
                        guards.push(FUNC_OPEN);
                    }
                    let hold = if self.has_tools {
                        partial_suffix_len(&self.buf, &guards)
                    } else {
                        0
                    };
                    let emit_len = self.buf.len().saturating_sub(hold);
                    if emit_len > 0 && self.buf.is_char_boundary(emit_len) {
                        let text = self.buf[..emit_len].to_string();
                        self.buf.drain(..emit_len);
                        let ev = self.sent_content(text);
                        out.push(ev);
                    }
                    break;
                }
                ParserState::Call | ParserState::ReasoningCall if self.dsml => {
                    if self.feed_dsml_call(&mut out) {
                        continue;
                    }
                    break;
                }
                ParserState::Call | ParserState::ReasoningCall => {
                    let tool_close =
                        find_resuming(&self.buf, TOOL_CLOSE, &mut self.scan.tool_close_from);
                    if let Some(end_pos) = tool_close {
                        let raw_call = self.buf[..end_pos].to_string();
                        self.buf.drain(..end_pos + TOOL_CLOSE.len());
                        if let Some(call) = parse_tool_call(&raw_call, self.tools.as_deref()) {
                            let start_call = ToolCall {
                                id: call.id.clone(),
                                name: call.name.clone(),
                                arguments: JsonValue::empty_obj(),
                            };
                            let args_json = call.arguments.to_json_string();
                            out.push(Event::tool_start(start_call.clone()));
                            out.push(Event::tool_args(args_json, start_call));
                            out.push(Event::tool_call(call));
                            self.call_ended();
                        } else {
                            let open = if self.tight && self.bare {
                                ""
                            } else {
                                TOOL_OPEN
                            };
                            let ev = self.sent_content(format!("{open}{raw_call}{TOOL_CLOSE}"));
                            out.push(ev);
                        }
                        let trimmed = self.buf.trim_start_matches(['\r', '\n']).to_string();
                        self.buf = trimmed;
                        self.state = ParserState::Content;
                        continue;
                    }
                    if self.recover {
                        if let Some(end) = self.recovered_call_end() {
                            let raw_call = self.buf[..end].to_string();
                            self.buf.drain(..end);
                            if let Some(call) = parse_tool_call(&raw_call, self.tools.as_deref()) {
                                let start_call = ToolCall {
                                    id: call.id.clone(),
                                    name: call.name.clone(),
                                    arguments: JsonValue::empty_obj(),
                                };
                                let args_json = call.arguments.to_json_string();
                                out.push(Event::tool_start(start_call.clone()));
                                out.push(Event::tool_args(args_json, start_call));
                                out.push(Event::tool_call(call));
                                self.call_ended();
                            } else {
                                // not a call after all: the text it is (it used to vanish)
                                let open = if self.bare { "" } else { TOOL_OPEN };
                                let ev = self.sent_content(format!("{open}{raw_call}"));
                                out.push(ev);
                            }
                            self.state = ParserState::Content;
                            continue;
                        }
                    }
                    break;
                }
            }
        }
        out
    }

    pub fn finish(&mut self) -> Vec<Event> {
        self.finish_with_reason("stop")
    }

    pub fn finish_with_reason(&mut self, finish_reason: &str) -> Vec<Event> {
        let mut out = Vec::new();
        if self.buf.is_empty() {
            return out;
        }
        let leftover = std::mem::take(&mut self.buf);
        self.scan = CallScan::default();
        match self.state {
            ParserState::Reasoning => {
                // Rescue tool call inside unclosed <think> if finish_reason == "stop"
                if finish_reason == "stop" && self.has_tools && self.reasoning_rescue {
                    if let Some(tc_pos) = leftover.find(TOOL_OPEN) {
                        if let Some(end_pos) = leftover[tc_pos..].find(TOOL_CLOSE) {
                            let before = &leftover[..tc_pos];
                            let raw_call = &leftover[tc_pos + TOOL_OPEN.len()..tc_pos + end_pos];
                            if let Some(call) = parse_tool_call(raw_call, self.tools.as_deref()) {
                                if !before.is_empty() {
                                    out.push(Event::reasoning(before));
                                }
                                let start_call = ToolCall {
                                    id: call.id.clone(),
                                    name: call.name.clone(),
                                    arguments: JsonValue::empty_obj(),
                                };
                                let args_json = call.arguments.to_json_string();
                                out.push(Event::tool_start(start_call.clone()));
                                out.push(Event::tool_args(args_json, start_call));
                                out.push(Event::tool_call(call));
                                self.rescued += 1;
                                self.recovered_from_reasoning = true;
                                return out;
                            }
                        }
                    }
                }
                out.push(Event::reasoning(leftover));
            }
            ParserState::Content => {
                out.push(Event::content(leftover));
            }
            ParserState::Call | ParserState::ReasoningCall if self.dsml => {
                // a block cut off (length, stop string): its complete invokes are the calls
                match parse_dsml_calls(&leftover, self.tools.as_deref()) {
                    Some(calls) => self.push_calls(&mut out, calls),
                    None => out.push(Event::content(format!("{DSML_OPEN}{leftover}"))),
                }
            }
            ParserState::Call | ParserState::ReasoningCall => {
                if let Some(call) = parse_tool_call(&leftover, self.tools.as_deref()) {
                    let start_call = ToolCall {
                        id: call.id.clone(),
                        name: call.name.clone(),
                        arguments: JsonValue::empty_obj(),
                    };
                    let args_json = call.arguments.to_json_string();
                    out.push(Event::tool_start(start_call.clone()));
                    out.push(Event::tool_args(args_json, start_call));
                    out.push(Event::tool_call(call));
                } else if self.tight && self.bare {
                    out.push(Event::content(leftover));
                } else {
                    out.push(Event::content(format!("{TOOL_OPEN}{leftover}")));
                }
            }
        }
        out
    }
}

fn partial_suffix_len(s: &str, tags: &[&str]) -> usize {
    let mut best = 0usize;
    for &tag in tags {
        let max_k = tag.len().saturating_sub(1).min(s.len());
        for k in (1..=max_k).rev() {
            let start = s.len() - k;
            if s.is_char_boundary(start) && tag.starts_with(&s[start..]) {
                if k > best {
                    best = k;
                }
                break;
            }
        }
    }
    best
}

#[cfg(test)]
mod incremental_call_tests {
    use super::*;

    /// (kind, text, call name and arguments), with neighbouring text joined; call ids are random.
    fn run(text: &str, step: usize, recover: bool) -> Vec<(EventKind, String, Option<String>)> {
        let tools = JsonValue::parse(r#"[{"name":"f"}]"#).unwrap();
        let tools = tools.as_array().map(|t| t.to_vec());
        let mut p = OutputParser::new(false, tools, true, recover, true);
        let mut evs = Vec::new();
        let mut i = 0;
        while i < text.len() {
            let mut e = (i + step).min(text.len());
            while !text.is_char_boundary(e) {
                e += 1;
            }
            evs.extend(p.feed(&text[i..e]));
            i = e;
        }
        evs.extend(p.finish());
        let mut out: Vec<(EventKind, String, Option<String>)> = Vec::new();
        for ev in evs {
            let call = ev
                .call
                .as_ref()
                .map(|c| format!("{} {}", c.name, c.arguments.to_json_string()));
            match out.last_mut() {
                Some(last) if last.0 == ev.kind && call.is_none() && last.2.is_none() => {
                    last.1.push_str(&ev.text)
                }
                _ => out.push((ev.kind, ev.text, call)),
            }
        }
        out
    }

    #[test]
    fn pieces_and_whole_input_parse_the_same() {
        let long = "x y ".repeat(20_000);
        let cases = [
            "<tool_call><function=f><parameter=a>1</parameter></function></tool_call>after".to_string(),
            "<tool_call><function=f><parameter=a>é\u{2003}ü</parameter></function>\n</tool_call>more".to_string(),
            "a<tool_call><function=f></function>\u{2003}\n</tool_call><tool_call><function=f></function></tool_call>".to_string(),
            format!("<tool_call><function=f><parameter=a>{long}</parameter></function></tool_call>"),
            format!("<tool_call><function=f><parameter=a>{long}"),
            "<function=f></function>\n</tool_cal".to_string(),
            "<tool_call>not a call</tool_call>text".to_string(),
        ];
        for text in &cases {
            for recover in [false, true] {
                let whole = run(text, text.len().max(1), recover);
                for step in [1, 2, 3, 7, 64, 4096] {
                    assert_eq!(run(text, step, recover), whole, "step {step}, {:.60}", text);
                }
            }
        }
    }

    #[test]
    fn a_call_recovered_without_its_closer_ends_where_it_did() {
        // whatever the pieces, the call ends at its first `</function>` once text and a newline follow it
        for text in [
            "<tool_call><function=f></function>\nnext",
            "<tool_call><function=f></function>x\ny</function>\nz",
        ] {
            let got = run(text, 1, true);
            assert_eq!(run(text, 2, true), got);
            assert!(got.iter().any(|e| e.2.is_some()), "{text}: {got:?}");
        }
    }
}

#[cfg(test)]
mod content_part_tests {
    use super::*;

    fn parts(json: &str) -> JsonValue {
        JsonValue::parse(json).unwrap()
    }

    #[test]
    fn text_parts_unchanged() {
        let c = parts(
            r#"[{"type":"text","text":"Hello "},"there",{"type":"input_text","text":"!"},{"type":"refusal","refusal":"no"}]"#,
        );
        assert_eq!(text_of_content(Some(&c)).unwrap(), "Hello there!");
        let s = JsonValue::from("plain");
        assert_eq!(text_of_content(Some(&s)).unwrap(), "plain");
    }

    #[test]
    fn non_text_parts_are_refused() {
        for (json, kind) in [
            (
                r#"[{"type":"text","text":"what is this?"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]"#,
                "image",
            ),
            (
                r#"[{"type":"input_image","image_url":"https://example.com/a.png"}]"#,
                "image",
            ),
            (
                r#"[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AAAA"}}]"#,
                "image",
            ),
            (
                r#"[{"type":"input_audio","input_audio":{"data":"AAAA","format":"wav"}}]"#,
                "audio",
            ),
            (r#"[{"type":"file","file":{"file_id":"f1"}}]"#, "file"),
            (r#"[{"type":"hologram"}]"#, "non-text"),
        ] {
            let e = text_of_content(Some(&parts(json))).unwrap_err();
            assert_eq!(
                e,
                format!("{kind} input is not supported by this model"),
                "{json}"
            );
            assert_eq!(content_err_code(&e), Some("unsupported_content"));
        }
        assert_eq!(
            content_err_code("messages: expected a non-empty list of messages"),
            None
        );
    }

    #[test]
    fn anthropic_image_block_is_refused() {
        let req = parts(
            r#"{"max_tokens":8,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AAAA"}},{"type":"text","text":"describe"}]}]}"#,
        );
        let e = match anthropic_to_messages(&req, false) {
            Err(e) => e,
            Ok(_) => panic!("an Anthropic image block was accepted"),
        };
        assert_eq!(e, "image input is not supported by this model");
    }

    fn roles_and_contents(msgs: &[JsonValue]) -> Vec<(String, String)> {
        msgs.iter()
            .map(|m| {
                (
                    m.get_str("role").unwrap_or("").to_string(),
                    m.get_str("content").unwrap_or("").to_string(),
                )
            })
            .collect()
    }

    #[test]
    fn anthropic_system_message_after_the_first_turn_becomes_a_user_turn() {
        // Claude Code's shape: the top-level system, then the user's turn, then its "# Environment" block as a
        // system message.  No system turn may follow a conversation turn (Qwen's templates refuse it).
        let req = parts(
            r##"{"max_tokens":8,"system":[{"type":"text","text":"You are Claude Code."}],"messages":[
                {"role":"user","content":[{"type":"text","text":"fix the bug"}]},
                {"role":"system","content":"# Environment\nPlatform: linux"},
                {"role":"assistant","content":[{"type":"text","text":"ok"}]},
                {"role":"user","content":"thanks"}]}"##,
        );
        let (msgs, _, _) = anthropic_to_messages(&req, false).expect("accepted");
        let got = roles_and_contents(&msgs);
        let want: Vec<(String, String)> = [
            ("system", "You are Claude Code."),
            ("user", "fix the bug"),
            ("user", "# Environment\nPlatform: linux"),
            ("assistant", "ok"),
            ("user", "thanks"),
        ]
        .iter()
        .map(|(r, c)| (r.to_string(), c.to_string()))
        .collect();
        assert_eq!(got, want);
    }

    #[test]
    fn anthropic_leading_system_messages_join_the_system_prompt() {
        // before any conversation turn: one system prompt, the top-level one first
        let req = parts(
            r#"{"max_tokens":8,"system":"top","messages":[
                {"role":"system","content":[{"type":"text","text":"first"}]},
                {"role":"developer","content":"second"},
                {"role":"system","content":"  "},
                {"role":"user","content":"hi"}]}"#,
        );
        let (msgs, _, _) = anthropic_to_messages(&req, false).expect("accepted");
        assert_eq!(
            roles_and_contents(&msgs),
            vec![
                ("system".to_string(), "top\n\nfirst\n\nsecond".to_string()),
                ("user".to_string(), "hi".to_string()),
            ]
        );
        // without a top-level system the first such message starts the system prompt
        let req = parts(
            r#"{"max_tokens":8,"messages":[{"role":"system","content":"only"},{"role":"user","content":"hi"}]}"#,
        );
        let (msgs, _, _) = anthropic_to_messages(&req, false).expect("accepted");
        assert_eq!(
            roles_and_contents(&msgs),
            vec![
                ("system".to_string(), "only".to_string()),
                ("user".to_string(), "hi".to_string()),
            ]
        );
    }

    #[test]
    fn anthropic_claude_code_request_renders_with_the_qwen_template() {
        // serve/chat_template.jinja (Qwen3.8-Flash-Next's) raises on a system message after the first turn
        let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .nth(3)
            .unwrap()
            .to_path_buf();
        let tpl = talus_text::ChatTemplate::from_file(repo_root.join("serve/chat_template.jinja"))
            .expect("template compiles");
        let req = parts(
            r##"{"max_tokens":8,"system":[{"type":"text","text":"You are Claude Code."}],
                "tools":[{"name":"Read","description":"read a file","input_schema":{"type":"object","properties":{"path":{"type":"string"}}}}],
                "messages":[
                {"role":"user","content":[{"type":"text","text":"fix the bug"}]},
                {"role":"system","content":"# Environment\nPlatform: linux"},
                {"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"Read","input":{"path":"a.php"}}]},
                {"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":"<?php echo 1;"}]}]}"##,
        );
        let (msgs, tools, _) = anthropic_to_messages(&req, false).expect("accepted");
        let s_msgs: Vec<serde_json::Value> = msgs.iter().map(to_serde_value).collect();
        let s_tools: Option<Vec<serde_json::Value>> =
            tools.map(|ts| ts.iter().map(to_serde_value).collect());
        let rendered = tpl
            .render(&s_msgs, s_tools.as_deref(), true, None)
            .expect("the template accepts the conversation");
        let env = rendered
            .find("# Environment")
            .expect("the environment block is kept");
        assert!(
            rendered[..env].ends_with("<|im_start|>user\n"),
            "{rendered}"
        );
        assert!(rendered.find("fix the bug").unwrap() < env);
        assert_eq!(rendered.matches("<|im_start|>system").count(), 1);
    }
}

#[cfg(test)]
mod stream_tool_call_tests {
    use super::*;

    const CALL: &str =
        "<tool_call>\n<function=read>\n<parameter=path>\na.txt\n</parameter>\n</function>";

    /// Feed `pieces` one at a time to a parser with tool-call recovery on (the default), then finish.
    fn run(pieces: &[&str]) -> Vec<Event> {
        let mut p = OutputParser::new(false, None, false, true, false);
        let mut out = Vec::new();
        for piece in pieces {
            out.extend(p.feed(piece));
        }
        out.extend(p.finish());
        out
    }

    fn calls(events: &[Event]) -> Vec<&ToolCall> {
        events
            .iter()
            .filter(|e| e.kind == EventKind::ToolCall)
            .filter_map(|e| e.call.as_ref())
            .collect()
    }

    fn content(events: &[Event]) -> String {
        events
            .iter()
            .filter(|e| e.kind == EventKind::Content)
            .map(|e| e.text.as_str())
            .collect()
    }

    #[test]
    fn closer_streamed_after_the_newline_is_not_content() {
        // The model's own format, streamed as it decodes: the newline after `</function>` lands in an earlier
        // piece than `</tool_call>`.
        for pieces in [
            vec![CALL, "\n", "</tool_call>"],
            vec![CALL, "\n", "</tool", "_call>"],
        ] {
            let events = run(&pieces);
            let calls = calls(&events);
            assert_eq!(calls.len(), 1, "pieces {pieces:?}");
            assert_eq!(calls[0].name, "read");
            assert_eq!(calls[0].arguments.get_str("path"), Some("a.txt"));
            assert_eq!(
                content(&events).trim(),
                "",
                "pieces {pieces:?} leaked content"
            );
        }
    }

    #[test]
    fn missing_closer_is_still_recovered_once_text_follows() {
        let events = run(&[CALL, "\n", "Done."]);
        assert_eq!(calls(&events).len(), 1);
        assert_eq!(content(&events).trim(), "Done.");
    }

    #[test]
    fn missing_closer_is_still_recovered_at_the_end_of_the_stream() {
        let events = run(&[CALL, "\n"]);
        assert_eq!(calls(&events).len(), 1);
        assert_eq!(content(&events).trim(), "");
    }

    #[test]
    fn closer_split_in_every_place() {
        for cut in 1..TOOL_CLOSE.len() {
            let (a, b) = TOOL_CLOSE.split_at(cut);
            let events = run(&[CALL, "\n", a, b]);
            assert_eq!(calls(&events).len(), 1, "cut {cut}");
            assert_eq!(content(&events).trim(), "", "cut {cut} leaked content");
        }
    }

    #[test]
    fn whitespace_after_function_at_the_end_of_the_stream() {
        for tail in ["\n", "\n\n", "  \n", "\n  \n\t"] {
            let events = run(&[CALL, tail]);
            assert_eq!(calls(&events).len(), 1, "tail {tail:?}");
            assert_eq!(content(&events).trim(), "", "tail {tail:?}");
        }
    }

    #[test]
    fn stream_cut_inside_the_closer_still_gives_the_call() {
        let events = run(&[CALL, "\n", "</tool"]);
        assert_eq!(calls(&events).len(), 1);
        assert_eq!(content(&events).trim(), "");
    }

    #[test]
    fn text_starting_like_the_closer_is_kept() {
        let events = run(&[CALL, "\n", "</tool", "_x> done"]);
        assert_eq!(calls(&events).len(), 1);
        assert_eq!(content(&events).trim(), "</tool_x> done");
    }

    #[test]
    fn several_calls_in_one_reply() {
        let second = CALL.replace("read", "write");
        // both closed, streamed with the newline apart from the closer
        let events = run(&[
            CALL,
            "\n",
            "</tool_call>",
            "\n",
            &second,
            "\n",
            "</tool_call>",
        ]);
        let c = calls(&events);
        assert_eq!(c.len(), 2);
        assert_eq!((c[0].name.as_str(), c[1].name.as_str()), ("read", "write"));
        assert_eq!(content(&events).trim(), "");
        // the first closer missing: the next call's opening recovers it, also split
        let events = run(&[
            CALL,
            "\n",
            "<",
            "tool_call>",
            &second[TOOL_OPEN.len()..],
            "\n",
            "</tool_call>",
        ]);
        let c = calls(&events);
        assert_eq!(c.len(), 2);
        assert_eq!(content(&events).trim(), "");
        // a bare <function= (no <tool_call>) after a missing closer
        let bare = second[TOOL_OPEN.len()..].trim_start().to_string();
        let events = run(&[CALL, "\n", &bare, "\n"]);
        assert_eq!(calls(&events).len(), 2);
        assert_eq!(content(&events).trim(), "");
    }

    #[test]
    fn thinking_on_gives_the_same_call() {
        for pieces in [
            vec![
                "<think>",
                "hm",
                "</think>",
                "\n",
                CALL,
                "\n",
                "</tool_call>",
            ],
            vec![
                "<think>", "hm", "</think>", "\n", CALL, "\n", "</tool", "_call>",
            ],
            vec!["<think>", "hm", "</think>", "\n", CALL, "\n"],
        ] {
            let mut p = OutputParser::new(true, None, false, true, false);
            let mut out = Vec::new();
            for piece in &pieces {
                out.extend(p.feed(piece));
            }
            out.extend(p.finish());
            assert_eq!(calls(&out).len(), 1, "pieces {pieces:?}");
            assert_eq!(content(&out).trim(), "", "pieces {pieces:?} leaked content");
            let thought: String = out
                .iter()
                .filter(|e| e.kind == EventKind::Reasoning)
                .map(|e| e.text.as_str())
                .collect();
            assert_eq!(thought, "hm");
        }
    }

    #[test]
    fn recovery_off_is_unchanged() {
        let mut p = OutputParser::new(false, None, false, false, false);
        let mut out = p.feed(CALL);
        out.extend(p.feed("\n"));
        out.extend(p.feed("</tool_call>"));
        out.extend(p.finish());
        assert_eq!(calls(&out).len(), 1);
        assert_eq!(content(&out).trim(), "");
    }

    const BARE: &str =
        "<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n";

    #[test]
    fn bare_call_follows_tool_call_recovery_only() {
        let run = |recover: bool, rescue: bool, thinking: bool, text: &str| {
            let mut p = OutputParser::new(thinking, None, false, recover, false)
                .with_reasoning_rescue(rescue);
            let mut out = p.feed(text);
            out.extend(p.finish());
            out
        };
        // a bare call: only tool_call_recovery reads it, whatever reasoning_recovery says
        assert_eq!(calls(&run(true, false, false, BARE)).len(), 1);
        let off = run(false, true, false, BARE);
        assert_eq!(calls(&off).len(), 0);
        assert!(content(&off).contains("<function=get_weather>"));
    }

    /// Pins a gap, it is not a wanted behaviour: reasoning is streamed as it arrives, nothing holds a `<tool_call>` back,
    /// so `finish_with_reason` has nothing to rescue and `reasoning_recovery` changes nothing (the Python server
    /// delivers such calls, #804). Making it work changes output: it needs the gates.
    #[test]
    fn call_inside_unclosed_reasoning_stays_reasoning_text() {
        for rescue in [true, false] {
            let mut p =
                OutputParser::new(true, None, false, true, false).with_reasoning_rescue(rescue);
            let mut out = p.feed("thinking <tool_call><function=f></function></tool_call>");
            out.extend(p.finish());
            assert_eq!(calls(&out).len(), 0);
            assert!(!p.recovered_from_reasoning);
        }
    }

    #[test]
    fn missing_closer_needs_tool_call_recovery() {
        let text = format!("<tool_call>{BARE}more text");
        let mut on = OutputParser::new(false, None, false, true, false);
        let mut out = on.feed(&text);
        out.extend(on.finish());
        assert_eq!(calls(&out).len(), 1);
        assert_eq!(content(&out).trim(), "more text");
        // off: the wrapper stays open to the end of the stream
        let mut off = OutputParser::new(false, None, false, false, false);
        let events = off.feed(&text);
        assert_eq!(calls(&events).len(), 0);
    }

    #[test]
    fn recovered_form_that_does_not_parse_stays_text() {
        let mut p = OutputParser::new(false, None, false, true, false);
        let mut out = p.feed("<function=x>unterminated</parameter=></function>\nafter");
        out.extend(p.finish());
        let all = format!("{}{:?}", content(&out), calls(&out).len());
        assert!(all.contains("after"), "{all}");
    }

    fn declared(name: &str) -> Option<Vec<JsonValue>> {
        Some(vec![JsonValue::obj(vec![("name", JsonValue::from(name))])])
    }

    fn run_pieces(mut p: OutputParser, pieces: &[&str]) -> Vec<Event> {
        let mut out = Vec::new();
        for piece in pieces {
            out.extend(p.feed(piece));
        }
        out.extend(p.finish());
        out
    }

    /// What the parser did up to v0.1.4 (strict off): a `<function=` anywhere is a call, for any name, tools or not.
    #[test]
    fn loose_parser_invents_calls_from_answer_text() {
        let quote = "Use it like this:\n```\n<function=demo>\n</function>\nnext line\n```\n";
        let loose = run_pieces(OutputParser::new(false, None, false, true, false), &[quote]);
        assert_eq!(calls(&loose).len(), 1, "the quoted example became a call");
    }

    #[test]
    fn strict_no_tools_declared_means_no_calls() {
        let quote = "Use it like this:\n<function=demo>\n</function>\nand <tool_call><function=x></function></tool_call> too";
        let out = run_pieces(OutputParser::new(false, None, false, true, true), &[quote]);
        assert_eq!(calls(&out).len(), 0);
        assert_eq!(content(&out), quote);
        // also an empty list
        let out = run_pieces(
            OutputParser::new(false, Some(vec![]), false, true, true),
            &[quote],
        );
        assert_eq!(calls(&out).len(), 0);
    }

    #[test]
    fn strict_bare_call_needs_a_declared_name() {
        let text = "before\n<function=other>\n</function>\nafter";
        let out = run_pieces(
            OutputParser::new(false, declared("get_weather"), false, true, true),
            &[text],
        );
        assert_eq!(calls(&out).len(), 0);
        assert_eq!(content(&out), text);
        // the declared one, also with the opener split across pieces, and text before it kept
        let pieces = [
            "before\n<func",
            "tion=get_",
            "weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n",
        ];
        let out = run_pieces(
            OutputParser::new(false, declared("get_weather"), false, true, true),
            &pieces,
        );
        assert_eq!(calls(&out).len(), 1);
        assert_eq!(content(&out).trim(), "before");
        // an undeclared opener, then a declared one
        let text = "<function=other>x</function>\n<function=get_weather>\n</function>\n";
        let out = run_pieces(
            OutputParser::new(false, declared("get_weather"), false, true, true),
            &[text],
        );
        assert_eq!(calls(&out).len(), 1);
        assert!(content(&out).contains("<function=other>"));
        // a very long non-name does not hold the stream forever
        let long = format!("<function={}", "x".repeat(400));
        let mut p = OutputParser::new(false, declared("get_weather"), false, true, true);
        assert_eq!(content(&p.feed(&long)), long);
    }

    #[test]
    fn strict_wrapped_call_with_tools_declared_is_unchanged() {
        let text = "<tool_call>\n<function=anything>\n</function>\n</tool_call>";
        let out = run_pieces(
            OutputParser::new(false, declared("get_weather"), false, true, true),
            &[text],
        );
        assert_eq!(calls(&out).len(), 1);
    }

    /// Still open Wave 2b, gated): with the tool declared, a quoted example in code or mid-line is still a call.
    #[test]
    fn strict_declared_call_in_code_is_still_read() {
        let text = "Example:\n```\nfoo <function=get_weather>\n</function>\nbar\n```\n";
        let out = run_pieces(
            OutputParser::new(false, declared("get_weather"), false, true, true),
            &[text],
        );
        assert_eq!(calls(&out).len(), 1);
    }
}

#[cfg(test)]
mod tight_recovery_tests {
    use super::*;

    const WEATHER: &str =
        "<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>";

    /// (reasoning and content text joined, call names), same at every chunk width.
    fn run(text: &str, tight: bool) -> (String, Vec<String>) {
        let tools = JsonValue::parse(r#"[{"name":"get_weather"}]"#).unwrap();
        let tools = tools.as_array().map(|t| t.to_vec());
        let mut seen = None;
        for width in [1, 2, 3, 7, text.len().max(1)] {
            let mut p = OutputParser::new(false, tools.clone(), true, true, true)
                .with_tight_recovery(tight);
            let mut evs = Vec::new();
            let mut i = 0;
            while i < text.len() {
                let mut e = (i + width).min(text.len());
                while !text.is_char_boundary(e) {
                    e += 1;
                }
                evs.extend(p.feed(&text[i..e]));
                i = e;
            }
            evs.extend(p.finish());
            let content: String = evs
                .iter()
                .filter(|e| e.kind == EventKind::Content)
                .map(|e| e.text.as_str())
                .collect();
            let calls = evs
                .iter()
                .filter(|e| e.kind == EventKind::ToolCall)
                .map(|e| e.call.as_ref().unwrap().name.clone())
                .collect();
            let got = (content, calls);
            // newlines right after a call depend on the cut, with or without tight
            let same = |x: &(String, Vec<String>)| (x.0.replace('\n', ""), x.1.clone());
            if let Some(first) = &seen {
                assert_eq!(same(first), same(&got), "width {width}: {text}");
            }
            seen = Some(got);
        }
        seen.unwrap()
    }

    #[test]
    fn quoted_calls_stay_text() {
        for quote in [
            format!("Use it like this:\n```\n{WEATHER}\n```\nnext"),
            format!("Use it like this:\n~~~xml\n{WEATHER}\n~~~\n"),
            format!("Write `{WEATHER}` to call it."),
            format!("For example {WEATHER} and so on\nmore"),
            format!("```\n<tool_call>\n{WEATHER}\n</tool_call>\n```\n"),
            format!("Write `<tool_call>{WEATHER}</tool_call>` to call it."),
        ] {
            assert_eq!(run(&quote, true), (quote.clone(), vec![]), "{quote}");
            assert_eq!(
                run(&quote, false).1,
                vec!["get_weather"],
                "loose reads it: {quote}"
            );
        }
    }

    #[test]
    fn real_calls_are_still_calls() {
        for text in [
            format!("{WEATHER}\n"),
            format!("Checking.\n{WEATHER}\n"),
            format!("Checking.\n  {WEATHER}\nthen"),
            format!("```\ncode\n```\n{WEATHER}\n"),
            format!("a `b` c\n{WEATHER}\n"),
            format!("<tool_call>\n{WEATHER}\n</tool_call>"),
            format!("mid-line wrapped <tool_call>\n{WEATHER}\n</tool_call>"),
        ] {
            assert_eq!(run(&text, true).1, vec!["get_weather"], "{text}");
        }
        // the second of two: a finished call ends its line
        let two = format!("Now.<tool_call>\n{WEATHER}\n</tool_call>\n{WEATHER}\n");
        assert_eq!(run(&two, true).1, vec!["get_weather", "get_weather"]);
    }

    #[test]
    fn an_open_paragraph_of_backticks_keeps_a_call_out_until_it_ends() {
        let open = format!("a stray ` here\n{WEATHER}\n");
        assert!(run(&open, true).1.is_empty());
        let closed = format!("a stray ` here\n\n{WEATHER}\n");
        assert_eq!(run(&closed, true).1, vec!["get_weather"]);
    }

    #[test]
    fn a_bare_call_that_does_not_parse_is_its_own_text() {
        let text = "<function=get_weather>\nno end";
        assert_eq!(run(text, true), (text.to_string(), vec![]));
        assert_eq!(
            run(text, false).0,
            format!("<tool_call>{text}"),
            "the default path keeps its prefix"
        );
    }

    #[test]
    fn plain_text_is_the_same_either_way() {
        for text in [
            "plain answer",
            "a `b` c\n```\nd\n```\ne",
            "almost <function",
            "<tool_cal",
            "<function=",
            "é<function=x",
        ] {
            assert_eq!(run(text, true), run(text, false), "{text}");
        }
    }
}

#[cfg(test)]
mod ds41_dialect_tests {
    use super::*;

    fn req(effort: &str) -> JsonValue {
        JsonValue::parse(&format!(
            r#"{{"messages":[{{"role":"system","content":"A"}},{{"role":"user","content":"one"}},
            {{"role":"assistant","content":"ok"}},{{"role":"system","content":"B"}},{{"role":"user","content":"two"}}],
            "reasoning_effort":"{effort}"}}"#
        ))
        .unwrap()
    }

    #[test]
    fn mid_system_and_effort() {
        let roles = |m: &[JsonValue]| {
            m.iter()
                .map(|x| x.get_str("role").unwrap().to_string())
                .collect::<Vec<_>>()
        };
        let (m, _, kw) =
            openai_to_messages_with_effort(&req("max"), None, EffortDialect::Ds41).unwrap();
        assert_eq!(roles(&m), ["system", "user", "assistant", "system", "user"]);
        assert_eq!(kw.reasoning_effort.as_deref(), Some("max"));
        let (m, _, _) =
            openai_to_messages_with_effort(&req("low"), None, EffortDialect::Generic).unwrap();
        assert_eq!(roles(&m), ["system", "user", "assistant", "user", "user"]);
        assert!(openai_to_messages_with_effort(&req("max"), None, EffortDialect::Generic).is_err());
        for (e, want) in [
            ("xhigh", Some("high")),
            ("medium", Some("high")),
            ("minimal", Some("low")),
            ("none", None),
        ] {
            let (_, _, kw) =
                openai_to_messages_with_effort(&req(e), None, EffortDialect::Ds41).unwrap();
            assert_eq!(kw.reasoning_effort.as_deref(), want, "{e}");
            assert_eq!(kw.enable_thinking == Some(false), want.is_none(), "{e}");
        }
        assert!(
            is_ds41_template("x <\u{ff5c}DSML\u{ff5c} calls> y")
                && !is_ds41_template("<tool_call>")
        );
    }

    fn run(
        out: &str,
        thinking: bool,
        tools: bool,
        piece: usize,
    ) -> (String, String, Vec<ToolCall>) {
        let t = tools.then(|| {
            vec![JsonValue::parse(
                r#"{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}}}}"#,
            )
            .unwrap()]
        });
        let mut p = OutputParser::new(thinking, t, true, true, true).with_dsml(true);
        let (mut r, mut c, mut calls) = (String::new(), String::new(), Vec::new());
        let chars: Vec<char> = out.chars().collect();
        let mut evs = Vec::new();
        for ch in chars.chunks(piece) {
            evs.extend(p.feed(&ch.iter().collect::<String>()));
        }
        evs.extend(p.finish());
        for e in evs {
            match e.kind {
                EventKind::Reasoning => r += &e.text,
                EventKind::Content => c += &e.text,
                EventKind::ToolCall => calls.push(e.call.unwrap()),
                _ => {}
            }
        }
        (r, c, calls)
    }

    #[test]
    fn dsml_calls() {
        let d = "\u{ff5c}DSML\u{ff5c}";
        let out = format!(
            "Need weather.</think>Checking.\n\n<{d} calls>\n<{d} invoke name=\"get_weather\">\n\
             <{d} parameter name=\"city\" string=\"true\">Paris, \"FR\"</{d} parameter>\n\
             <{d} parameter name=\"days\" string=\"false\">3</{d} parameter>\n</{d} invoke>\n\
             <{d} invoke name=\"get_weather\">\n<{d} parameter name=\"city\" string=\"true\">Rome</{d} parameter>\n\
             </{d} invoke>\n</{d} calls>"
        );
        for piece in [1, 3, 7, 1000] {
            let (r, c, calls) = run(&out, true, true, piece);
            assert_eq!(
                (r.as_str(), c.as_str()),
                ("Need weather.", "Checking."),
                "piece {piece}"
            );
            assert_eq!(calls.len(), 2);
            assert_eq!(calls[0].name, "get_weather");
            assert_eq!(
                calls[0].arguments.to_json_string(),
                r#"{"city": "Paris, \"FR\"", "days": 3}"#
            );
            assert_eq!(calls[1].arguments.to_json_string(), r#"{"city": "Rome"}"#);
        }
        // no tools declared: the block is text; plain answers keep their newlines
        let (_, c, calls) = run(&out, true, false, 2);
        assert!(calls.is_empty() && c.contains("calls>"));
        let (_, c, _) = run("a\n\nb\n", false, true, 1);
        assert_eq!(c, "a\n\nb\n");
    }
}
