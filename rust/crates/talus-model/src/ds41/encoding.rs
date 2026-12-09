//! DeepSeek V4.1 chat encoding: the `deepseek-recipe` V4.1 prompt renderer (DSML tool calls, `Reasoning Effort`,
//! mid-conversation system turns, latest reminders, prefix continuation) over the Talus byte-level BPE tokenizer.
//!
//! Rendering is `deepseek_recipe_encoding::dsv41::DeepseekV41Encoding` (MIT, DeepSeek; vendored in
//! third_party/deepseek-recipe-encoding without its `tokenizers` dependency, rendering unchanged). Talus supplies
//! the [`TokenizerEncoder`]: explicit special ranges encode to the vocabulary id of their spelling; every other byte
//! is plain text, BPE-encoded without the special-token split, so a special-token spelling in user text stays text.
//! The GGUF chat template is not used.

use std::ops::Range;
use std::sync::Arc;

pub use deepseek_recipe_core::conversation::{Conversation, ReasoningEffort, ResponseFormat};
pub use deepseek_recipe_core::messages::{InputMessage, ToolCall};
pub use deepseek_recipe_core::prompt::Prompt;
pub use deepseek_recipe_core::tools::{ToolChoice, ToolDefinition};
pub use deepseek_recipe_encoding::dsv41::DeepseekV41Encoding;
pub use deepseek_recipe_encoding::{
    EncodingError, PromptEncoding, RenderedPrompt, TokenizerEncoder,
};
use talus_text::Tokenizer;

/// Talus tokenizer as the encoder `deepseek-recipe` calls.
#[derive(Clone)]
pub struct TalusEncoder {
    tok: Arc<Tokenizer>,
}

impl TalusEncoder {
    pub fn new(tok: Arc<Tokenizer>) -> Self {
        Self { tok }
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tok
    }

    /// Plain text with no special-token split (type 3 and type 4 spellings both stay text).
    pub fn plain(&self, text: &str) -> Vec<u32> {
        // encode_with_plain marks the whole span plain, so no special match inside it is honoured
        self.tok
            .encode_with_plain(text, false, &[(0, text.len().max(1))])
    }
}

impl TokenizerEncoder for TalusEncoder {
    fn encode_ids(&self, text: &str, special_ranges: &[Range<usize>]) -> Result<Vec<u32>, String> {
        let mut ids = Vec::new();
        let mut at = 0;
        for r in special_ranges {
            if r.start < at || r.end < r.start || r.end > text.len() {
                return Err(format!(
                    "bad special range {r:?} (previous end {at}, text {} bytes)",
                    text.len()
                ));
            }
            ids.extend(self.plain(&text[at..r.start]));
            let sp = &text[r.clone()];
            ids.push(
                self.tok
                    .token_to_id(sp)
                    .ok_or_else(|| format!("special token {sp:?} is not in the vocabulary"))?,
            );
            at = r.end;
        }
        ids.extend(self.plain(&text[at..]));
        Ok(ids)
    }
}

/// The V4.1 encoding with the Talus tokenizer attached.
pub fn encoding(tok: Arc<Tokenizer>) -> DeepseekV41Encoding {
    DeepseekV41Encoding::new().with_tokenizer(TalusEncoder::new(tok))
}

/// Plain-text message helpers (content without explicit special tokens or images).
pub fn system(text: &str) -> InputMessage {
    InputMessage::System {
        content: Prompt::plain(text),
        image_sources: Vec::new(),
        tools: None,
    }
}

pub fn user(text: &str) -> InputMessage {
    InputMessage::User {
        content: Prompt::plain(text),
        image_sources: Vec::new(),
    }
}

pub fn assistant(content: &str, reasoning: Option<&str>) -> InputMessage {
    InputMessage::Assistant {
        content: content.to_string(),
        reasoning_content: reasoning.map(str::to_string),
        tool_calls: None,
        prefix: false,
    }
}

pub fn tool_result(call_id: Option<&str>, text: &str) -> InputMessage {
    InputMessage::Tool {
        content: Prompt::plain(text),
        image_sources: Vec::new(),
        tool_call_id: call_id.map(str::to_string),
    }
}

/// Token ids a generation stops on: `<｜end▁of▁sentence｜>` (the assistant-turn end).
pub fn stop_ids(tok: &Tokenizer) -> Vec<u32> {
    ["<｜end▁of▁sentence｜>"]
        .iter()
        .filter_map(|s| tok.token_to_id(s))
        .collect()
}
