//! Model response types

use serde::{Deserialize, Serialize};

use crate::message::ToolCall;
use crate::types::{StopReason, TokenUsage};

/// Response from a model generation
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelResponse {
    /// Generated text content
    pub content: String,

    /// Tool calls requested by the model
    #[serde(default)]
    pub tool_calls: Vec<ToolCall>,

    /// Reason generation stopped
    pub stop_reason: StopReason,

    /// Token usage statistics
    pub usage: TokenUsage,

    /// Model that generated this response
    pub model: String,

    /// Raw response from the API (for debugging)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub raw: Option<serde_json::Value>,
}

impl ModelResponse {
    /// Create a new response
    pub fn new(content: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            tool_calls: Vec::new(),
            stop_reason: StopReason::EndTurn,
            usage: TokenUsage::default(),
            model: model.into(),
            raw: None,
        }
    }

    /// Set tool calls
    pub fn with_tool_calls(mut self, tool_calls: Vec<ToolCall>) -> Self {
        if !tool_calls.is_empty() {
            self.stop_reason = StopReason::ToolUse;
        }
        self.tool_calls = tool_calls;
        self
    }

    /// Set stop reason
    pub fn with_stop_reason(mut self, reason: StopReason) -> Self {
        self.stop_reason = reason;
        self
    }

    /// Set token usage
    pub fn with_usage(mut self, usage: TokenUsage) -> Self {
        self.usage = usage;
        self
    }

    /// Set raw response
    pub fn with_raw(mut self, raw: serde_json::Value) -> Self {
        self.raw = Some(raw);
        self
    }

    /// Check if the model requested tool use
    pub fn has_tool_calls(&self) -> bool {
        !self.tool_calls.is_empty()
    }

    /// Check if generation was truncated
    pub fn was_truncated(&self) -> bool {
        self.stop_reason == StopReason::MaxTokens
    }
}

/// A chunk from a streaming response
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StreamChunk {
    /// Text delta in this chunk
    pub delta: String,

    /// Tool call deltas (for streaming tool calls)
    #[serde(default)]
    pub tool_call_deltas: Vec<ToolCallDelta>,

    /// Whether this is the final chunk
    #[serde(default)]
    pub is_final: bool,

    /// Stop reason (only in final chunk)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_reason: Option<StopReason>,

    /// Usage (only in final chunk)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<TokenUsage>,
}

impl StreamChunk {
    /// Create a text delta chunk
    pub fn text(delta: impl Into<String>) -> Self {
        Self {
            delta: delta.into(),
            tool_call_deltas: Vec::new(),
            is_final: false,
            stop_reason: None,
            usage: None,
        }
    }

    /// Create a final chunk
    pub fn final_chunk(stop_reason: StopReason, usage: TokenUsage) -> Self {
        Self {
            delta: String::new(),
            tool_call_deltas: Vec::new(),
            is_final: true,
            stop_reason: Some(stop_reason),
            usage: Some(usage),
        }
    }

    /// Check if this chunk has content
    pub fn has_content(&self) -> bool {
        !self.delta.is_empty()
    }
}

/// Delta for streaming tool calls
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallDelta {
    /// Index of the tool call
    pub index: usize,
    /// Tool call ID (first chunk)
    pub id: Option<String>,
    /// Tool name (first chunk)
    pub name: Option<String>,
    /// Arguments delta
    pub arguments: Option<String>,
}
