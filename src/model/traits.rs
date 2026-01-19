//! Model trait definitions

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::pin::Pin;

use crate::error::Result;
use crate::message::{Message, ToolCall};
use crate::model::response::{ModelResponse, StreamChunk};

/// Options for text generation
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GenerateOptions {
    /// Maximum tokens to generate
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<usize>,

    /// Temperature for sampling (0.0 - 2.0)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,

    /// Top-p (nucleus) sampling
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,

    /// Stop sequences
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stop: Vec<String>,

    /// Available tools for the model
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<ToolDefinition>,

    /// Tool choice behavior
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ToolChoice>,

    /// Presence penalty (-2.0 to 2.0)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f32>,

    /// Frequency penalty (-2.0 to 2.0)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f32>,

    /// User identifier for abuse detection
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
}

impl GenerateOptions {
    /// Create new options with default values
    pub fn new() -> Self {
        Self::default()
    }

    /// Set max tokens
    pub fn with_max_tokens(mut self, max_tokens: usize) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }

    /// Set temperature
    pub fn with_temperature(mut self, temperature: f32) -> Self {
        self.temperature = Some(temperature);
        self
    }

    /// Set top-p
    pub fn with_top_p(mut self, top_p: f32) -> Self {
        self.top_p = Some(top_p);
        self
    }

    /// Add stop sequences
    pub fn with_stop(mut self, stop: Vec<String>) -> Self {
        self.stop = stop;
        self
    }

    /// Add tools
    pub fn with_tools(mut self, tools: Vec<ToolDefinition>) -> Self {
        self.tools = tools;
        self
    }

    /// Set tool choice
    pub fn with_tool_choice(mut self, choice: ToolChoice) -> Self {
        self.tool_choice = Some(choice);
        self
    }
}

/// Definition of a tool/function the model can call
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolDefinition {
    /// Tool name
    pub name: String,

    /// Tool description
    pub description: String,

    /// JSON Schema for parameters
    pub parameters: serde_json::Value,
}

impl ToolDefinition {
    /// Create a new tool definition
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        parameters: serde_json::Value,
    ) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            parameters,
        }
    }
}

/// Tool choice behavior
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolChoice {
    /// Model decides whether to use tools
    Auto,
    /// Model must not use any tools
    None,
    /// Model must use at least one tool
    Required,
    /// Model must use a specific tool
    Tool { name: String },
}

/// Stream of response chunks
pub type ResponseStream =
    Pin<Box<dyn futures::Stream<Item = Result<StreamChunk>> + Send + 'static>>;

/// Trait for LLM model implementations
#[async_trait]
pub trait Model: Send + Sync {
    /// Generate a response for the given messages
    async fn generate(
        &self,
        messages: &[Message],
        options: &GenerateOptions,
    ) -> Result<ModelResponse>;

    /// Generate a streaming response
    async fn generate_stream(
        &self,
        messages: &[Message],
        options: &GenerateOptions,
    ) -> Result<ResponseStream>;

    /// Count tokens in text
    fn count_tokens(&self, text: &str) -> Result<usize>;

    /// Count tokens in messages
    fn count_message_tokens(&self, messages: &[Message]) -> Result<usize> {
        let mut total = 0;
        for msg in messages {
            // Basic token counting - providers can override
            total += self.count_tokens(&msg.text())?;
            total += 4; // Overhead per message
        }
        Ok(total)
    }

    /// Get the model name
    fn model_name(&self) -> &str;

    /// Get the maximum context length
    fn max_context_length(&self) -> usize {
        128_000 // Default for modern models
    }
}

/// Extension trait for convenient model operations
#[async_trait]
pub trait ModelExt: Model {
    /// Simple text completion
    async fn complete(&self, prompt: &str) -> Result<String> {
        let messages = vec![Message::user(prompt)];
        let response = self.generate(&messages, &GenerateOptions::default()).await?;
        Ok(response.content)
    }

    /// Chat completion with system prompt
    async fn chat(&self, system: &str, user: &str) -> Result<String> {
        let messages = vec![Message::system(system), Message::user(user)];
        let response = self.generate(&messages, &GenerateOptions::default()).await?;
        Ok(response.content)
    }

    /// Generate with tool use, returning tool calls if any
    async fn generate_with_tools(
        &self,
        messages: &[Message],
        tools: Vec<ToolDefinition>,
    ) -> Result<(String, Vec<ToolCall>)> {
        let options = GenerateOptions::new().with_tools(tools);
        let response = self.generate(messages, &options).await?;
        Ok((response.content, response.tool_calls))
    }
}

// Blanket implementation
impl<T: Model> ModelExt for T {}
