//! Anthropic (Claude) model implementation

use async_trait::async_trait;
use futures::StreamExt;
use reqwest::Client;
use serde::{Deserialize, Serialize};

use crate::config::ModelConfig;
use crate::error::{Error, Result};
use crate::message::{Message, Role, ToolCall};
use crate::model::response::{ModelResponse, StreamChunk, ToolCallDelta};
use crate::model::traits::{GenerateOptions, Model, ResponseStream, ToolChoice, ToolDefinition};
use crate::types::{StopReason, TokenUsage};

const DEFAULT_BASE_URL: &str = "https://api.anthropic.com";
const API_VERSION: &str = "2023-06-01";

/// Anthropic (Claude) model client
pub struct AnthropicModel {
    client: Client,
    api_key: String,
    base_url: String,
    model_name: String,
    default_max_tokens: usize,
    default_temperature: Option<f32>,
}

impl AnthropicModel {
    /// Create a new Anthropic model client
    pub fn new(api_key: impl Into<String>, model_name: impl Into<String>) -> Self {
        Self {
            client: Client::new(),
            api_key: api_key.into(),
            base_url: DEFAULT_BASE_URL.to_string(),
            model_name: model_name.into(),
            default_max_tokens: 4096,
            default_temperature: None,
        }
    }

    /// Create from a ModelConfig
    pub fn from_config(config: &ModelConfig) -> Result<Self> {
        let api_key = config
            .api_key
            .clone()
            .ok_or_else(|| Error::Config("Anthropic API key is required".to_string()))?;

        let mut model = Self::new(api_key, &config.model_name);

        if let Some(ref base_url) = config.base_url {
            model.base_url = base_url.clone();
        }

        if let Some(max_tokens) = config.max_tokens {
            model.default_max_tokens = max_tokens;
        }
        model.default_temperature = config.temperature;

        Ok(model)
    }

    /// Set the base URL
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into();
        self
    }

    /// Set default max tokens
    pub fn with_default_max_tokens(mut self, max_tokens: usize) -> Self {
        self.default_max_tokens = max_tokens;
        self
    }

    /// Set default temperature
    pub fn with_default_temperature(mut self, temperature: f32) -> Self {
        self.default_temperature = Some(temperature);
        self
    }

    /// Extract system message and convert remaining messages to Anthropic format
    fn prepare_messages(&self, messages: &[Message]) -> (Option<String>, Vec<AnthropicMessage>) {
        let mut system_prompt = None;
        let mut anthropic_messages = Vec::new();

        for msg in messages {
            match msg.role {
                Role::System => {
                    // Anthropic uses a separate system parameter
                    system_prompt = Some(msg.text());
                }
                Role::User => {
                    anthropic_messages.push(AnthropicMessage {
                        role: "user".to_string(),
                        content: AnthropicContent::Text(msg.text()),
                    });
                }
                Role::Assistant => {
                    if msg.tool_calls.is_empty() {
                        anthropic_messages.push(AnthropicMessage {
                            role: "assistant".to_string(),
                            content: AnthropicContent::Text(msg.text()),
                        });
                    } else {
                        // Assistant message with tool use
                        let mut content_blocks = Vec::new();

                        if !msg.text().is_empty() {
                            content_blocks.push(AnthropicContentBlock::Text {
                                text: msg.text(),
                            });
                        }

                        for tc in &msg.tool_calls {
                            content_blocks.push(AnthropicContentBlock::ToolUse {
                                id: tc.id.clone(),
                                name: tc.name.clone(),
                                input: tc.arguments.clone(),
                            });
                        }

                        anthropic_messages.push(AnthropicMessage {
                            role: "assistant".to_string(),
                            content: AnthropicContent::Blocks(content_blocks),
                        });
                    }
                }
                Role::Tool => {
                    // Tool results in Anthropic format
                    anthropic_messages.push(AnthropicMessage {
                        role: "user".to_string(),
                        content: AnthropicContent::Blocks(vec![AnthropicContentBlock::ToolResult {
                            tool_use_id: msg.tool_call_id.clone().unwrap_or_default(),
                            content: msg.text(),
                        }]),
                    });
                }
            }
        }

        (system_prompt, anthropic_messages)
    }

    /// Convert tool definitions to Anthropic format
    fn convert_tools(tools: &[ToolDefinition]) -> Vec<AnthropicTool> {
        tools
            .iter()
            .map(|t| AnthropicTool {
                name: t.name.clone(),
                description: t.description.clone(),
                input_schema: t.parameters.clone(),
            })
            .collect()
    }
}

#[async_trait]
impl Model for AnthropicModel {
    async fn generate(
        &self,
        messages: &[Message],
        options: &GenerateOptions,
    ) -> Result<ModelResponse> {
        let (system, anthropic_messages) = self.prepare_messages(messages);

        let max_tokens = options.max_tokens.unwrap_or(self.default_max_tokens);
        let temperature = options.temperature.or(self.default_temperature);

        let mut request = AnthropicRequest {
            model: self.model_name.clone(),
            messages: anthropic_messages,
            max_tokens,
            system,
            temperature,
            tools: None,
            tool_choice: None,
            stream: Some(false),
        };

        // Add tools if provided
        if !options.tools.is_empty() {
            request.tools = Some(Self::convert_tools(&options.tools));

            request.tool_choice = options.tool_choice.as_ref().map(|tc| match tc {
                ToolChoice::Auto => AnthropicToolChoice::Auto,
                ToolChoice::None => AnthropicToolChoice::None,
                ToolChoice::Required => AnthropicToolChoice::Any,
                ToolChoice::Tool { name } => AnthropicToolChoice::Tool {
                    name: name.clone(),
                },
            });
        }

        let url = format!("{}/v1/messages", self.base_url);

        let response = self
            .client
            .post(&url)
            .header("x-api-key", &self.api_key)
            .header("anthropic-version", API_VERSION)
            .header("content-type", "application/json")
            .json(&request)
            .send()
            .await?;

        if !response.status().is_success() {
            let status = response.status();
            let error_body = response.text().await.unwrap_or_default();
            return Err(Error::api(
                format!("Anthropic API error: {}", error_body),
                Some(status.as_u16()),
            ));
        }

        let api_response: AnthropicResponse = response.json().await?;
        self.convert_response(api_response)
    }

    async fn generate_stream(
        &self,
        messages: &[Message],
        options: &GenerateOptions,
    ) -> Result<ResponseStream> {
        let (system, anthropic_messages) = self.prepare_messages(messages);

        let max_tokens = options.max_tokens.unwrap_or(self.default_max_tokens);
        let temperature = options.temperature.or(self.default_temperature);

        let mut request = AnthropicRequest {
            model: self.model_name.clone(),
            messages: anthropic_messages,
            max_tokens,
            system,
            temperature,
            tools: None,
            tool_choice: None,
            stream: Some(true),
        };

        if !options.tools.is_empty() {
            request.tools = Some(Self::convert_tools(&options.tools));
        }

        let url = format!("{}/v1/messages", self.base_url);

        let response = self
            .client
            .post(&url)
            .header("x-api-key", &self.api_key)
            .header("anthropic-version", API_VERSION)
            .header("content-type", "application/json")
            .json(&request)
            .send()
            .await?;

        if !response.status().is_success() {
            let status = response.status();
            let error_body = response.text().await.unwrap_or_default();
            return Err(Error::api(
                format!("Anthropic API error: {}", error_body),
                Some(status.as_u16()),
            ));
        }

        // Parse SSE stream
        let stream = response.bytes_stream();

        let mapped_stream = stream.map(move |chunk_result| -> Result<StreamChunk> {
            match chunk_result {
                Ok(bytes) => {
                    let text = String::from_utf8_lossy(&bytes);
                    // Parse SSE events
                    for line in text.lines() {
                        if let Some(data) = line.strip_prefix("data: ") {
                            if data == "[DONE]" {
                                return Ok(StreamChunk {
                                    delta: String::new(),
                                    tool_call_deltas: Vec::new(),
                                    is_final: true,
                                    stop_reason: Some(StopReason::EndTurn),
                                    usage: None,
                                });
                            }

                            if let Ok(event) = serde_json::from_str::<AnthropicStreamEvent>(data) {
                                match event {
                                    AnthropicStreamEvent::ContentBlockDelta { delta, index } => {
                                        match delta {
                                            AnthropicDelta::TextDelta { text } => {
                                                return Ok(StreamChunk {
                                                    delta: text,
                                                    tool_call_deltas: Vec::new(),
                                                    is_final: false,
                                                    stop_reason: None,
                                                    usage: None,
                                                });
                                            }
                                            AnthropicDelta::InputJsonDelta { partial_json } => {
                                                return Ok(StreamChunk {
                                                    delta: String::new(),
                                                    tool_call_deltas: vec![ToolCallDelta {
                                                        index,
                                                        id: None,
                                                        name: None,
                                                        arguments: Some(partial_json),
                                                    }],
                                                    is_final: false,
                                                    stop_reason: None,
                                                    usage: None,
                                                });
                                            }
                                        }
                                    }
                                    AnthropicStreamEvent::MessageDelta { delta, usage } => {
                                        let stop_reason = delta.stop_reason.map(|r| match r.as_str() {
                                            "end_turn" => StopReason::EndTurn,
                                            "tool_use" => StopReason::ToolUse,
                                            "max_tokens" => StopReason::MaxTokens,
                                            _ => StopReason::Unknown,
                                        });

                                        return Ok(StreamChunk {
                                            delta: String::new(),
                                            tool_call_deltas: Vec::new(),
                                            is_final: stop_reason.is_some(),
                                            stop_reason,
                                            usage: usage.map(|u| TokenUsage {
                                                prompt_tokens: 0,
                                                completion_tokens: u.output_tokens,
                                                total_tokens: u.output_tokens,
                                                cached_tokens: None,
                                            }),
                                        });
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }

                    Ok(StreamChunk {
                        delta: String::new(),
                        tool_call_deltas: Vec::new(),
                        is_final: false,
                        stop_reason: None,
                        usage: None,
                    })
                }
                Err(e) => Err(Error::Internal(format!("Stream error: {}", e))),
            }
        });

        Ok(Box::pin(mapped_stream))
    }

    fn count_tokens(&self, text: &str) -> Result<usize> {
        // Anthropic uses a similar tokenizer to OpenAI
        // For accuracy, you'd use the actual Anthropic tokenizer
        // This is an approximation
        let bpe = tiktoken_rs::cl100k_base().map_err(|e| Error::Internal(e.to_string()))?;
        Ok(bpe.encode_with_special_tokens(text).len())
    }

    fn model_name(&self) -> &str {
        &self.model_name
    }
}

impl AnthropicModel {
    fn convert_response(&self, response: AnthropicResponse) -> Result<ModelResponse> {
        let mut content = String::new();
        let mut tool_calls = Vec::new();

        for block in response.content {
            match block {
                AnthropicContentBlock::Text { text } => {
                    content.push_str(&text);
                }
                AnthropicContentBlock::ToolUse { id, name, input } => {
                    tool_calls.push(ToolCall {
                        id,
                        name,
                        arguments: input,
                    });
                }
                _ => {}
            }
        }

        let stop_reason = match response.stop_reason.as_deref() {
            Some("end_turn") => StopReason::EndTurn,
            Some("tool_use") => StopReason::ToolUse,
            Some("max_tokens") => StopReason::MaxTokens,
            Some("stop_sequence") => StopReason::StopSequence,
            _ => StopReason::Unknown,
        };

        let usage = TokenUsage {
            prompt_tokens: response.usage.input_tokens,
            completion_tokens: response.usage.output_tokens,
            total_tokens: response.usage.input_tokens + response.usage.output_tokens,
            cached_tokens: None,
        };

        Ok(ModelResponse {
            content,
            tool_calls,
            stop_reason,
            usage,
            model: response.model,
            raw: None,
        })
    }
}

// API Types

#[derive(Debug, Serialize)]
struct AnthropicRequest {
    model: String,
    messages: Vec<AnthropicMessage>,
    max_tokens: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    system: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<Vec<AnthropicTool>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<AnthropicToolChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stream: Option<bool>,
}

#[derive(Debug, Serialize)]
struct AnthropicMessage {
    role: String,
    content: AnthropicContent,
}

#[derive(Debug, Serialize)]
#[serde(untagged)]
enum AnthropicContent {
    Text(String),
    Blocks(Vec<AnthropicContentBlock>),
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "type")]
enum AnthropicContentBlock {
    #[serde(rename = "text")]
    Text { text: String },
    #[serde(rename = "tool_use")]
    ToolUse {
        id: String,
        name: String,
        input: serde_json::Value,
    },
    #[serde(rename = "tool_result")]
    ToolResult {
        tool_use_id: String,
        content: String,
    },
}

#[derive(Debug, Serialize)]
struct AnthropicTool {
    name: String,
    description: String,
    input_schema: serde_json::Value,
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum AnthropicToolChoice {
    Auto,
    Any,
    None,
    Tool { name: String },
}

#[derive(Debug, Deserialize)]
struct AnthropicResponse {
    #[allow(dead_code)]
    id: String,
    model: String,
    content: Vec<AnthropicContentBlock>,
    stop_reason: Option<String>,
    usage: AnthropicUsage,
}

#[derive(Debug, Deserialize)]
struct AnthropicUsage {
    input_tokens: usize,
    output_tokens: usize,
}

// Streaming types

#[derive(Debug, Deserialize)]
#[serde(tag = "type")]
enum AnthropicStreamEvent {
    #[serde(rename = "message_start")]
    MessageStart { message: serde_json::Value },
    #[serde(rename = "content_block_start")]
    ContentBlockStart {
        index: usize,
        content_block: serde_json::Value,
    },
    #[serde(rename = "content_block_delta")]
    ContentBlockDelta { index: usize, delta: AnthropicDelta },
    #[serde(rename = "content_block_stop")]
    ContentBlockStop { index: usize },
    #[serde(rename = "message_delta")]
    MessageDelta {
        delta: AnthropicMessageDelta,
        usage: Option<AnthropicStreamUsage>,
    },
    #[serde(rename = "message_stop")]
    MessageStop,
    #[serde(rename = "ping")]
    Ping,
    #[serde(rename = "error")]
    Error { error: serde_json::Value },
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type")]
enum AnthropicDelta {
    #[serde(rename = "text_delta")]
    TextDelta { text: String },
    #[serde(rename = "input_json_delta")]
    InputJsonDelta { partial_json: String },
}

#[derive(Debug, Deserialize)]
struct AnthropicMessageDelta {
    stop_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
struct AnthropicStreamUsage {
    output_tokens: usize,
}
