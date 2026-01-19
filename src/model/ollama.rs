//! Ollama model implementation for local LLM inference

use async_trait::async_trait;
use futures::StreamExt;
use reqwest::Client;
use serde::{Deserialize, Serialize};

use crate::config::ModelConfig;
use crate::error::{Error, Result};
use crate::message::{Message, Role, ToolCall};
use crate::model::response::{ModelResponse, StreamChunk};
use crate::model::traits::{GenerateOptions, Model, ResponseStream, ToolDefinition};
use crate::types::{StopReason, TokenUsage};

const DEFAULT_BASE_URL: &str = "http://localhost:11434";

/// Ollama model client for local LLM inference
pub struct OllamaModel {
    client: Client,
    base_url: String,
    model_name: String,
    default_temperature: Option<f32>,
    default_num_predict: Option<usize>,
}

impl OllamaModel {
    /// Create a new Ollama model client
    pub fn new(model_name: impl Into<String>) -> Self {
        Self {
            client: Client::new(),
            base_url: DEFAULT_BASE_URL.to_string(),
            model_name: model_name.into(),
            default_temperature: None,
            default_num_predict: None,
        }
    }

    /// Create from a ModelConfig
    pub fn from_config(config: &ModelConfig) -> Result<Self> {
        let mut model = Self::new(&config.model_name);

        if let Some(ref base_url) = config.base_url {
            model.base_url = base_url.clone();
        }

        model.default_temperature = config.temperature;
        model.default_num_predict = config.max_tokens;

        Ok(model)
    }

    /// Set the base URL
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into();
        self
    }

    /// Set default temperature
    pub fn with_default_temperature(mut self, temperature: f32) -> Self {
        self.default_temperature = Some(temperature);
        self
    }

    /// Set default num_predict (max tokens)
    pub fn with_default_num_predict(mut self, num_predict: usize) -> Self {
        self.default_num_predict = Some(num_predict);
        self
    }

    /// Convert messages to Ollama format
    fn convert_messages(&self, messages: &[Message]) -> Vec<OllamaMessage> {
        messages
            .iter()
            .map(|msg| {
                let role = match msg.role {
                    Role::System => "system",
                    Role::User => "user",
                    Role::Assistant => "assistant",
                    Role::Tool => "tool",
                };

                OllamaMessage {
                    role: role.to_string(),
                    content: msg.text(),
                    images: None,
                    tool_calls: if msg.tool_calls.is_empty() {
                        None
                    } else {
                        Some(
                            msg.tool_calls
                                .iter()
                                .map(|tc| OllamaToolCall {
                                    function: OllamaFunction {
                                        name: tc.name.clone(),
                                        arguments: tc.arguments.clone(),
                                    },
                                })
                                .collect(),
                        )
                    },
                }
            })
            .collect()
    }

    /// Convert tool definitions to Ollama format
    fn convert_tools(tools: &[ToolDefinition]) -> Vec<OllamaTool> {
        tools
            .iter()
            .map(|t| OllamaTool {
                r#type: "function".to_string(),
                function: OllamaToolFunction {
                    name: t.name.clone(),
                    description: t.description.clone(),
                    parameters: t.parameters.clone(),
                },
            })
            .collect()
    }
}

#[async_trait]
impl Model for OllamaModel {
    async fn generate(
        &self,
        messages: &[Message],
        options: &GenerateOptions,
    ) -> Result<ModelResponse> {
        let ollama_messages = self.convert_messages(messages);

        let mut request_options = OllamaOptions::default();
        if let Some(temp) = options.temperature.or(self.default_temperature) {
            request_options.temperature = Some(temp);
        }
        if let Some(max_tokens) = options.max_tokens.or(self.default_num_predict) {
            request_options.num_predict = Some(max_tokens as i32);
        }

        let mut request = OllamaChatRequest {
            model: self.model_name.clone(),
            messages: ollama_messages,
            stream: Some(false),
            options: Some(request_options),
            tools: None,
        };

        if !options.tools.is_empty() {
            request.tools = Some(Self::convert_tools(&options.tools));
        }

        let url = format!("{}/api/chat", self.base_url);

        let response = self
            .client
            .post(&url)
            .json(&request)
            .send()
            .await?;

        if !response.status().is_success() {
            let status = response.status();
            let error_body = response.text().await.unwrap_or_default();
            return Err(Error::api(
                format!("Ollama API error: {}", error_body),
                Some(status.as_u16()),
            ));
        }

        let api_response: OllamaChatResponse = response.json().await?;

        let tool_calls: Vec<ToolCall> = api_response
            .message
            .tool_calls
            .unwrap_or_default()
            .into_iter()
            .enumerate()
            .map(|(i, tc)| ToolCall {
                id: format!("call_{}", i),
                name: tc.function.name,
                arguments: tc.function.arguments,
            })
            .collect();

        let stop_reason = if !tool_calls.is_empty() {
            StopReason::ToolUse
        } else if api_response.done {
            StopReason::EndTurn
        } else {
            StopReason::Unknown
        };

        // Ollama doesn't always provide token counts
        let usage = TokenUsage {
            prompt_tokens: api_response.prompt_eval_count.unwrap_or(0),
            completion_tokens: api_response.eval_count.unwrap_or(0),
            total_tokens: api_response.prompt_eval_count.unwrap_or(0)
                + api_response.eval_count.unwrap_or(0),
            cached_tokens: None,
        };

        Ok(ModelResponse {
            content: api_response.message.content,
            tool_calls,
            stop_reason,
            usage,
            model: api_response.model,
            raw: None,
        })
    }

    async fn generate_stream(
        &self,
        messages: &[Message],
        options: &GenerateOptions,
    ) -> Result<ResponseStream> {
        let ollama_messages = self.convert_messages(messages);

        let mut request_options = OllamaOptions::default();
        if let Some(temp) = options.temperature.or(self.default_temperature) {
            request_options.temperature = Some(temp);
        }
        if let Some(max_tokens) = options.max_tokens.or(self.default_num_predict) {
            request_options.num_predict = Some(max_tokens as i32);
        }

        let request = OllamaChatRequest {
            model: self.model_name.clone(),
            messages: ollama_messages,
            stream: Some(true),
            options: Some(request_options),
            tools: None,
        };

        let url = format!("{}/api/chat", self.base_url);

        let response = self
            .client
            .post(&url)
            .json(&request)
            .send()
            .await?;

        if !response.status().is_success() {
            let status = response.status();
            let error_body = response.text().await.unwrap_or_default();
            return Err(Error::api(
                format!("Ollama API error: {}", error_body),
                Some(status.as_u16()),
            ));
        }

        let stream = response.bytes_stream();

        let mapped_stream = stream.map(move |chunk_result| -> Result<StreamChunk> {
            match chunk_result {
                Ok(bytes) => {
                    let text = String::from_utf8_lossy(&bytes);

                    // Ollama sends NDJSON
                    for line in text.lines() {
                        if line.is_empty() {
                            continue;
                        }

                        if let Ok(chunk) = serde_json::from_str::<OllamaStreamChunk>(line) {
                            let stop_reason = if chunk.done {
                                Some(StopReason::EndTurn)
                            } else {
                                None
                            };

                            let usage = if chunk.done {
                                Some(TokenUsage {
                                    prompt_tokens: chunk.prompt_eval_count.unwrap_or(0),
                                    completion_tokens: chunk.eval_count.unwrap_or(0),
                                    total_tokens: chunk.prompt_eval_count.unwrap_or(0)
                                        + chunk.eval_count.unwrap_or(0),
                                    cached_tokens: None,
                                })
                            } else {
                                None
                            };

                            return Ok(StreamChunk {
                                delta: chunk.message.content,
                                tool_call_deltas: Vec::new(),
                                is_final: chunk.done,
                                stop_reason,
                                usage,
                            });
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
        // Ollama uses various tokenizers depending on the model
        // This is an approximation using cl100k
        let bpe = tiktoken_rs::cl100k_base().map_err(|e| Error::Internal(e.to_string()))?;
        Ok(bpe.encode_with_special_tokens(text).len())
    }

    fn model_name(&self) -> &str {
        &self.model_name
    }
}

// Ollama also supports a simpler generate endpoint
impl OllamaModel {
    /// Simple completion without chat format
    pub async fn complete(&self, prompt: &str, options: &GenerateOptions) -> Result<String> {
        let mut request_options = OllamaOptions::default();
        if let Some(temp) = options.temperature.or(self.default_temperature) {
            request_options.temperature = Some(temp);
        }
        if let Some(max_tokens) = options.max_tokens.or(self.default_num_predict) {
            request_options.num_predict = Some(max_tokens as i32);
        }

        let request = OllamaGenerateRequest {
            model: self.model_name.clone(),
            prompt: prompt.to_string(),
            stream: Some(false),
            options: Some(request_options),
        };

        let url = format!("{}/api/generate", self.base_url);

        let response = self
            .client
            .post(&url)
            .json(&request)
            .send()
            .await?;

        if !response.status().is_success() {
            let status = response.status();
            let error_body = response.text().await.unwrap_or_default();
            return Err(Error::api(
                format!("Ollama API error: {}", error_body),
                Some(status.as_u16()),
            ));
        }

        let api_response: OllamaGenerateResponse = response.json().await?;
        Ok(api_response.response)
    }

    /// List available models
    pub async fn list_models(&self) -> Result<Vec<String>> {
        let url = format!("{}/api/tags", self.base_url);

        let response = self.client.get(&url).send().await?;

        if !response.status().is_success() {
            let status = response.status();
            let error_body = response.text().await.unwrap_or_default();
            return Err(Error::api(
                format!("Ollama API error: {}", error_body),
                Some(status.as_u16()),
            ));
        }

        let api_response: OllamaTagsResponse = response.json().await?;
        Ok(api_response.models.into_iter().map(|m| m.name).collect())
    }

    /// Pull a model
    pub async fn pull_model(&self, model_name: &str) -> Result<()> {
        let url = format!("{}/api/pull", self.base_url);

        let response = self
            .client
            .post(&url)
            .json(&serde_json::json!({"name": model_name}))
            .send()
            .await?;

        if !response.status().is_success() {
            let status = response.status();
            let error_body = response.text().await.unwrap_or_default();
            return Err(Error::api(
                format!("Ollama API error: {}", error_body),
                Some(status.as_u16()),
            ));
        }

        Ok(())
    }
}

// API Types

#[derive(Debug, Serialize)]
struct OllamaChatRequest {
    model: String,
    messages: Vec<OllamaMessage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    options: Option<OllamaOptions>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<Vec<OllamaTool>>,
}

#[derive(Debug, Serialize)]
struct OllamaGenerateRequest {
    model: String,
    prompt: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    options: Option<OllamaOptions>,
}

#[derive(Debug, Serialize, Deserialize)]
struct OllamaMessage {
    role: String,
    content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    images: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<OllamaToolCall>>,
}

#[derive(Debug, Default, Serialize)]
struct OllamaOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    num_predict: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_k: Option<i32>,
}

#[derive(Debug, Serialize)]
struct OllamaTool {
    r#type: String,
    function: OllamaToolFunction,
}

#[derive(Debug, Serialize)]
struct OllamaToolFunction {
    name: String,
    description: String,
    parameters: serde_json::Value,
}

#[derive(Debug, Serialize, Deserialize)]
struct OllamaToolCall {
    function: OllamaFunction,
}

#[derive(Debug, Serialize, Deserialize)]
struct OllamaFunction {
    name: String,
    arguments: serde_json::Value,
}

#[derive(Debug, Deserialize)]
struct OllamaChatResponse {
    model: String,
    message: OllamaMessage,
    done: bool,
    #[serde(default)]
    prompt_eval_count: Option<usize>,
    #[serde(default)]
    eval_count: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct OllamaGenerateResponse {
    #[allow(dead_code)]
    model: String,
    response: String,
    #[allow(dead_code)]
    done: bool,
}

#[derive(Debug, Deserialize)]
struct OllamaStreamChunk {
    #[allow(dead_code)]
    model: String,
    message: OllamaMessage,
    done: bool,
    #[serde(default)]
    prompt_eval_count: Option<usize>,
    #[serde(default)]
    eval_count: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct OllamaTagsResponse {
    models: Vec<OllamaModelInfo>,
}

#[derive(Debug, Deserialize)]
struct OllamaModelInfo {
    name: String,
    #[allow(dead_code)]
    modified_at: String,
    #[allow(dead_code)]
    size: u64,
}
