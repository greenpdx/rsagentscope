//! OpenAI model implementation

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

const DEFAULT_BASE_URL: &str = "https://api.openai.com/v1";

/// OpenAI model client
pub struct OpenAIModel {
    client: Client,
    api_key: String,
    base_url: String,
    model_name: String,
    default_max_tokens: Option<usize>,
    default_temperature: Option<f32>,
}

impl OpenAIModel {
    /// Create a new OpenAI model client
    pub fn new(api_key: impl Into<String>, model_name: impl Into<String>) -> Self {
        Self {
            client: Client::new(),
            api_key: api_key.into(),
            base_url: DEFAULT_BASE_URL.to_string(),
            model_name: model_name.into(),
            default_max_tokens: None,
            default_temperature: None,
        }
    }

    /// Create from a ModelConfig
    pub fn from_config(config: &ModelConfig) -> Result<Self> {
        let api_key = config
            .api_key
            .clone()
            .ok_or_else(|| Error::Config("OpenAI API key is required".to_string()))?;

        let mut model = Self::new(api_key, &config.model_name);

        if let Some(ref base_url) = config.base_url {
            model.base_url = base_url.clone();
        }

        model.default_max_tokens = config.max_tokens;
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
        self.default_max_tokens = Some(max_tokens);
        self
    }

    /// Set default temperature
    pub fn with_default_temperature(mut self, temperature: f32) -> Self {
        self.default_temperature = Some(temperature);
        self
    }

    /// Convert messages to OpenAI format
    fn convert_messages(&self, messages: &[Message]) -> Vec<OpenAIMessage> {
        messages
            .iter()
            .map(|msg| {
                let role = match msg.role {
                    Role::System => "system",
                    Role::User => "user",
                    Role::Assistant => "assistant",
                    Role::Tool => "tool",
                };

                let mut oai_msg = OpenAIMessage {
                    role: role.to_string(),
                    content: Some(msg.text()),
                    name: msg.name.clone(),
                    tool_calls: if msg.tool_calls.is_empty() {
                        None
                    } else {
                        Some(
                            msg.tool_calls
                                .iter()
                                .map(|tc| OpenAIToolCall {
                                    id: tc.id.clone(),
                                    r#type: "function".to_string(),
                                    function: OpenAIFunction {
                                        name: tc.name.clone(),
                                        arguments: tc.arguments.to_string(),
                                    },
                                })
                                .collect(),
                        )
                    },
                    tool_call_id: msg.tool_call_id.clone(),
                };

                // Tool messages shouldn't have content in the same field
                if msg.role == Role::Tool {
                    oai_msg.content = Some(msg.text());
                }

                oai_msg
            })
            .collect()
    }

    /// Convert tools to OpenAI format
    fn convert_tools(&self, tools: &[ToolDefinition]) -> Vec<OpenAITool> {
        tools
            .iter()
            .map(|t| OpenAITool {
                r#type: "function".to_string(),
                function: OpenAIToolFunction {
                    name: t.name.clone(),
                    description: t.description.clone(),
                    parameters: t.parameters.clone(),
                },
            })
            .collect()
    }

    /// Build the request body
    fn build_request(
        &self,
        messages: &[Message],
        options: &GenerateOptions,
        stream: bool,
    ) -> OpenAIRequest {
        let mut request = OpenAIRequest {
            model: self.model_name.clone(),
            messages: self.convert_messages(messages),
            max_tokens: options
                .max_tokens
                .or(self.default_max_tokens)
                .unwrap_or(4096),
            temperature: options.temperature.or(self.default_temperature),
            top_p: options.top_p,
            stop: if options.stop.is_empty() {
                None
            } else {
                Some(options.stop.clone())
            },
            presence_penalty: options.presence_penalty,
            frequency_penalty: options.frequency_penalty,
            user: options.user.clone(),
            stream,
            tools: None,
            tool_choice: None,
        };

        if !options.tools.is_empty() {
            request.tools = Some(self.convert_tools(&options.tools));
            request.tool_choice = options.tool_choice.as_ref().map(|tc| match tc {
                ToolChoice::Auto => serde_json::json!("auto"),
                ToolChoice::None => serde_json::json!("none"),
                ToolChoice::Required => serde_json::json!("required"),
                ToolChoice::Tool { name } => {
                    serde_json::json!({"type": "function", "function": {"name": name}})
                }
            });
        }

        request
    }

    /// Parse the API response
    fn parse_response(&self, response: OpenAIResponse) -> Result<ModelResponse> {
        let choice = response
            .choices
            .into_iter()
            .next()
            .ok_or_else(|| Error::Model("No choices in response".to_string()))?;

        let content = choice.message.content.unwrap_or_default();

        let tool_calls = choice
            .message
            .tool_calls
            .unwrap_or_default()
            .into_iter()
            .map(|tc| {
                let arguments = serde_json::from_str(&tc.function.arguments)
                    .unwrap_or(serde_json::Value::Object(serde_json::Map::new()));
                ToolCall::new(tc.id, tc.function.name, arguments)
            })
            .collect::<Vec<_>>();

        let stop_reason = match choice.finish_reason.as_deref() {
            Some("stop") => StopReason::EndTurn,
            Some("length") => StopReason::MaxTokens,
            Some("tool_calls") => StopReason::ToolUse,
            _ => StopReason::Unknown,
        };

        let usage = response
            .usage
            .map(|u| TokenUsage::new(u.prompt_tokens, u.completion_tokens))
            .unwrap_or_default();

        Ok(ModelResponse::new(content, &response.model)
            .with_tool_calls(tool_calls)
            .with_stop_reason(stop_reason)
            .with_usage(usage))
    }
}

#[async_trait]
impl Model for OpenAIModel {
    async fn generate(
        &self,
        messages: &[Message],
        options: &GenerateOptions,
    ) -> Result<ModelResponse> {
        let request = self.build_request(messages, options, false);

        let response = self
            .client
            .post(format!("{}/chat/completions", self.base_url))
            .header("Authorization", format!("Bearer {}", self.api_key))
            .header("Content-Type", "application/json")
            .json(&request)
            .send()
            .await?;

        let status = response.status();
        if !status.is_success() {
            let error_text = response.text().await.unwrap_or_default();
            return Err(Error::api(
                format!("OpenAI API error: {}", error_text),
                Some(status.as_u16()),
            ));
        }

        let api_response: OpenAIResponse = response.json().await?;
        self.parse_response(api_response)
    }

    async fn generate_stream(
        &self,
        messages: &[Message],
        options: &GenerateOptions,
    ) -> Result<ResponseStream> {
        let request = self.build_request(messages, options, true);

        let response = self
            .client
            .post(format!("{}/chat/completions", self.base_url))
            .header("Authorization", format!("Bearer {}", self.api_key))
            .header("Content-Type", "application/json")
            .json(&request)
            .send()
            .await?;

        let status = response.status();
        if !status.is_success() {
            let error_text = response.text().await.unwrap_or_default();
            return Err(Error::api(
                format!("OpenAI API error: {}", error_text),
                Some(status.as_u16()),
            ));
        }

        let stream = response.bytes_stream();

        let parsed_stream = stream.filter_map(move |result| async move {
            match result {
                Ok(bytes) => {
                    let text = String::from_utf8_lossy(&bytes);
                    parse_sse_chunks(&text)
                }
                Err(e) => Some(Err(Error::Http(e))),
            }
        });

        Ok(Box::pin(parsed_stream))
    }

    fn count_tokens(&self, text: &str) -> Result<usize> {
        // Use tiktoken for accurate token counting
        let bpe = tiktoken_rs::get_bpe_from_model(&self.model_name).unwrap_or_else(|_| {
            tiktoken_rs::get_bpe_from_model("gpt-4o").expect("fallback tokenizer")
        });
        Ok(bpe.encode_with_special_tokens(text).len())
    }

    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn max_context_length(&self) -> usize {
        match self.model_name.as_str() {
            m if m.contains("gpt-4o") => 128_000,
            m if m.contains("gpt-4-turbo") => 128_000,
            m if m.contains("gpt-4-32k") => 32_768,
            m if m.contains("gpt-4") => 8_192,
            m if m.contains("gpt-3.5-turbo-16k") => 16_385,
            m if m.contains("gpt-3.5") => 4_096,
            _ => 128_000,
        }
    }
}

/// Parse SSE chunks from the stream
fn parse_sse_chunks(text: &str) -> Option<Result<StreamChunk>> {
    for line in text.lines() {
        if let Some(data) = line.strip_prefix("data: ") {
            if data.trim() == "[DONE]" {
                return None;
            }

            match serde_json::from_str::<OpenAIStreamResponse>(data) {
                Ok(response) => {
                    if let Some(choice) = response.choices.first() {
                        let delta = choice.delta.content.clone().unwrap_or_default();

                        let tool_call_deltas = choice
                            .delta
                            .tool_calls
                            .as_ref()
                            .map(|tcs| {
                                tcs.iter()
                                    .map(|tc| ToolCallDelta {
                                        index: tc.index,
                                        id: tc.id.clone(),
                                        name: tc.function.as_ref().and_then(|f| f.name.clone()),
                                        arguments: tc
                                            .function
                                            .as_ref()
                                            .and_then(|f| f.arguments.clone()),
                                    })
                                    .collect()
                            })
                            .unwrap_or_default();

                        let is_final = choice.finish_reason.is_some();
                        let stop_reason = choice.finish_reason.as_ref().map(|r| match r.as_str() {
                            "stop" => StopReason::EndTurn,
                            "length" => StopReason::MaxTokens,
                            "tool_calls" => StopReason::ToolUse,
                            _ => StopReason::Unknown,
                        });

                        return Some(Ok(StreamChunk {
                            delta,
                            tool_call_deltas,
                            is_final,
                            stop_reason,
                            usage: response.usage.map(|u| TokenUsage::new(u.prompt_tokens, u.completion_tokens)),
                        }));
                    }
                }
                Err(e) => {
                    return Some(Err(Error::Serialization(e)));
                }
            }
        }
    }
    None
}

// OpenAI API types

#[derive(Debug, Serialize)]
struct OpenAIRequest {
    model: String,
    messages: Vec<OpenAIMessage>,
    max_tokens: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stop: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    presence_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    frequency_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    user: Option<String>,
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<Vec<OpenAITool>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<serde_json::Value>,
}

#[derive(Debug, Serialize, Deserialize)]
struct OpenAIMessage {
    role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<OpenAIToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_call_id: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
struct OpenAIToolCall {
    id: String,
    r#type: String,
    function: OpenAIFunction,
}

#[derive(Debug, Serialize, Deserialize)]
struct OpenAIFunction {
    name: String,
    arguments: String,
}

#[derive(Debug, Serialize)]
struct OpenAITool {
    r#type: String,
    function: OpenAIToolFunction,
}

#[derive(Debug, Serialize)]
struct OpenAIToolFunction {
    name: String,
    description: String,
    parameters: serde_json::Value,
}

#[derive(Debug, Deserialize)]
struct OpenAIResponse {
    model: String,
    choices: Vec<OpenAIChoice>,
    usage: Option<OpenAIUsage>,
}

#[derive(Debug, Deserialize)]
struct OpenAIChoice {
    message: OpenAIResponseMessage,
    finish_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
struct OpenAIResponseMessage {
    content: Option<String>,
    tool_calls: Option<Vec<OpenAIToolCall>>,
}

#[derive(Debug, Deserialize)]
struct OpenAIUsage {
    prompt_tokens: usize,
    completion_tokens: usize,
}

#[derive(Debug, Deserialize)]
struct OpenAIStreamResponse {
    choices: Vec<OpenAIStreamChoice>,
    usage: Option<OpenAIUsage>,
}

#[derive(Debug, Deserialize)]
struct OpenAIStreamChoice {
    delta: OpenAIStreamDelta,
    finish_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
struct OpenAIStreamDelta {
    content: Option<String>,
    tool_calls: Option<Vec<OpenAIStreamToolCall>>,
}

#[derive(Debug, Deserialize)]
struct OpenAIStreamToolCall {
    index: usize,
    id: Option<String>,
    function: Option<OpenAIStreamFunction>,
}

#[derive(Debug, Deserialize)]
struct OpenAIStreamFunction {
    name: Option<String>,
    arguments: Option<String>,
}
