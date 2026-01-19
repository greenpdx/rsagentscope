//! Model abstraction layer for LLM providers
//!
//! This module provides:
//! - `Model` trait for LLM providers
//! - `OpenAIModel` for OpenAI API
//! - `AnthropicModel` for Claude API
//! - `OllamaModel` for local Ollama inference
//! - `ModelFactory` for easy model creation

mod anthropic;
mod factory;
mod ollama;
mod openai;
mod response;
mod traits;

pub use anthropic::AnthropicModel;
pub use factory::{create_model, ModelFactory};
pub use ollama::OllamaModel;
pub use openai::OpenAIModel;
pub use response::{ModelResponse, StreamChunk, ToolCallDelta};
pub use traits::{GenerateOptions, Model, ModelExt, ResponseStream, ToolChoice, ToolDefinition};
