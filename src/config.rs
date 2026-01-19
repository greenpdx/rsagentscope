//! Configuration management for RSAgentScope

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::env;

use crate::error::{Error, Result};

/// Main configuration for RSAgentScope
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Config {
    /// Model configurations keyed by name
    #[serde(default)]
    pub models: HashMap<String, ModelConfig>,

    /// Default model to use
    #[serde(default)]
    pub default_model: Option<String>,

    /// Memory configuration
    #[serde(default)]
    pub memory: MemoryConfig,

    /// Tracing/logging configuration
    #[serde(default)]
    pub tracing: TracingConfig,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            models: HashMap::new(),
            default_model: None,
            memory: MemoryConfig::default(),
            tracing: TracingConfig::default(),
        }
    }
}

impl Config {
    /// Create a new empty configuration
    pub fn new() -> Self {
        Self::default()
    }

    /// Load configuration from environment variables
    pub fn from_env() -> Result<Self> {
        dotenvy::dotenv().ok();

        let mut config = Self::default();

        // Check for OpenAI configuration
        if let Ok(api_key) = env::var("OPENAI_API_KEY") {
            let model_config = ModelConfig {
                provider: ModelProvider::OpenAI,
                api_key: Some(api_key),
                model_name: env::var("OPENAI_MODEL").unwrap_or_else(|_| "gpt-4o".to_string()),
                base_url: env::var("OPENAI_BASE_URL").ok(),
                max_tokens: env::var("OPENAI_MAX_TOKENS")
                    .ok()
                    .and_then(|s| s.parse().ok()),
                temperature: env::var("OPENAI_TEMPERATURE")
                    .ok()
                    .and_then(|s| s.parse().ok()),
                extra: HashMap::new(),
            };
            config.models.insert("openai".to_string(), model_config);
            if config.default_model.is_none() {
                config.default_model = Some("openai".to_string());
            }
        }

        // Check for Anthropic configuration
        if let Ok(api_key) = env::var("ANTHROPIC_API_KEY") {
            let model_config = ModelConfig {
                provider: ModelProvider::Anthropic,
                api_key: Some(api_key),
                model_name: env::var("ANTHROPIC_MODEL")
                    .unwrap_or_else(|_| "claude-sonnet-4-20250514".to_string()),
                base_url: env::var("ANTHROPIC_BASE_URL").ok(),
                max_tokens: env::var("ANTHROPIC_MAX_TOKENS")
                    .ok()
                    .and_then(|s| s.parse().ok()),
                temperature: env::var("ANTHROPIC_TEMPERATURE")
                    .ok()
                    .and_then(|s| s.parse().ok()),
                extra: HashMap::new(),
            };
            config.models.insert("anthropic".to_string(), model_config);
            if config.default_model.is_none() {
                config.default_model = Some("anthropic".to_string());
            }
        }

        Ok(config)
    }

    /// Get a model configuration by name
    pub fn get_model(&self, name: &str) -> Result<&ModelConfig> {
        self.models
            .get(name)
            .ok_or_else(|| Error::Config(format!("Model '{}' not found in configuration", name)))
    }

    /// Get the default model configuration
    pub fn get_default_model(&self) -> Result<&ModelConfig> {
        let name = self
            .default_model
            .as_ref()
            .ok_or_else(|| Error::Config("No default model configured".to_string()))?;
        self.get_model(name)
    }

    /// Add a model configuration
    pub fn add_model(&mut self, name: impl Into<String>, config: ModelConfig) {
        let name = name.into();
        if self.default_model.is_none() {
            self.default_model = Some(name.clone());
        }
        self.models.insert(name, config);
    }
}

/// Configuration for a specific model
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    /// The provider (OpenAI, Anthropic, etc.)
    pub provider: ModelProvider,

    /// API key for authentication
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key: Option<String>,

    /// Model name/ID to use
    pub model_name: String,

    /// Base URL override
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,

    /// Maximum tokens to generate
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<usize>,

    /// Temperature for sampling
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,

    /// Extra provider-specific options
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub extra: HashMap<String, serde_json::Value>,
}

impl ModelConfig {
    /// Create a new OpenAI model config
    pub fn openai(model_name: impl Into<String>, api_key: impl Into<String>) -> Self {
        Self {
            provider: ModelProvider::OpenAI,
            api_key: Some(api_key.into()),
            model_name: model_name.into(),
            base_url: None,
            max_tokens: None,
            temperature: None,
            extra: HashMap::new(),
        }
    }

    /// Create a new Anthropic model config
    pub fn anthropic(model_name: impl Into<String>, api_key: impl Into<String>) -> Self {
        Self {
            provider: ModelProvider::Anthropic,
            api_key: Some(api_key.into()),
            model_name: model_name.into(),
            base_url: None,
            max_tokens: None,
            temperature: None,
            extra: HashMap::new(),
        }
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

    /// Set base URL
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = Some(base_url.into());
        self
    }
}

/// Supported model providers
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelProvider {
    OpenAI,
    Anthropic,
    Gemini,
    Ollama,
    Custom,
}

impl Default for ModelProvider {
    fn default() -> Self {
        Self::OpenAI
    }
}

/// Memory configuration
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MemoryConfig {
    /// Maximum messages to keep in working memory
    #[serde(default = "default_max_messages")]
    pub max_messages: usize,

    /// Maximum tokens for context window
    #[serde(default)]
    pub max_tokens: Option<usize>,

    /// Enable long-term memory
    #[serde(default)]
    pub enable_long_term: bool,
}

fn default_max_messages() -> usize {
    100
}

/// Tracing configuration
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TracingConfig {
    /// Enable tracing
    #[serde(default)]
    pub enabled: bool,

    /// Log level
    #[serde(default = "default_log_level")]
    pub level: String,

    /// Export to OpenTelemetry
    #[serde(default)]
    pub opentelemetry: bool,
}

fn default_log_level() -> String {
    "info".to_string()
}
