//! Model factory for creating model instances from configuration

use std::sync::Arc;

use crate::config::{ModelConfig, ModelProvider};
use crate::error::{Error, Result};
use crate::model::anthropic::AnthropicModel;
use crate::model::ollama::OllamaModel;
use crate::model::openai::OpenAIModel;
use crate::model::traits::Model;

/// Create a model from configuration
pub fn create_model(config: &ModelConfig) -> Result<Arc<dyn Model>> {
    match config.provider {
        ModelProvider::OpenAI => {
            let model = OpenAIModel::from_config(config)?;
            Ok(Arc::new(model))
        }
        ModelProvider::Anthropic => {
            let model = AnthropicModel::from_config(config)?;
            Ok(Arc::new(model))
        }
        ModelProvider::Ollama => {
            let model = OllamaModel::from_config(config)?;
            Ok(Arc::new(model))
        }
        ModelProvider::Gemini => {
            Err(Error::Config(
                "Gemini provider is not yet supported. Please create the model instance manually.".to_string()
            ))
        }
        ModelProvider::Custom => {
            Err(Error::Config(
                "Custom provider is not supported by the factory. \
                 Please create the model instance manually.".to_string()
            ))
        }
    }
}

/// Model factory with default configurations
pub struct ModelFactory {
    /// Default OpenAI API key
    openai_api_key: Option<String>,
    /// Default Anthropic API key
    anthropic_api_key: Option<String>,
    /// Default Ollama base URL
    ollama_base_url: String,
}

impl ModelFactory {
    /// Create a new model factory
    pub fn new() -> Self {
        Self {
            openai_api_key: std::env::var("OPENAI_API_KEY").ok(),
            anthropic_api_key: std::env::var("ANTHROPIC_API_KEY").ok(),
            ollama_base_url: std::env::var("OLLAMA_BASE_URL")
                .unwrap_or_else(|_| "http://localhost:11434".to_string()),
        }
    }

    /// Set OpenAI API key
    pub fn with_openai_key(mut self, key: impl Into<String>) -> Self {
        self.openai_api_key = Some(key.into());
        self
    }

    /// Set Anthropic API key
    pub fn with_anthropic_key(mut self, key: impl Into<String>) -> Self {
        self.anthropic_api_key = Some(key.into());
        self
    }

    /// Set Ollama base URL
    pub fn with_ollama_url(mut self, url: impl Into<String>) -> Self {
        self.ollama_base_url = url.into();
        self
    }

    /// Create an OpenAI model
    pub fn openai(&self, model_name: &str) -> Result<Arc<dyn Model>> {
        let api_key = self
            .openai_api_key
            .clone()
            .ok_or_else(|| Error::Config("OpenAI API key not configured".to_string()))?;

        Ok(Arc::new(OpenAIModel::new(api_key, model_name)))
    }

    /// Create a GPT-4 model
    pub fn gpt4(&self) -> Result<Arc<dyn Model>> {
        self.openai("gpt-4")
    }

    /// Create a GPT-4 Turbo model
    pub fn gpt4_turbo(&self) -> Result<Arc<dyn Model>> {
        self.openai("gpt-4-turbo")
    }

    /// Create a GPT-4o model
    pub fn gpt4o(&self) -> Result<Arc<dyn Model>> {
        self.openai("gpt-4o")
    }

    /// Create a GPT-4o mini model
    pub fn gpt4o_mini(&self) -> Result<Arc<dyn Model>> {
        self.openai("gpt-4o-mini")
    }

    /// Create an Anthropic model
    pub fn anthropic(&self, model_name: &str) -> Result<Arc<dyn Model>> {
        let api_key = self
            .anthropic_api_key
            .clone()
            .ok_or_else(|| Error::Config("Anthropic API key not configured".to_string()))?;

        Ok(Arc::new(AnthropicModel::new(api_key, model_name)))
    }

    /// Create a Claude 3 Opus model
    pub fn claude_opus(&self) -> Result<Arc<dyn Model>> {
        self.anthropic("claude-3-opus-20240229")
    }

    /// Create a Claude 3 Sonnet model
    pub fn claude_sonnet(&self) -> Result<Arc<dyn Model>> {
        self.anthropic("claude-3-sonnet-20240229")
    }

    /// Create a Claude 3.5 Sonnet model
    pub fn claude_sonnet_35(&self) -> Result<Arc<dyn Model>> {
        self.anthropic("claude-3-5-sonnet-20241022")
    }

    /// Create a Claude 4 Sonnet model
    pub fn claude_sonnet_4(&self) -> Result<Arc<dyn Model>> {
        self.anthropic("claude-sonnet-4-20250514")
    }

    /// Create a Claude 3 Haiku model
    pub fn claude_haiku(&self) -> Result<Arc<dyn Model>> {
        self.anthropic("claude-3-haiku-20240307")
    }

    /// Create an Ollama model
    pub fn ollama(&self, model_name: &str) -> Result<Arc<dyn Model>> {
        Ok(Arc::new(
            OllamaModel::new(model_name).with_base_url(&self.ollama_base_url),
        ))
    }

    /// Create a Llama 2 model via Ollama
    pub fn llama2(&self) -> Result<Arc<dyn Model>> {
        self.ollama("llama2")
    }

    /// Create a Llama 3 model via Ollama
    pub fn llama3(&self) -> Result<Arc<dyn Model>> {
        self.ollama("llama3")
    }

    /// Create a Mistral model via Ollama
    pub fn mistral(&self) -> Result<Arc<dyn Model>> {
        self.ollama("mistral")
    }

    /// Create a Code Llama model via Ollama
    pub fn codellama(&self) -> Result<Arc<dyn Model>> {
        self.ollama("codellama")
    }

    /// Create a model from configuration
    pub fn from_config(&self, config: &ModelConfig) -> Result<Arc<dyn Model>> {
        create_model(config)
    }
}

impl Default for ModelFactory {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_factory_creation() {
        let factory = ModelFactory::new();
        // Just test that it doesn't panic
        assert!(factory.openai_api_key.is_none() || factory.openai_api_key.is_some());
    }
}
