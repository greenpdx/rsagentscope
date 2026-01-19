//! Error types for RSAgentScope

use thiserror::Error;

/// Result type alias using the RSAgentScope Error
pub type Result<T> = std::result::Result<T, Error>;

/// Main error type for RSAgentScope
#[derive(Error, Debug)]
pub enum Error {
    /// Configuration errors
    #[error("Configuration error: {0}")]
    Config(String),

    /// Model/API errors
    #[error("Model error: {0}")]
    Model(String),

    /// API request errors
    #[error("API error: {message} (status: {status_code:?})")]
    Api {
        message: String,
        status_code: Option<u16>,
    },

    /// Authentication errors
    #[error("Authentication error: {0}")]
    Auth(String),

    /// Rate limiting
    #[error("Rate limit exceeded: {0}")]
    RateLimit(String),

    /// Token limit exceeded
    #[error("Token limit exceeded: used {used}, max {max}")]
    TokenLimit { used: usize, max: usize },

    /// Memory errors
    #[error("Memory error: {0}")]
    Memory(String),

    /// Agent errors
    #[error("Agent error: {0}")]
    Agent(String),

    /// Tool execution errors
    #[error("Tool error: {tool_name} - {message}")]
    Tool { tool_name: String, message: String },

    /// Serialization/deserialization errors
    #[error("Serialization error: {0}")]
    Serialization(#[from] serde_json::Error),

    /// HTTP request errors
    #[error("HTTP error: {0}")]
    Http(#[from] reqwest::Error),

    /// IO errors
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),

    /// Invalid input
    #[error("Invalid input: {0}")]
    InvalidInput(String),

    /// Timeout
    #[error("Operation timed out: {0}")]
    Timeout(String),

    /// Storage errors
    #[error("Storage error: {0}")]
    Storage(String),

    /// RAG/retrieval errors
    #[error("RAG error: {0}")]
    Rag(String),

    /// MCP errors
    #[error("MCP error: {0}")]
    Mcp(String),

    /// Generic internal error
    #[error("Internal error: {0}")]
    Internal(String),
}

impl Error {
    /// Create an API error
    pub fn api(message: impl Into<String>, status_code: Option<u16>) -> Self {
        Self::Api {
            message: message.into(),
            status_code,
        }
    }

    /// Create a tool error
    pub fn tool(tool_name: impl Into<String>, message: impl Into<String>) -> Self {
        Self::Tool {
            tool_name: tool_name.into(),
            message: message.into(),
        }
    }

    /// Check if this error is retryable
    pub fn is_retryable(&self) -> bool {
        matches!(
            self,
            Error::RateLimit(_) | Error::Timeout(_) | Error::Http(_)
        )
    }
}

impl From<crate::tool::ToolError> for Error {
    fn from(err: crate::tool::ToolError) -> Self {
        Error::Tool {
            tool_name: "unknown".to_string(),
            message: err.message,
        }
    }
}
