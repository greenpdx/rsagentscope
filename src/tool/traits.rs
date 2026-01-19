//! Tool trait definitions

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fmt;

use crate::model::ToolDefinition;

/// Error type for tool execution
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolError {
    /// Error message
    pub message: String,
    /// Error code (optional)
    pub code: Option<String>,
    /// Whether the error is retryable
    pub retryable: bool,
}

impl ToolError {
    /// Create a new tool error
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            code: None,
            retryable: false,
        }
    }

    /// Create a retryable error
    pub fn retryable(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            code: None,
            retryable: true,
        }
    }

    /// Set error code
    pub fn with_code(mut self, code: impl Into<String>) -> Self {
        self.code = Some(code.into());
        self
    }
}

impl fmt::Display for ToolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(ref code) = self.code {
            write!(f, "[{}] {}", code, self.message)
        } else {
            write!(f, "{}", self.message)
        }
    }
}

impl std::error::Error for ToolError {}

impl From<String> for ToolError {
    fn from(s: String) -> Self {
        Self::new(s)
    }
}

impl From<&str> for ToolError {
    fn from(s: &str) -> Self {
        Self::new(s)
    }
}

/// Response from a tool execution
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolResponse {
    /// The result content
    pub content: Value,
    /// Whether the execution was successful
    pub success: bool,
    /// Error information if failed
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<ToolError>,
    /// Execution metadata
    #[serde(default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub metadata: serde_json::Map<String, Value>,
}

impl ToolResponse {
    /// Create a successful response with content
    pub fn success(content: impl Serialize) -> Self {
        Self {
            content: serde_json::to_value(content).unwrap_or(Value::Null),
            success: true,
            error: None,
            metadata: serde_json::Map::new(),
        }
    }

    /// Create a successful response with a text message
    pub fn text(message: impl Into<String>) -> Self {
        Self::success(message.into())
    }

    /// Create a successful response with JSON content
    pub fn json(content: Value) -> Self {
        Self {
            content,
            success: true,
            error: None,
            metadata: serde_json::Map::new(),
        }
    }

    /// Create a failed response
    pub fn error(error: impl Into<ToolError>) -> Self {
        let err = error.into();
        Self {
            content: Value::Null,
            success: false,
            error: Some(err),
            metadata: serde_json::Map::new(),
        }
    }

    /// Add metadata to the response
    pub fn with_metadata(mut self, key: impl Into<String>, value: impl Serialize) -> Self {
        if let Ok(v) = serde_json::to_value(value) {
            self.metadata.insert(key.into(), v);
        }
        self
    }

    /// Check if the response is successful
    pub fn is_success(&self) -> bool {
        self.success
    }

    /// Check if the error is retryable
    pub fn is_retryable(&self) -> bool {
        self.error.as_ref().is_some_and(|e| e.retryable)
    }

    /// Get content as string
    pub fn as_string(&self) -> String {
        match &self.content {
            Value::String(s) => s.clone(),
            other => other.to_string(),
        }
    }
}

/// Result type for tool execution
pub type ToolResult = Result<ToolResponse, ToolError>;

/// Trait for implementing tools
#[async_trait]
pub trait Tool: Send + Sync {
    /// Get the tool name (must be unique)
    fn name(&self) -> &str;

    /// Get a description of what the tool does
    fn description(&self) -> &str;

    /// Get the JSON Schema for the tool parameters
    fn parameters_schema(&self) -> Value;

    /// Execute the tool with the given parameters
    async fn execute(&self, params: Value) -> ToolResult;

    /// Convert to a ToolDefinition for the model API
    fn to_definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: self.name().to_string(),
            description: self.description().to_string(),
            parameters: self.parameters_schema(),
        }
    }

    /// Validate parameters before execution (optional)
    fn validate(&self, _params: &Value) -> Result<(), ToolError> {
        Ok(())
    }

    /// Check if this tool requires confirmation before execution
    fn requires_confirmation(&self) -> bool {
        false
    }

    /// Get the tool's tags for categorization
    fn tags(&self) -> Vec<&str> {
        vec![]
    }
}

/// Macro to create a simple tool from a function
#[macro_export]
macro_rules! tool_fn {
    ($name:ident, $desc:expr, $schema:expr, $func:expr) => {
        pub struct $name;

        #[async_trait::async_trait]
        impl $crate::tool::Tool for $name {
            fn name(&self) -> &str {
                stringify!($name)
            }

            fn description(&self) -> &str {
                $desc
            }

            fn parameters_schema(&self) -> serde_json::Value {
                $schema
            }

            async fn execute(
                &self,
                params: serde_json::Value,
            ) -> $crate::tool::ToolResult {
                $func(params).await
            }
        }
    };
}
