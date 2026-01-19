//! Parallel tool executor

use futures::future::join_all;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::time::timeout;

use crate::message::ToolCall;
use crate::tool::registry::ToolRegistry;
use crate::tool::traits::{ToolError, ToolResponse};

/// Result of a single tool execution
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecutionResult {
    /// The tool call ID
    pub tool_call_id: String,
    /// The tool name
    pub tool_name: String,
    /// The response from the tool
    pub response: ToolResponse,
    /// Execution duration in milliseconds
    pub duration_ms: u64,
}

impl ExecutionResult {
    /// Check if execution was successful
    pub fn is_success(&self) -> bool {
        self.response.is_success()
    }

    /// Get the response content as a string
    pub fn content_string(&self) -> String {
        self.response.as_string()
    }
}

/// Executor for running tools in parallel
pub struct ToolExecutor {
    /// Tool registry
    registry: Arc<ToolRegistry>,
    /// Maximum concurrent executions
    max_concurrent: usize,
    /// Timeout per tool execution
    timeout: Duration,
    /// Whether to continue on error
    continue_on_error: bool,
}

impl ToolExecutor {
    /// Create a new executor with the given registry
    pub fn new(registry: ToolRegistry) -> Self {
        Self {
            registry: Arc::new(registry),
            max_concurrent: 10,
            timeout: Duration::from_secs(30),
            continue_on_error: true,
        }
    }

    /// Create from an Arc registry
    pub fn with_registry(registry: Arc<ToolRegistry>) -> Self {
        Self {
            registry,
            max_concurrent: 10,
            timeout: Duration::from_secs(30),
            continue_on_error: true,
        }
    }

    /// Set maximum concurrent executions
    pub fn max_concurrent(mut self, max: usize) -> Self {
        self.max_concurrent = max;
        self
    }

    /// Set timeout per tool execution
    pub fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Set whether to continue on error
    pub fn continue_on_error(mut self, continue_on_error: bool) -> Self {
        self.continue_on_error = continue_on_error;
        self
    }

    /// Execute a single tool call
    pub async fn execute_one(&self, tool_call: &ToolCall) -> ExecutionResult {
        let start = Instant::now();

        let response = match self.registry.get(&tool_call.name) {
            Some(tool) => {
                // Validate parameters
                if let Err(e) = tool.validate(&tool_call.arguments) {
                    ToolResponse::error(e)
                } else {
                    // Execute with timeout
                    match timeout(self.timeout, tool.execute(tool_call.arguments.clone())).await {
                        Ok(Ok(response)) => response,
                        Ok(Err(e)) => ToolResponse::error(e),
                        Err(_) => ToolResponse::error(ToolError::retryable(format!(
                            "Tool '{}' execution timed out after {:?}",
                            tool_call.name, self.timeout
                        ))),
                    }
                }
            }
            None => ToolResponse::error(ToolError::new(format!(
                "Tool '{}' not found in registry",
                tool_call.name
            ))),
        };

        ExecutionResult {
            tool_call_id: tool_call.id.clone(),
            tool_name: tool_call.name.clone(),
            response,
            duration_ms: start.elapsed().as_millis() as u64,
        }
    }

    /// Execute multiple tool calls in parallel
    pub async fn execute_many(&self, tool_calls: &[ToolCall]) -> Vec<ExecutionResult> {
        if tool_calls.is_empty() {
            return vec![];
        }

        // Execute in batches if we have a concurrency limit
        let mut results = Vec::with_capacity(tool_calls.len());

        for chunk in tool_calls.chunks(self.max_concurrent) {
            let futures: Vec<_> = chunk.iter().map(|tc| self.execute_one(tc)).collect();

            let batch_results = join_all(futures).await;

            // Check for errors if we should stop on error
            if !self.continue_on_error {
                for result in &batch_results {
                    if !result.is_success() {
                        results.extend(batch_results);
                        return results;
                    }
                }
            }

            results.extend(batch_results);
        }

        results
    }

    /// Execute tool calls and return results as a map
    pub async fn execute_to_map(&self, tool_calls: &[ToolCall]) -> HashMap<String, ExecutionResult> {
        let results = self.execute_many(tool_calls).await;
        results
            .into_iter()
            .map(|r| (r.tool_call_id.clone(), r))
            .collect()
    }

    /// Get the underlying registry
    pub fn registry(&self) -> &ToolRegistry {
        &self.registry
    }

    /// Get a mutable reference to the registry (if solely owned)
    pub fn registry_mut(&mut self) -> Option<&mut ToolRegistry> {
        Arc::get_mut(&mut self.registry)
    }
}

impl Clone for ToolExecutor {
    fn clone(&self) -> Self {
        Self {
            registry: self.registry.clone(),
            max_concurrent: self.max_concurrent,
            timeout: self.timeout,
            continue_on_error: self.continue_on_error,
        }
    }
}

impl std::fmt::Debug for ToolExecutor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ToolExecutor")
            .field("max_concurrent", &self.max_concurrent)
            .field("timeout", &self.timeout)
            .field("continue_on_error", &self.continue_on_error)
            .field("tools", &self.registry.names())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tool::builtin::Calculator;

    #[tokio::test]
    async fn test_execute_one() {
        let mut registry = ToolRegistry::new();
        registry.register(Calculator);

        let executor = ToolExecutor::new(registry);

        let tool_call = ToolCall::new(
            "call_1",
            "calculator",
            serde_json::json!({
                "operation": "add",
                "a": 5,
                "b": 3
            }),
        );

        let result = executor.execute_one(&tool_call).await;
        assert!(result.is_success());
        assert_eq!(result.response.content, serde_json::json!(8.0));
    }

    #[tokio::test]
    async fn test_execute_many() {
        let mut registry = ToolRegistry::new();
        registry.register(Calculator);

        let executor = ToolExecutor::new(registry);

        let tool_calls = vec![
            ToolCall::new(
                "call_1",
                "calculator",
                serde_json::json!({"operation": "add", "a": 1, "b": 2}),
            ),
            ToolCall::new(
                "call_2",
                "calculator",
                serde_json::json!({"operation": "multiply", "a": 3, "b": 4}),
            ),
        ];

        let results = executor.execute_many(&tool_calls).await;
        assert_eq!(results.len(), 2);
        assert!(results.iter().all(|r| r.is_success()));
    }
}
