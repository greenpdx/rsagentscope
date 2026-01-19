//! ReAct (Reasoning + Acting) Agent Implementation
//!
//! The ReAct agent follows the pattern:
//! 1. Observe: Receive input
//! 2. Think: Reason about what to do
//! 3. Act: Execute tools or generate response
//! 4. Repeat until task is complete

use async_trait::async_trait;
use std::sync::Arc;

use crate::agent::state::{AgentState, AgentStatus};
use crate::agent::traits::Agent;
use crate::error::{Error, Result};
use crate::memory::{Memory, WorkingMemory};
use crate::message::{Message, ToolCall};
use crate::model::{GenerateOptions, Model, ToolChoice};
use crate::tool::{ExecutionResult, ToolExecutor, ToolRegistry};

/// Configuration for the ReAct agent
#[derive(Debug, Clone)]
pub struct ReactConfig {
    /// Maximum reasoning steps before stopping
    pub max_steps: usize,
    /// Whether to allow parallel tool execution
    pub parallel_tools: bool,
    /// Maximum tool calls per step
    pub max_tools_per_step: usize,
    /// Whether to include tool results in memory
    pub store_tool_results: bool,
    /// Stop when the model doesn't call any tools
    pub stop_on_no_tools: bool,
    /// System prompt template (use {tools} for tool descriptions)
    pub system_template: Option<String>,
}

impl Default for ReactConfig {
    fn default() -> Self {
        Self {
            max_steps: 10,
            parallel_tools: true,
            max_tools_per_step: 5,
            store_tool_results: true,
            stop_on_no_tools: true,
            system_template: None,
        }
    }
}

impl ReactConfig {
    /// Create a new config with max steps
    pub fn with_max_steps(max_steps: usize) -> Self {
        Self {
            max_steps,
            ..Default::default()
        }
    }
}

/// A ReAct agent that can use tools to accomplish tasks
pub struct ReactAgent {
    /// Agent name
    name: String,
    /// The underlying model
    model: Arc<dyn Model>,
    /// Agent's memory
    memory: WorkingMemory,
    /// Agent state
    state: AgentState,
    /// Tool executor
    executor: ToolExecutor,
    /// Default generation options
    options: GenerateOptions,
    /// ReAct configuration
    config: ReactConfig,
}

impl ReactAgent {
    /// Create a new ReAct agent
    pub fn new(
        name: impl Into<String>,
        model: Arc<dyn Model>,
        tools: ToolRegistry,
    ) -> Self {
        Self {
            name: name.into(),
            model,
            memory: WorkingMemory::new(),
            state: AgentState::new(),
            executor: ToolExecutor::new(tools),
            options: GenerateOptions::default(),
            config: ReactConfig::default(),
        }
    }

    /// Set the system prompt
    pub fn with_system_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.memory.set_system_prompt(prompt);
        self
    }

    /// Set the configuration
    pub fn with_config(mut self, config: ReactConfig) -> Self {
        self.config = config;
        self
    }

    /// Set generation options
    pub fn with_options(mut self, options: GenerateOptions) -> Self {
        self.options = options;
        self
    }

    /// Set maximum steps
    pub fn with_max_steps(mut self, max_steps: usize) -> Self {
        self.config.max_steps = max_steps;
        self
    }

    /// Get the tool executor
    pub fn executor(&self) -> &ToolExecutor {
        &self.executor
    }

    /// Get the tool registry
    pub fn tools(&self) -> &ToolRegistry {
        self.executor.registry()
    }

    /// Execute a single reasoning step
    async fn step(&mut self) -> Result<StepResult> {
        // Build options with tools
        let mut options = self.options.clone();
        options.tools = self.executor.registry().to_definitions();

        if !options.tools.is_empty() {
            options.tool_choice = Some(ToolChoice::Auto);
        }

        // Get messages for API
        let messages = self.memory.get_messages_for_api();

        // Generate response
        let response = self.model.generate(&messages, &options).await?;

        // Update state with usage
        self.state.complete_turn(&response.usage);

        // Check if model wants to use tools
        if response.has_tool_calls() {
            // Limit tool calls per step
            let tool_calls: Vec<ToolCall> = response
                .tool_calls
                .into_iter()
                .take(self.config.max_tools_per_step)
                .collect();

            // Add assistant message with tool calls
            let assistant_msg = Message::assistant(response.content.clone())
                .with_tool_calls(tool_calls.clone());
            self.memory.add(assistant_msg);

            // Execute tools
            let results = if self.config.parallel_tools {
                self.executor.execute_many(&tool_calls).await
            } else {
                let mut results = Vec::new();
                for tc in &tool_calls {
                    results.push(self.executor.execute_one(tc).await);
                }
                results
            };

            // Add tool results to memory
            if self.config.store_tool_results {
                for result in &results {
                    let content = format_tool_result(result);
                    let tool_msg = Message::tool_result(&result.tool_call_id, content);
                    self.memory.add(tool_msg);
                }
            }

            Ok(StepResult::ToolsExecuted {
                thought: response.content,
                results,
            })
        } else {
            // No tool calls - this is the final response
            let assistant_msg = Message::assistant(response.content.clone());
            self.memory.add(assistant_msg.clone());

            Ok(StepResult::Complete {
                response: assistant_msg,
            })
        }
    }

    /// Run the full ReAct loop
    async fn react_loop(&mut self) -> Result<Message> {
        let mut steps = 0;

        loop {
            steps += 1;

            // Check step limit
            if steps > self.config.max_steps {
                self.state.set_error("Maximum steps reached");
                return Err(Error::Agent(format!(
                    "Maximum steps ({}) reached without completion",
                    self.config.max_steps
                )));
            }

            // Execute a step
            match self.step().await {
                Ok(StepResult::Complete { response }) => {
                    return Ok(response);
                }
                Ok(StepResult::ToolsExecuted { thought: _, results }) => {
                    // Check if all tools failed and none are retryable
                    let all_failed = results.iter().all(|r| !r.is_success());
                    let any_retryable = results.iter().any(|r| r.response.is_retryable());

                    if all_failed && !any_retryable {
                        // All tools failed, let the model know
                        tracing::warn!("All tool executions failed in step {}", steps);
                    }

                    // Continue to next step
                    continue;
                }
                Err(e) => {
                    self.state.set_error(e.to_string());
                    return Err(e);
                }
            }
        }
    }
}

/// Result of a single reasoning step
enum StepResult {
    /// Tools were executed, continue reasoning
    ToolsExecuted {
        thought: String,
        results: Vec<ExecutionResult>,
    },
    /// Agent completed with a response
    Complete { response: Message },
}

/// Format a tool result for the model
fn format_tool_result(result: &ExecutionResult) -> String {
    if result.is_success() {
        result.response.as_string()
    } else {
        format!(
            "Error: {}",
            result
                .response
                .error
                .as_ref()
                .map(|e| e.to_string())
                .unwrap_or_else(|| "Unknown error".to_string())
        )
    }
}

#[async_trait]
impl Agent for ReactAgent {
    async fn run(&mut self, input: Message) -> Result<Message> {
        // Check if we can process
        if !self.is_ready() {
            return Err(Error::Agent(format!(
                "Agent is not ready: {:?}",
                self.state.status
            )));
        }

        // Start processing
        self.state.status = AgentStatus::Running;

        // Add input to memory
        self.memory.add(input);

        // Run the ReAct loop
        match self.react_loop().await {
            Ok(response) => {
                self.state.status = AgentStatus::Idle;
                Ok(response)
            }
            Err(e) => {
                self.state.status = AgentStatus::Error;
                Err(e)
            }
        }
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn state(&self) -> &AgentState {
        &self.state
    }

    fn state_mut(&mut self) -> &mut AgentState {
        &mut self.state
    }

    fn memory(&self) -> &dyn Memory {
        &self.memory
    }

    fn memory_mut(&mut self) -> &mut dyn Memory {
        &mut self.memory
    }

    fn reset(&mut self) {
        self.memory.clear();
        self.state.reset();
    }
}

/// Builder for creating ReAct agents
pub struct ReactAgentBuilder {
    name: String,
    model: Option<Arc<dyn Model>>,
    tools: ToolRegistry,
    system_prompt: Option<String>,
    config: ReactConfig,
    options: GenerateOptions,
}

impl ReactAgentBuilder {
    /// Create a new builder
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            model: None,
            tools: ToolRegistry::new(),
            system_prompt: None,
            config: ReactConfig::default(),
            options: GenerateOptions::default(),
        }
    }

    /// Set the model
    pub fn model(mut self, model: Arc<dyn Model>) -> Self {
        self.model = Some(model);
        self
    }

    /// Add a tool
    pub fn tool<T: crate::tool::Tool + 'static>(mut self, tool: T) -> Self {
        self.tools.register(tool);
        self
    }

    /// Set the tool registry
    pub fn tools(mut self, tools: ToolRegistry) -> Self {
        self.tools = tools;
        self
    }

    /// Set the system prompt
    pub fn system_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.system_prompt = Some(prompt.into());
        self
    }

    /// Set the configuration
    pub fn config(mut self, config: ReactConfig) -> Self {
        self.config = config;
        self
    }

    /// Set max steps
    pub fn max_steps(mut self, max: usize) -> Self {
        self.config.max_steps = max;
        self
    }

    /// Set temperature
    pub fn temperature(mut self, temp: f32) -> Self {
        self.options.temperature = Some(temp);
        self
    }

    /// Set max tokens
    pub fn max_tokens(mut self, tokens: usize) -> Self {
        self.options.max_tokens = Some(tokens);
        self
    }

    /// Build the agent
    pub fn build(self) -> Result<ReactAgent> {
        let model = self
            .model
            .ok_or_else(|| Error::Config("Model is required".to_string()))?;

        let mut agent = ReactAgent::new(self.name, model, self.tools)
            .with_config(self.config)
            .with_options(self.options);

        if let Some(prompt) = self.system_prompt {
            agent = agent.with_system_prompt(prompt);
        }

        Ok(agent)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Tests would go here, but require mocking the model
}
