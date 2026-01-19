//! Base agent implementation

use async_trait::async_trait;
use std::sync::Arc;

use crate::agent::state::AgentState;
use crate::agent::traits::Agent;
use crate::error::{Error, Result};
use crate::memory::{Memory, WorkingMemory};
use crate::message::Message;
use crate::model::{GenerateOptions, Model};

/// A basic agent that wraps a model with memory
pub struct BaseAgent {
    /// Agent name
    name: String,

    /// The underlying model
    model: Arc<dyn Model>,

    /// Agent's memory
    memory: WorkingMemory,

    /// Agent state
    state: AgentState,

    /// Default generation options
    default_options: GenerateOptions,
}

impl BaseAgent {
    /// Create a new base agent
    pub fn new(name: impl Into<String>, model: Arc<dyn Model>) -> Self {
        Self {
            name: name.into(),
            model,
            memory: WorkingMemory::new(),
            state: AgentState::new(),
            default_options: GenerateOptions::default(),
        }
    }

    /// Create with a system prompt
    pub fn with_system_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.memory.set_system_prompt(prompt);
        self
    }

    /// Set default generation options
    pub fn with_options(mut self, options: GenerateOptions) -> Self {
        self.default_options = options;
        self
    }

    /// Set maximum turns
    pub fn with_max_turns(mut self, max_turns: usize) -> Self {
        self.state = AgentState::with_max_turns(max_turns);
        self
    }

    /// Set maximum messages in memory
    pub fn with_max_messages(mut self, max_messages: usize) -> Self {
        self.memory = WorkingMemory::with_max_messages(max_messages);
        self
    }

    /// Get the underlying model
    pub fn model(&self) -> &dyn Model {
        self.model.as_ref()
    }

    /// Generate a response using the model
    async fn generate_response(&mut self, options: &GenerateOptions) -> Result<Message> {
        let messages = self.memory.get_messages_for_api();

        let response = self.model.generate(&messages, options).await?;

        // Update state with usage
        self.state.complete_turn(&response.usage);

        // Create assistant message
        let mut msg = Message::assistant(response.content.clone());
        if !response.tool_calls.is_empty() {
            msg = msg.with_tool_calls(response.tool_calls);
        }

        Ok(msg)
    }
}

#[async_trait]
impl Agent for BaseAgent {
    async fn run(&mut self, input: Message) -> Result<Message> {
        // Check if we can process
        if !self.is_ready() {
            return Err(Error::Agent(format!(
                "Agent is not ready: {:?}",
                self.state.status
            )));
        }

        // Check max turns
        if self.state.max_turns_reached() {
            return Err(Error::Agent("Maximum turns reached".to_string()));
        }

        // Start turn
        self.state.start_turn();

        // Add input to memory
        self.memory.add(input);

        // Generate response
        match self.generate_response(&self.default_options.clone()).await {
            Ok(response) => {
                // Add response to memory
                self.memory.add(response.clone());
                Ok(response)
            }
            Err(e) => {
                self.state.set_error(e.to_string());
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

/// Builder for creating agents
pub struct AgentBuilder {
    name: String,
    model: Option<Arc<dyn Model>>,
    system_prompt: Option<String>,
    max_turns: Option<usize>,
    max_messages: Option<usize>,
    options: GenerateOptions,
}

impl AgentBuilder {
    /// Create a new agent builder
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            model: None,
            system_prompt: None,
            max_turns: None,
            max_messages: None,
            options: GenerateOptions::default(),
        }
    }

    /// Set the model
    pub fn model(mut self, model: Arc<dyn Model>) -> Self {
        self.model = Some(model);
        self
    }

    /// Set the system prompt
    pub fn system_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.system_prompt = Some(prompt.into());
        self
    }

    /// Set maximum turns
    pub fn max_turns(mut self, max: usize) -> Self {
        self.max_turns = Some(max);
        self
    }

    /// Set maximum messages
    pub fn max_messages(mut self, max: usize) -> Self {
        self.max_messages = Some(max);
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
    pub fn build(self) -> Result<BaseAgent> {
        let model = self
            .model
            .ok_or_else(|| Error::Config("Model is required".to_string()))?;

        let mut agent = BaseAgent::new(self.name, model).with_options(self.options);

        if let Some(prompt) = self.system_prompt {
            agent = agent.with_system_prompt(prompt);
        }

        if let Some(max) = self.max_turns {
            agent = agent.with_max_turns(max);
        }

        if let Some(max) = self.max_messages {
            agent = agent.with_max_messages(max);
        }

        Ok(agent)
    }
}
