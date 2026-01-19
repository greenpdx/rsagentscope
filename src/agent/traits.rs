//! Agent trait definitions

use async_trait::async_trait;

use crate::agent::state::AgentState;
use crate::error::Result;
use crate::memory::Memory;
use crate::message::Message;

/// Core trait for all agents
#[async_trait]
pub trait Agent: Send + Sync {
    /// Run the agent with input and return a response
    async fn run(&mut self, input: Message) -> Result<Message>;

    /// Get the agent's name
    fn name(&self) -> &str;

    /// Get the agent's current state
    fn state(&self) -> &AgentState;

    /// Get mutable access to the agent's state
    fn state_mut(&mut self) -> &mut AgentState;

    /// Get read access to the agent's memory
    fn memory(&self) -> &dyn Memory;

    /// Get mutable access to the agent's memory
    fn memory_mut(&mut self) -> &mut dyn Memory;

    /// Reset the agent to its initial state
    fn reset(&mut self);

    /// Check if the agent is ready to process input
    fn is_ready(&self) -> bool {
        self.state().is_idle()
    }
}

/// Extension trait for convenient agent operations
#[async_trait]
pub trait AgentExt: Agent {
    /// Simple text input/output
    async fn chat(&mut self, input: &str) -> Result<String> {
        let msg = Message::user(input);
        let response = self.run(msg).await?;
        Ok(response.text())
    }

    /// Run multiple turns with a list of inputs
    async fn run_conversation(&mut self, inputs: &[&str]) -> Result<Vec<Message>> {
        let mut responses = Vec::with_capacity(inputs.len());
        for input in inputs {
            let response = self.run(Message::user(*input)).await?;
            responses.push(response);
        }
        Ok(responses)
    }
}

// Blanket implementation
impl<T: Agent> AgentExt for T {}
