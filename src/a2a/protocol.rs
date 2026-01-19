//! A2A Protocol Implementation

use async_trait::async_trait;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::RwLock;

use crate::a2a::types::*;
use crate::agent::Agent;
use crate::error::{Error, Result};
use crate::message::Message;
use crate::types::Id;

/// Trait for agents that support the A2A protocol
#[async_trait]
pub trait A2AAgent: Agent {
    /// Get the agent's card
    fn card(&self) -> &AgentCard;

    /// Handle a task request
    async fn handle_task(&mut self, request: TaskRequest) -> TaskResponse;

    /// Handle discovery (default implementation)
    fn handle_discover(&self, _capability_filter: Option<&str>) -> Vec<AgentCard> {
        vec![self.card().clone()]
    }
}

/// A2A Server - manages multiple agents and routes requests
pub struct A2AServer {
    /// Server ID
    pub id: Id,
    /// Registered agents
    agents: HashMap<Id, Arc<RwLock<Box<dyn A2AAgent>>>>,
    /// Agent cards index
    cards: HashMap<Id, AgentCard>,
    /// Capability to agent mapping
    capability_index: HashMap<String, Vec<Id>>,
}

impl A2AServer {
    /// Create a new A2A server
    pub fn new() -> Self {
        Self {
            id: crate::types::new_id(),
            agents: HashMap::new(),
            cards: HashMap::new(),
            capability_index: HashMap::new(),
        }
    }

    /// Register an agent
    pub fn register(&mut self, agent: Box<dyn A2AAgent>) {
        let card = agent.card().clone();
        let agent_id = card.id;

        // Index capabilities
        for capability in &card.capabilities {
            self.capability_index
                .entry(capability.name.clone())
                .or_default()
                .push(agent_id);
        }

        self.cards.insert(agent_id, card);
        self.agents.insert(agent_id, Arc::new(RwLock::new(agent)));
    }

    /// Unregister an agent
    pub fn unregister(&mut self, agent_id: &Id) -> Option<Arc<RwLock<Box<dyn A2AAgent>>>> {
        if let Some(card) = self.cards.remove(agent_id) {
            // Remove from capability index
            for capability in &card.capabilities {
                if let Some(agents) = self.capability_index.get_mut(&capability.name) {
                    agents.retain(|id| id != agent_id);
                }
            }
        }
        self.agents.remove(agent_id)
    }

    /// Discover agents
    pub fn discover(&self, capability_filter: Option<&str>) -> Vec<AgentCard> {
        if let Some(filter) = capability_filter {
            // Return agents with the specified capability
            self.capability_index
                .get(filter)
                .map(|ids| {
                    ids.iter()
                        .filter_map(|id| self.cards.get(id).cloned())
                        .collect()
                })
                .unwrap_or_default()
        } else {
            // Return all agents
            self.cards.values().cloned().collect()
        }
    }

    /// Get an agent by ID
    pub fn get_agent(&self, agent_id: &Id) -> Option<&Arc<RwLock<Box<dyn A2AAgent>>>> {
        self.agents.get(agent_id)
    }

    /// Get an agent's card
    pub fn get_card(&self, agent_id: &Id) -> Option<&AgentCard> {
        self.cards.get(agent_id)
    }

    /// Find agents by capability
    pub fn find_by_capability(&self, capability: &str) -> Vec<&AgentCard> {
        self.capability_index
            .get(capability)
            .map(|ids| {
                ids.iter()
                    .filter_map(|id| self.cards.get(id))
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Route a task to an appropriate agent
    pub async fn route_task(&self, request: TaskRequest) -> Result<TaskResponse> {
        // Find an agent with the required capability
        let agent_ids = self
            .capability_index
            .get(&request.capability)
            .ok_or_else(|| {
                Error::Agent(format!(
                    "No agent found with capability '{}'",
                    request.capability
                ))
            })?;

        if agent_ids.is_empty() {
            return Err(Error::Agent(format!(
                "No agent available for capability '{}'",
                request.capability
            )));
        }

        // Use first available agent (could implement load balancing here)
        let agent_id = agent_ids[0];
        let agent = self
            .agents
            .get(&agent_id)
            .ok_or_else(|| Error::Agent("Agent not found".to_string()))?;

        let start = Instant::now();
        let mut agent_guard = agent.write().await;
        let mut response = agent_guard.handle_task(request).await;
        response.duration_ms = start.elapsed().as_millis() as u64;

        Ok(response)
    }

    /// Handle an A2A message
    pub async fn handle_message(&self, message: A2AMessage) -> A2AMessage {
        match message {
            A2AMessage::Discover { capability_filter } => {
                let agents = self.discover(capability_filter.as_deref());
                A2AMessage::DiscoverResponse { agents }
            }
            A2AMessage::Task(request) => match self.route_task(request).await {
                Ok(response) => A2AMessage::TaskResult(response),
                Err(e) => A2AMessage::Error(A2AError::new("TASK_ROUTING_FAILED", e.to_string())),
            },
            A2AMessage::Ping { timestamp } => A2AMessage::pong(timestamp),
            other => A2AMessage::Error(A2AError::new(
                "UNEXPECTED_MESSAGE",
                format!("Unexpected message type: {:?}", std::mem::discriminant(&other)),
            )),
        }
    }

    /// Get number of registered agents
    pub fn agent_count(&self) -> usize {
        self.agents.len()
    }

    /// Get all agent IDs
    pub fn agent_ids(&self) -> Vec<Id> {
        self.agents.keys().copied().collect()
    }
}

impl Default for A2AServer {
    fn default() -> Self {
        Self::new()
    }
}

/// A2A Client - sends requests to agents
pub struct A2AClient {
    /// Client ID
    pub id: Id,
    /// Client's agent card
    pub card: AgentCard,
    /// Known remote agents
    known_agents: HashMap<Id, AgentCard>,
}

impl A2AClient {
    /// Create a new client
    pub fn new(name: impl Into<String>, description: impl Into<String>) -> Self {
        Self {
            id: crate::types::new_id(),
            card: AgentCard::new(name, description),
            known_agents: HashMap::new(),
        }
    }

    /// Add a capability to this client
    pub fn with_capability(mut self, capability: AgentCapability) -> Self {
        self.card = self.card.with_capability(capability);
        self
    }

    /// Register a known agent
    pub fn register_agent(&mut self, card: AgentCard) {
        self.known_agents.insert(card.id, card);
    }

    /// Get a known agent by ID
    pub fn get_agent(&self, agent_id: &Id) -> Option<&AgentCard> {
        self.known_agents.get(agent_id)
    }

    /// Find a known agent by capability
    pub fn find_agent_by_capability(&self, capability: &str) -> Option<&AgentCard> {
        self.known_agents
            .values()
            .find(|card| card.has_capability(capability))
    }

    /// Create a task request
    pub fn create_task(&self, capability: &str, input: serde_json::Value) -> TaskRequest {
        TaskRequest::new(capability, input).from_agent(self.id)
    }

    /// Send a task to a local server
    pub async fn send_task(
        &self,
        server: &A2AServer,
        request: TaskRequest,
    ) -> Result<TaskResponse> {
        server.route_task(request).await
    }
}

/// Wrapper to make any Agent implement A2AAgent
pub struct A2AAgentWrapper {
    /// The wrapped agent
    agent: Box<dyn Agent>,
    /// Agent card
    card: AgentCard,
}

impl A2AAgentWrapper {
    /// Create a new wrapper
    pub fn new(agent: Box<dyn Agent>, card: AgentCard) -> Self {
        Self { agent, card }
    }

    /// Create with auto-generated card
    pub fn wrap(agent: Box<dyn Agent>, name: impl Into<String>, description: impl Into<String>) -> Self {
        let card = AgentCard::new(name, description)
            .with_capability(AgentCapability::new("chat", "General chat capability"));
        Self { agent, card }
    }
}

#[async_trait]
impl Agent for A2AAgentWrapper {
    async fn run(&mut self, input: Message) -> Result<Message> {
        self.agent.run(input).await
    }

    fn name(&self) -> &str {
        &self.card.name
    }

    fn state(&self) -> &crate::agent::AgentState {
        self.agent.state()
    }

    fn state_mut(&mut self) -> &mut crate::agent::AgentState {
        self.agent.state_mut()
    }

    fn memory(&self) -> &dyn crate::memory::Memory {
        self.agent.memory()
    }

    fn memory_mut(&mut self) -> &mut dyn crate::memory::Memory {
        self.agent.memory_mut()
    }

    fn reset(&mut self) {
        self.agent.reset()
    }
}

#[async_trait]
impl A2AAgent for A2AAgentWrapper {
    fn card(&self) -> &AgentCard {
        &self.card
    }

    async fn handle_task(&mut self, request: TaskRequest) -> TaskResponse {
        let start = Instant::now();

        // Extract input as a message
        let input_text = request
            .input
            .as_str()
            .map(|s| s.to_string())
            .unwrap_or_else(|| request.input.to_string());

        let input = Message::user(input_text);

        // Run the agent
        match self.agent.run(input).await {
            Ok(response) => TaskResponse::success(
                request.id,
                self.card.id,
                serde_json::json!({
                    "content": response.text(),
                    "role": response.role.to_string()
                }),
            )
            .with_duration(start.elapsed().as_millis() as u64),
            Err(e) => TaskResponse::failure(
                request.id,
                self.card.id,
                A2AError::task_failed(&e.to_string()),
            )
            .with_duration(start.elapsed().as_millis() as u64),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Tests would require mock agents
}
