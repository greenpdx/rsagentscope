//! Message Hub for multi-agent communication
//!
//! MsgHub provides a central communication hub where multiple agents
//! can broadcast and receive messages from each other.

use std::collections::HashMap;
use std::sync::Arc;
use tokio::sync::{broadcast, RwLock};

use crate::agent::Agent;
use crate::error::{Error, Result};
use crate::message::Message;
use crate::types::{new_id, Id};

/// A participant in the message hub
pub struct Participant {
    /// Unique ID
    pub id: Id,
    /// Participant name
    pub name: String,
    /// The agent
    agent: Arc<RwLock<Box<dyn Agent>>>,
    /// Whether this participant is active
    pub active: bool,
}

impl Participant {
    /// Create a new participant
    pub fn new(name: impl Into<String>, agent: Box<dyn Agent>) -> Self {
        Self {
            id: new_id(),
            name: name.into(),
            agent: Arc::new(RwLock::new(agent)),
            active: true,
        }
    }

    /// Get the agent
    pub async fn agent(&self) -> tokio::sync::RwLockReadGuard<'_, Box<dyn Agent>> {
        self.agent.read().await
    }

    /// Get mutable access to the agent
    pub async fn agent_mut(&self) -> tokio::sync::RwLockWriteGuard<'_, Box<dyn Agent>> {
        self.agent.write().await
    }

    /// Run the agent with input
    pub async fn run(&self, input: Message) -> Result<Message> {
        let mut agent = self.agent.write().await;
        agent.run(input).await
    }
}

impl std::fmt::Debug for Participant {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Participant")
            .field("id", &self.id)
            .field("name", &self.name)
            .field("active", &self.active)
            .finish()
    }
}

/// Message broadcast in the hub
#[derive(Debug, Clone)]
pub struct HubMessage {
    /// Source participant name (or "user" for external input)
    pub from: String,
    /// Target participant name (or "all" for broadcast)
    pub to: String,
    /// The message content
    pub message: Message,
    /// Message sequence number
    pub sequence: usize,
}

/// Message Hub for multi-agent communication
///
/// The MsgHub allows multiple agents to communicate with each other
/// through a central message routing system.
pub struct MsgHub {
    /// Hub ID
    pub id: Id,
    /// Hub name
    pub name: String,
    /// Registered participants
    participants: HashMap<String, Participant>,
    /// Message history
    history: Vec<HubMessage>,
    /// Broadcast channel for real-time message distribution
    broadcast_tx: broadcast::Sender<HubMessage>,
    /// Message sequence counter
    sequence: usize,
    /// Maximum rounds of conversation
    max_rounds: usize,
    /// Current round
    current_round: usize,
}

impl MsgHub {
    /// Create a new message hub
    pub fn new(name: impl Into<String>) -> Self {
        let (tx, _) = broadcast::channel(100);
        Self {
            id: new_id(),
            name: name.into(),
            participants: HashMap::new(),
            history: Vec::new(),
            broadcast_tx: tx,
            sequence: 0,
            max_rounds: 10,
            current_round: 0,
        }
    }

    /// Create with a maximum number of rounds
    pub fn with_max_rounds(mut self, max_rounds: usize) -> Self {
        self.max_rounds = max_rounds;
        self
    }

    /// Add a participant to the hub
    pub fn add_participant(&mut self, participant: Participant) -> &mut Self {
        self.participants.insert(participant.name.clone(), participant);
        self
    }

    /// Add an agent as a participant
    pub fn add_agent(&mut self, name: impl Into<String>, agent: Box<dyn Agent>) -> &mut Self {
        let participant = Participant::new(name, agent);
        self.add_participant(participant)
    }

    /// Remove a participant
    pub fn remove_participant(&mut self, name: &str) -> Option<Participant> {
        self.participants.remove(name)
    }

    /// Get a participant by name
    pub fn get_participant(&self, name: &str) -> Option<&Participant> {
        self.participants.get(name)
    }

    /// Get all participant names
    pub fn participant_names(&self) -> Vec<&str> {
        self.participants.keys().map(|s| s.as_str()).collect()
    }

    /// Get the number of participants
    pub fn participant_count(&self) -> usize {
        self.participants.len()
    }

    /// Subscribe to hub messages
    pub fn subscribe(&self) -> broadcast::Receiver<HubMessage> {
        self.broadcast_tx.subscribe()
    }

    /// Send a message to a specific participant
    pub async fn send_to(&mut self, to: &str, message: Message) -> Result<Message> {
        let participant = self
            .participants
            .get(to)
            .ok_or_else(|| Error::Agent(format!("Participant '{}' not found", to)))?;

        if !participant.active {
            return Err(Error::Agent(format!("Participant '{}' is not active", to)));
        }

        // Record the message
        self.sequence += 1;
        let hub_msg = HubMessage {
            from: "user".to_string(),
            to: to.to_string(),
            message: message.clone(),
            sequence: self.sequence,
        };
        self.history.push(hub_msg.clone());
        let _ = self.broadcast_tx.send(hub_msg);

        // Run the agent
        let response = participant.run(message).await?;

        // Record the response
        self.sequence += 1;
        let response_msg = HubMessage {
            from: to.to_string(),
            to: "user".to_string(),
            message: response.clone(),
            sequence: self.sequence,
        };
        self.history.push(response_msg.clone());
        let _ = self.broadcast_tx.send(response_msg);

        Ok(response)
    }

    /// Broadcast a message to all participants and collect responses
    pub async fn broadcast(&mut self, message: Message) -> Result<Vec<(String, Message)>> {
        let names: Vec<String> = self
            .participants
            .iter()
            .filter(|(_, p)| p.active)
            .map(|(name, _)| name.clone())
            .collect();

        let mut responses = Vec::new();

        for name in names {
            match self.send_to(&name, message.clone()).await {
                Ok(response) => responses.push((name, response)),
                Err(e) => {
                    tracing::warn!("Failed to send to {}: {}", name, e);
                }
            }
        }

        Ok(responses)
    }

    /// Run a conversation round where each agent responds in turn
    pub async fn run_round(&mut self, initial_message: Option<Message>) -> Result<Vec<HubMessage>> {
        if self.current_round >= self.max_rounds {
            return Err(Error::Agent("Maximum rounds reached".to_string()));
        }

        self.current_round += 1;
        let mut round_messages = Vec::new();

        // Get ordered list of active participants
        let names: Vec<String> = self
            .participants
            .iter()
            .filter(|(_, p)| p.active)
            .map(|(name, _)| name.clone())
            .collect();

        if names.is_empty() {
            return Ok(round_messages);
        }

        let has_initial = initial_message.is_some();

        // Start with initial message or use last message from history
        let mut current_message = initial_message.or_else(|| {
            self.history.last().map(|m| m.message.clone())
        });

        // Each participant responds to the current message
        for (i, name) in names.iter().enumerate() {
            let Some(ref msg) = current_message else {
                break;
            };

            // Create input message with context about who sent it
            let from = if i == 0 && has_initial {
                "user"
            } else if i > 0 {
                &names[i - 1]
            } else {
                continue;
            };

            let input = msg.clone().with_name(from);

            // Send to participant
            match self.send_to(&name, input).await {
                Ok(response) => {
                    round_messages.push(HubMessage {
                        from: name.clone(),
                        to: "all".to_string(),
                        message: response.clone(),
                        sequence: self.sequence,
                    });
                    current_message = Some(response);
                }
                Err(e) => {
                    tracing::warn!("Participant {} failed: {}", name, e);
                }
            }
        }

        Ok(round_messages)
    }

    /// Run multiple conversation rounds
    pub async fn run_conversation(
        &mut self,
        initial_message: Message,
        rounds: usize,
    ) -> Result<Vec<HubMessage>> {
        let mut all_messages = Vec::new();

        for round in 0..rounds {
            let input = if round == 0 {
                Some(initial_message.clone())
            } else {
                None
            };

            let round_messages = self.run_round(input).await?;

            if round_messages.is_empty() {
                break; // No more responses
            }

            all_messages.extend(round_messages);
        }

        Ok(all_messages)
    }

    /// Get message history
    pub fn history(&self) -> &[HubMessage] {
        &self.history
    }

    /// Clear message history
    pub fn clear_history(&mut self) {
        self.history.clear();
        self.sequence = 0;
        self.current_round = 0;
    }

    /// Reset all participants
    pub async fn reset_all(&mut self) {
        for participant in self.participants.values() {
            let mut agent = participant.agent.write().await;
            agent.reset();
        }
        self.clear_history();
    }

    /// Get a summary of the hub state
    pub fn summary(&self) -> String {
        format!(
            "MsgHub '{}': {} participants, {} messages, round {}/{}",
            self.name,
            self.participants.len(),
            self.history.len(),
            self.current_round,
            self.max_rounds
        )
    }
}

impl std::fmt::Debug for MsgHub {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MsgHub")
            .field("id", &self.id)
            .field("name", &self.name)
            .field("participants", &self.participant_names())
            .field("message_count", &self.history.len())
            .field("current_round", &self.current_round)
            .field("max_rounds", &self.max_rounds)
            .finish()
    }
}

/// Builder for creating a MsgHub
pub struct MsgHubBuilder {
    name: String,
    participants: Vec<(String, Box<dyn Agent>)>,
    max_rounds: usize,
}

impl MsgHubBuilder {
    /// Create a new builder
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            participants: Vec::new(),
            max_rounds: 10,
        }
    }

    /// Add a participant
    pub fn participant(mut self, name: impl Into<String>, agent: Box<dyn Agent>) -> Self {
        self.participants.push((name.into(), agent));
        self
    }

    /// Set maximum rounds
    pub fn max_rounds(mut self, max: usize) -> Self {
        self.max_rounds = max;
        self
    }

    /// Build the hub
    pub fn build(self) -> MsgHub {
        let mut hub = MsgHub::new(self.name).with_max_rounds(self.max_rounds);
        for (name, agent) in self.participants {
            hub.add_agent(name, agent);
        }
        hub
    }
}
