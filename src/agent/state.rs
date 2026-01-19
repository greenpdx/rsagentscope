//! Agent state management

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::types::{new_id, Id, Metadata, TokenUsage};

/// Current state of an agent
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentStatus {
    /// Agent is ready for input
    Idle,
    /// Agent is processing
    Running,
    /// Agent is waiting for tool results
    WaitingForTool,
    /// Agent encountered an error
    Error,
    /// Agent has completed its task
    Completed,
}

impl Default for AgentStatus {
    fn default() -> Self {
        Self::Idle
    }
}

/// State container for an agent
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentState {
    /// Unique ID for this agent instance
    pub id: Id,

    /// Current status
    pub status: AgentStatus,

    /// Number of turns executed
    pub turn_count: usize,

    /// Maximum turns allowed (0 = unlimited)
    pub max_turns: usize,

    /// Total token usage
    pub total_usage: TokenUsage,

    /// When the agent was created
    pub created_at: DateTime<Utc>,

    /// When the agent was last active
    pub last_active: DateTime<Utc>,

    /// Custom metadata
    pub metadata: Metadata,

    /// Last error message if any
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
}

impl Default for AgentState {
    fn default() -> Self {
        let now = Utc::now();
        Self {
            id: new_id(),
            status: AgentStatus::Idle,
            turn_count: 0,
            max_turns: 0,
            total_usage: TokenUsage::default(),
            created_at: now,
            last_active: now,
            metadata: Metadata::new(),
            last_error: None,
        }
    }
}

impl AgentState {
    /// Create a new agent state
    pub fn new() -> Self {
        Self::default()
    }

    /// Create with a maximum turn limit
    pub fn with_max_turns(max_turns: usize) -> Self {
        Self {
            max_turns,
            ..Default::default()
        }
    }

    /// Check if the agent is idle
    pub fn is_idle(&self) -> bool {
        self.status == AgentStatus::Idle
    }

    /// Check if the agent is running
    pub fn is_running(&self) -> bool {
        self.status == AgentStatus::Running
    }

    /// Check if the agent has completed
    pub fn is_completed(&self) -> bool {
        self.status == AgentStatus::Completed
    }

    /// Check if the agent has an error
    pub fn has_error(&self) -> bool {
        self.status == AgentStatus::Error
    }

    /// Check if max turns reached
    pub fn max_turns_reached(&self) -> bool {
        self.max_turns > 0 && self.turn_count >= self.max_turns
    }

    /// Start a new turn
    pub fn start_turn(&mut self) {
        self.status = AgentStatus::Running;
        self.last_active = Utc::now();
    }

    /// Complete a turn
    pub fn complete_turn(&mut self, usage: &TokenUsage) {
        self.turn_count += 1;
        self.total_usage.add(usage);
        self.status = AgentStatus::Idle;
        self.last_active = Utc::now();
    }

    /// Set waiting for tool status
    pub fn wait_for_tool(&mut self) {
        self.status = AgentStatus::WaitingForTool;
        self.last_active = Utc::now();
    }

    /// Set error status
    pub fn set_error(&mut self, error: impl Into<String>) {
        self.status = AgentStatus::Error;
        self.last_error = Some(error.into());
        self.last_active = Utc::now();
    }

    /// Clear error and return to idle
    pub fn clear_error(&mut self) {
        self.status = AgentStatus::Idle;
        self.last_error = None;
    }

    /// Mark as completed
    pub fn complete(&mut self) {
        self.status = AgentStatus::Completed;
        self.last_active = Utc::now();
    }

    /// Reset the state
    pub fn reset(&mut self) {
        self.status = AgentStatus::Idle;
        self.turn_count = 0;
        self.total_usage = TokenUsage::default();
        self.last_error = None;
        self.last_active = Utc::now();
    }

    /// Get a summary of the state
    pub fn summary(&self) -> String {
        format!(
            "Agent {} | Status: {:?} | Turns: {}/{} | Tokens: {}",
            &self.id.to_string()[..8],
            self.status,
            self.turn_count,
            if self.max_turns > 0 {
                self.max_turns.to_string()
            } else {
                "∞".to_string()
            },
            self.total_usage.total_tokens
        )
    }
}
