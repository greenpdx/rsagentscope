//! Agent-to-Agent (A2A) Protocol Implementation
//!
//! This module implements a protocol for agents to communicate with each other
//! in a standardized way, inspired by the A2A protocol.
//!
//! The protocol supports:
//! - Agent discovery and capability advertisement
//! - Task delegation between agents
//! - Structured message passing
//! - State synchronization

mod protocol;
mod types;

pub use protocol::{A2AAgent, A2AClient, A2AServer};
pub use types::{
    AgentCard, AgentCapability, TaskRequest, TaskResponse, TaskStatus, A2AMessage, A2AError,
};
