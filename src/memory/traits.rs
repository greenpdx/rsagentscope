//! Memory trait definitions

use crate::error::Result;
use crate::message::Message;

/// Trait for memory implementations
pub trait Memory: Send + Sync {
    /// Add a message to memory
    fn add(&mut self, message: Message);

    /// Get all messages in memory
    fn get_messages(&self) -> &[Message];

    /// Get messages as a mutable slice
    fn get_messages_mut(&mut self) -> &mut Vec<Message>;

    /// Clear all messages
    fn clear(&mut self);

    /// Get the number of messages
    fn len(&self) -> usize;

    /// Check if memory is empty
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Get the last N messages
    fn get_last(&self, n: usize) -> &[Message] {
        let messages = self.get_messages();
        let start = messages.len().saturating_sub(n);
        &messages[start..]
    }

    /// Remove the oldest message
    fn remove_oldest(&mut self) -> Option<Message>;

    /// Get system messages
    fn get_system_messages(&self) -> Vec<&Message> {
        self.get_messages()
            .iter()
            .filter(|m| m.is_system())
            .collect()
    }

    /// Get conversation messages (non-system)
    fn get_conversation_messages(&self) -> Vec<&Message> {
        self.get_messages()
            .iter()
            .filter(|m| !m.is_system())
            .collect()
    }

    /// Export memory to JSON
    fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self.get_messages())?)
    }

    /// Import memory from JSON
    fn from_json(&mut self, json: &str) -> Result<()>;
}
