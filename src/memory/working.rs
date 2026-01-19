//! Working memory implementation (short-term, in-context memory)

use crate::error::Result;
use crate::memory::traits::Memory;
use crate::message::Message;
use crate::model::Model;

/// Working memory for maintaining conversation context
///
/// This is the primary memory used during agent execution.
/// It holds messages within the context window and can
/// optionally truncate based on token limits.
#[derive(Debug, Clone, Default)]
pub struct WorkingMemory {
    /// Messages stored in memory
    messages: Vec<Message>,

    /// Maximum number of messages to retain
    max_messages: Option<usize>,

    /// Maximum tokens (requires a model for counting)
    /// Used by `truncate_to_tokens` method
    #[allow(dead_code)]
    max_tokens: Option<usize>,

    /// System prompt (always retained)
    system_prompt: Option<Message>,
}

impl WorkingMemory {
    /// Create a new working memory
    pub fn new() -> Self {
        Self::default()
    }

    /// Create with a maximum message limit
    pub fn with_max_messages(max_messages: usize) -> Self {
        Self {
            max_messages: Some(max_messages),
            ..Default::default()
        }
    }

    /// Create with a maximum token limit
    pub fn with_max_tokens(max_tokens: usize) -> Self {
        Self {
            max_tokens: Some(max_tokens),
            ..Default::default()
        }
    }

    /// Set the system prompt
    pub fn set_system_prompt(&mut self, prompt: impl Into<String>) {
        self.system_prompt = Some(Message::system(prompt.into()));
    }

    /// Get the system prompt
    pub fn system_prompt(&self) -> Option<&Message> {
        self.system_prompt.as_ref()
    }

    /// Add a user message
    pub fn add_user(&mut self, content: impl Into<String>) {
        self.add(Message::user(content.into()));
    }

    /// Add an assistant message
    pub fn add_assistant(&mut self, content: impl Into<String>) {
        self.add(Message::assistant(content.into()));
    }

    /// Enforce message limits
    fn enforce_limits(&mut self) {
        if let Some(max) = self.max_messages {
            while self.messages.len() > max {
                // Find first non-system message to remove
                if let Some(idx) = self.messages.iter().position(|m| !m.is_system()) {
                    self.messages.remove(idx);
                } else {
                    break;
                }
            }
        }
    }

    /// Truncate memory to fit within token limit using a model
    pub fn truncate_to_tokens(&mut self, model: &dyn Model, max_tokens: usize) -> Result<()> {
        while !self.messages.is_empty() {
            let total_tokens = model.count_message_tokens(&self.messages)?;
            if total_tokens <= max_tokens {
                break;
            }

            // Remove oldest non-system message
            if let Some(idx) = self.messages.iter().position(|m| !m.is_system()) {
                self.messages.remove(idx);
            } else {
                break;
            }
        }
        Ok(())
    }

    /// Get all messages including system prompt
    pub fn get_all_messages(&self) -> Vec<Message> {
        let mut all = Vec::with_capacity(self.messages.len() + 1);
        if let Some(ref sys) = self.system_prompt {
            all.push(sys.clone());
        }
        all.extend(self.messages.iter().cloned());
        all
    }

    /// Get messages for API call (system prompt first, then conversation)
    pub fn get_messages_for_api(&self) -> Vec<Message> {
        self.get_all_messages()
    }

    /// Create a summary of the conversation
    pub fn summarize(&self) -> String {
        let user_count = self.messages.iter().filter(|m| m.is_user()).count();
        let assistant_count = self.messages.iter().filter(|m| m.is_assistant()).count();
        let tool_count = self.messages.iter().filter(|m| m.is_tool()).count();

        format!(
            "Working memory: {} messages ({} user, {} assistant, {} tool)",
            self.messages.len(),
            user_count,
            assistant_count,
            tool_count
        )
    }
}

impl Memory for WorkingMemory {
    fn add(&mut self, message: Message) {
        // Handle system messages specially
        if message.is_system() {
            self.system_prompt = Some(message);
            return;
        }

        self.messages.push(message);
        self.enforce_limits();
    }

    fn get_messages(&self) -> &[Message] {
        &self.messages
    }

    fn get_messages_mut(&mut self) -> &mut Vec<Message> {
        &mut self.messages
    }

    fn clear(&mut self) {
        self.messages.clear();
        // Note: system prompt is preserved
    }

    fn len(&self) -> usize {
        self.messages.len()
    }

    fn remove_oldest(&mut self) -> Option<Message> {
        if self.messages.is_empty() {
            return None;
        }

        // Find first non-system message
        if let Some(idx) = self.messages.iter().position(|m| !m.is_system()) {
            Some(self.messages.remove(idx))
        } else {
            None
        }
    }

    fn from_json(&mut self, json: &str) -> Result<()> {
        let messages: Vec<Message> = serde_json::from_str(json)?;
        self.messages = messages;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_basic_memory() {
        let mut memory = WorkingMemory::new();

        memory.add_user("Hello");
        memory.add_assistant("Hi there!");

        assert_eq!(memory.len(), 2);
    }

    #[test]
    fn test_max_messages() {
        let mut memory = WorkingMemory::with_max_messages(2);

        memory.add_user("First");
        memory.add_assistant("Response 1");
        memory.add_user("Second");

        assert_eq!(memory.len(), 2);
        assert!(memory.get_messages()[0].text().contains("Response 1"));
    }

    #[test]
    fn test_system_prompt() {
        let mut memory = WorkingMemory::new();
        memory.set_system_prompt("You are a helpful assistant.");

        memory.add_user("Hello");

        let all = memory.get_all_messages();
        assert_eq!(all.len(), 2);
        assert!(all[0].is_system());
    }
}
