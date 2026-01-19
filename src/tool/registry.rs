//! Tool registry for managing available tools

use std::collections::HashMap;
use std::sync::Arc;

use crate::model::ToolDefinition;
use crate::tool::traits::{Tool, ToolError, ToolResult};
use serde_json::Value;

/// Registry for managing tools available to agents
#[derive(Default)]
pub struct ToolRegistry {
    /// Registered tools by name
    tools: HashMap<String, Arc<dyn Tool>>,
    /// Tool categories/tags
    tags: HashMap<String, Vec<String>>,
}

impl ToolRegistry {
    /// Create a new empty registry
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a tool
    pub fn register<T: Tool + 'static>(&mut self, tool: T) -> &mut Self {
        let name = tool.name().to_string();
        let tags = tool.tags().iter().map(|s| s.to_string()).collect::<Vec<_>>();

        // Index by tags
        for tag in &tags {
            self.tags
                .entry(tag.clone())
                .or_default()
                .push(name.clone());
        }

        self.tools.insert(name, Arc::new(tool));
        self
    }

    /// Register a tool wrapped in Arc
    pub fn register_arc(&mut self, tool: Arc<dyn Tool>) -> &mut Self {
        let name = tool.name().to_string();
        let tags = tool.tags().iter().map(|s| s.to_string()).collect::<Vec<_>>();

        for tag in &tags {
            self.tags
                .entry(tag.clone())
                .or_default()
                .push(name.clone());
        }

        self.tools.insert(name, tool);
        self
    }

    /// Unregister a tool by name
    pub fn unregister(&mut self, name: &str) -> Option<Arc<dyn Tool>> {
        if let Some(tool) = self.tools.remove(name) {
            // Remove from tag index
            for names in self.tags.values_mut() {
                names.retain(|n| n != name);
            }
            Some(tool)
        } else {
            None
        }
    }

    /// Get a tool by name
    pub fn get(&self, name: &str) -> Option<&Arc<dyn Tool>> {
        self.tools.get(name)
    }

    /// Check if a tool exists
    pub fn contains(&self, name: &str) -> bool {
        self.tools.contains_key(name)
    }

    /// Get all tool names
    pub fn names(&self) -> Vec<&str> {
        self.tools.keys().map(|s| s.as_str()).collect()
    }

    /// Get tools by tag
    pub fn get_by_tag(&self, tag: &str) -> Vec<&Arc<dyn Tool>> {
        self.tags
            .get(tag)
            .map(|names| {
                names
                    .iter()
                    .filter_map(|name| self.tools.get(name))
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Get all registered tools
    pub fn all(&self) -> Vec<&Arc<dyn Tool>> {
        self.tools.values().collect()
    }

    /// Get the number of registered tools
    pub fn len(&self) -> usize {
        self.tools.len()
    }

    /// Check if the registry is empty
    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }

    /// Convert all tools to definitions for the model API
    pub fn to_definitions(&self) -> Vec<ToolDefinition> {
        self.tools.values().map(|t| t.to_definition()).collect()
    }

    /// Execute a tool by name
    pub async fn execute(&self, name: &str, params: Value) -> ToolResult {
        let tool = self
            .tools
            .get(name)
            .ok_or_else(|| ToolError::new(format!("Tool '{}' not found", name)))?;

        // Validate parameters
        tool.validate(&params)?;

        // Execute
        tool.execute(params).await
    }

    /// Merge another registry into this one
    pub fn merge(&mut self, other: ToolRegistry) {
        for (name, tool) in other.tools {
            self.tools.insert(name.clone(), tool);
        }
        for (tag, names) in other.tags {
            self.tags.entry(tag).or_default().extend(names);
        }
    }

    /// Create a subset registry with only specified tools
    pub fn subset(&self, names: &[&str]) -> ToolRegistry {
        let mut subset = ToolRegistry::new();
        for name in names {
            if let Some(tool) = self.tools.get(*name) {
                subset.tools.insert(name.to_string(), tool.clone());
            }
        }
        subset
    }

    /// Clear all tools
    pub fn clear(&mut self) {
        self.tools.clear();
        self.tags.clear();
    }
}

impl std::fmt::Debug for ToolRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ToolRegistry")
            .field("tools", &self.tools.keys().collect::<Vec<_>>())
            .field("tags", &self.tags)
            .finish()
    }
}

impl Clone for ToolRegistry {
    fn clone(&self) -> Self {
        Self {
            tools: self.tools.clone(),
            tags: self.tags.clone(),
        }
    }
}

/// Builder for creating a tool registry
pub struct ToolRegistryBuilder {
    registry: ToolRegistry,
}

impl ToolRegistryBuilder {
    /// Create a new builder
    pub fn new() -> Self {
        Self {
            registry: ToolRegistry::new(),
        }
    }

    /// Add a tool
    pub fn tool<T: Tool + 'static>(mut self, tool: T) -> Self {
        self.registry.register(tool);
        self
    }

    /// Add multiple tools
    pub fn tools<T: Tool + 'static>(mut self, tools: impl IntoIterator<Item = T>) -> Self {
        for tool in tools {
            self.registry.register(tool);
        }
        self
    }

    /// Build the registry
    pub fn build(self) -> ToolRegistry {
        self.registry
    }
}

impl Default for ToolRegistryBuilder {
    fn default() -> Self {
        Self::new()
    }
}
