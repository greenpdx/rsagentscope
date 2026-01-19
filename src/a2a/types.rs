//! A2A Protocol Types

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::types::{new_id, Id, Metadata};

/// Error type for A2A protocol operations
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct A2AError {
    /// Error code
    pub code: String,
    /// Error message
    pub message: String,
    /// Additional details
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub details: Option<serde_json::Value>,
}

impl A2AError {
    /// Create a new error
    pub fn new(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
            details: None,
        }
    }

    /// Create with details
    pub fn with_details(mut self, details: serde_json::Value) -> Self {
        self.details = Some(details);
        self
    }

    /// Common error: Agent not found
    pub fn not_found(agent_id: &str) -> Self {
        Self::new("AGENT_NOT_FOUND", format!("Agent '{}' not found", agent_id))
    }

    /// Common error: Capability not supported
    pub fn capability_not_supported(capability: &str) -> Self {
        Self::new(
            "CAPABILITY_NOT_SUPPORTED",
            format!("Capability '{}' not supported", capability),
        )
    }

    /// Common error: Task failed
    pub fn task_failed(reason: &str) -> Self {
        Self::new("TASK_FAILED", reason)
    }
}

impl std::fmt::Display for A2AError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "[{}] {}", self.code, self.message)
    }
}

impl std::error::Error for A2AError {}

/// Agent capability description
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentCapability {
    /// Capability name
    pub name: String,
    /// Description of what this capability does
    pub description: String,
    /// Input schema (JSON Schema)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_schema: Option<serde_json::Value>,
    /// Output schema (JSON Schema)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_schema: Option<serde_json::Value>,
    /// Tags for categorization
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
}

impl AgentCapability {
    /// Create a new capability
    pub fn new(name: impl Into<String>, description: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            input_schema: None,
            output_schema: None,
            tags: Vec::new(),
        }
    }

    /// Add input schema
    pub fn with_input_schema(mut self, schema: serde_json::Value) -> Self {
        self.input_schema = Some(schema);
        self
    }

    /// Add output schema
    pub fn with_output_schema(mut self, schema: serde_json::Value) -> Self {
        self.output_schema = Some(schema);
        self
    }

    /// Add tags
    pub fn with_tags(mut self, tags: Vec<String>) -> Self {
        self.tags = tags;
        self
    }
}

/// Agent card - describes an agent's identity and capabilities
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentCard {
    /// Agent ID
    pub id: Id,
    /// Agent name
    pub name: String,
    /// Agent description
    pub description: String,
    /// Agent version
    pub version: String,
    /// Agent capabilities
    pub capabilities: Vec<AgentCapability>,
    /// Agent endpoint URL (for remote agents)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<String>,
    /// Authentication method
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auth_method: Option<String>,
    /// Additional metadata
    #[serde(default)]
    pub metadata: Metadata,
    /// When this card was created
    pub created_at: DateTime<Utc>,
    /// When this card was last updated
    pub updated_at: DateTime<Utc>,
}

impl AgentCard {
    /// Create a new agent card
    pub fn new(name: impl Into<String>, description: impl Into<String>) -> Self {
        let now = Utc::now();
        Self {
            id: new_id(),
            name: name.into(),
            description: description.into(),
            version: "1.0.0".to_string(),
            capabilities: Vec::new(),
            endpoint: None,
            auth_method: None,
            metadata: Metadata::new(),
            created_at: now,
            updated_at: now,
        }
    }

    /// Add a capability
    pub fn with_capability(mut self, capability: AgentCapability) -> Self {
        self.capabilities.push(capability);
        self.updated_at = Utc::now();
        self
    }

    /// Add multiple capabilities
    pub fn with_capabilities(mut self, capabilities: Vec<AgentCapability>) -> Self {
        self.capabilities.extend(capabilities);
        self.updated_at = Utc::now();
        self
    }

    /// Set endpoint URL
    pub fn with_endpoint(mut self, endpoint: impl Into<String>) -> Self {
        self.endpoint = Some(endpoint.into());
        self.updated_at = Utc::now();
        self
    }

    /// Set version
    pub fn with_version(mut self, version: impl Into<String>) -> Self {
        self.version = version.into();
        self.updated_at = Utc::now();
        self
    }

    /// Check if the agent has a specific capability
    pub fn has_capability(&self, name: &str) -> bool {
        self.capabilities.iter().any(|c| c.name == name)
    }

    /// Get a capability by name
    pub fn get_capability(&self, name: &str) -> Option<&AgentCapability> {
        self.capabilities.iter().find(|c| c.name == name)
    }
}

/// Status of a task
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskStatus {
    /// Task is pending
    Pending,
    /// Task is running
    Running,
    /// Task completed successfully
    Completed,
    /// Task failed
    Failed,
    /// Task was cancelled
    Cancelled,
}

impl Default for TaskStatus {
    fn default() -> Self {
        Self::Pending
    }
}

/// A task request sent to an agent
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskRequest {
    /// Task ID
    pub id: Id,
    /// Capability to invoke
    pub capability: String,
    /// Input data
    pub input: serde_json::Value,
    /// Requesting agent ID
    pub from_agent: Option<Id>,
    /// Priority (higher = more urgent)
    #[serde(default)]
    pub priority: i32,
    /// Timeout in seconds
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_secs: Option<u64>,
    /// Additional context
    #[serde(default)]
    pub context: Metadata,
    /// When this request was created
    pub created_at: DateTime<Utc>,
}

impl TaskRequest {
    /// Create a new task request
    pub fn new(capability: impl Into<String>, input: serde_json::Value) -> Self {
        Self {
            id: new_id(),
            capability: capability.into(),
            input,
            from_agent: None,
            priority: 0,
            timeout_secs: None,
            context: Metadata::new(),
            created_at: Utc::now(),
        }
    }

    /// Set the requesting agent
    pub fn from_agent(mut self, agent_id: Id) -> Self {
        self.from_agent = Some(agent_id);
        self
    }

    /// Set priority
    pub fn with_priority(mut self, priority: i32) -> Self {
        self.priority = priority;
        self
    }

    /// Set timeout
    pub fn with_timeout(mut self, timeout_secs: u64) -> Self {
        self.timeout_secs = Some(timeout_secs);
        self
    }

    /// Add context
    pub fn with_context(mut self, key: impl Into<String>, value: impl Serialize) -> Self {
        self.context.insert(key, value);
        self
    }
}

/// A task response from an agent
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskResponse {
    /// Request ID this responds to
    pub request_id: Id,
    /// Task status
    pub status: TaskStatus,
    /// Output data (if successful)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<serde_json::Value>,
    /// Error (if failed)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<A2AError>,
    /// Agent that processed this
    pub processed_by: Id,
    /// Processing duration in milliseconds
    #[serde(default)]
    pub duration_ms: u64,
    /// When this response was created
    pub created_at: DateTime<Utc>,
}

impl TaskResponse {
    /// Create a successful response
    pub fn success(request_id: Id, processed_by: Id, output: serde_json::Value) -> Self {
        Self {
            request_id,
            status: TaskStatus::Completed,
            output: Some(output),
            error: None,
            processed_by,
            duration_ms: 0,
            created_at: Utc::now(),
        }
    }

    /// Create a failed response
    pub fn failure(request_id: Id, processed_by: Id, error: A2AError) -> Self {
        Self {
            request_id,
            status: TaskStatus::Failed,
            output: None,
            error: Some(error),
            processed_by,
            duration_ms: 0,
            created_at: Utc::now(),
        }
    }

    /// Set duration
    pub fn with_duration(mut self, duration_ms: u64) -> Self {
        self.duration_ms = duration_ms;
        self
    }

    /// Check if successful
    pub fn is_success(&self) -> bool {
        self.status == TaskStatus::Completed
    }
}

/// Message type for A2A communication
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum A2AMessage {
    /// Agent discovery request
    Discover {
        /// Optional filter by capability
        capability_filter: Option<String>,
    },
    /// Agent discovery response
    DiscoverResponse {
        /// List of available agents
        agents: Vec<AgentCard>,
    },
    /// Task request
    Task(TaskRequest),
    /// Task response
    TaskResult(TaskResponse),
    /// Agent card update notification
    CardUpdate(AgentCard),
    /// Ping for health check
    Ping {
        timestamp: DateTime<Utc>,
    },
    /// Pong response
    Pong {
        timestamp: DateTime<Utc>,
        original_timestamp: DateTime<Utc>,
    },
    /// Error message
    Error(A2AError),
}

impl A2AMessage {
    /// Create a discover message
    pub fn discover(capability_filter: Option<String>) -> Self {
        Self::Discover { capability_filter }
    }

    /// Create a task request message
    pub fn task(request: TaskRequest) -> Self {
        Self::Task(request)
    }

    /// Create a task result message
    pub fn task_result(response: TaskResponse) -> Self {
        Self::TaskResult(response)
    }

    /// Create a ping message
    pub fn ping() -> Self {
        Self::Ping {
            timestamp: Utc::now(),
        }
    }

    /// Create a pong message
    pub fn pong(original_timestamp: DateTime<Utc>) -> Self {
        Self::Pong {
            timestamp: Utc::now(),
            original_timestamp,
        }
    }

    /// Create an error message
    pub fn error(error: A2AError) -> Self {
        Self::Error(error)
    }
}
