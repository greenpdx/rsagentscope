//! # RSAgentScope
//!
//! A flexible multi-agent LLM framework in Rust.
//!
//! This is a Rust port of the AgentScope framework, providing:
//! - Model-agnostic LLM integration
//! - ReAct agent pattern with tool use
//! - Memory systems (working and long-term)
//! - Tool execution framework
//! - Multi-agent orchestration with pipelines
//! - A2A (Agent-to-Agent) protocol support
//! - MCP (Model Context Protocol) client
//! - RAG (Retrieval Augmented Generation)
//! - OpenTelemetry tracing support
//! - Multiple model providers (OpenAI, Anthropic, Ollama)
//!
//! ## Quick Start - Simple Chat
//!
//! ```rust,ignore
//! use rsagentscope::prelude::*;
//! use std::sync::Arc;
//!
//! #[tokio::main]
//! async fn main() -> Result<()> {
//!     let model = Arc::new(OpenAIModel::new("your-api-key", "gpt-4o"));
//!
//!     let mut agent = BaseAgent::new("assistant", model)
//!         .with_system_prompt("You are a helpful assistant.");
//!
//!     let response = agent.chat("Hello!").await?;
//!     println!("{}", response);
//!
//!     Ok(())
//! }
//! ```
//!
//! ## ReAct Agent with Tools
//!
//! ```rust,ignore
//! use rsagentscope::prelude::*;
//! use rsagentscope::tool::builtin::{Calculator, Clock};
//! use std::sync::Arc;
//!
//! #[tokio::main]
//! async fn main() -> Result<()> {
//!     let model = Arc::new(OpenAIModel::new("your-api-key", "gpt-4o"));
//!
//!     let mut agent = ReactAgentBuilder::new("calculator-agent")
//!         .model(model)
//!         .tool(Calculator)
//!         .tool(Clock)
//!         .system_prompt("You are a helpful assistant with access to tools.")
//!         .build()?;
//!
//!     let response = agent.chat("What is 15% of 230?").await?;
//!     println!("{}", response);
//!
//!     Ok(())
//! }
//! ```
//!
//! ## Multi-Agent Pipeline
//!
//! ```rust,ignore
//! use rsagentscope::prelude::*;
//! use rsagentscope::pipeline::{Sequential, MsgHub};
//!
//! // Create a sequential pipeline
//! let pipeline = Sequential::new("review-pipeline")
//!     .then("writer", writer_agent)
//!     .then("reviewer", reviewer_agent)
//!     .then("editor", editor_agent);
//!
//! let result = pipeline.execute(Message::user("Write about Rust")).await?;
//! ```

pub mod a2a;
pub mod agent;
pub mod config;
pub mod error;
pub mod mcp;
pub mod memory;
pub mod message;
pub mod model;
pub mod pipeline;
pub mod rag;
pub mod telemetry;
pub mod tool;
pub mod types;

pub use config::Config;
pub use error::{Error, Result};
pub use message::{Message, Role};
pub use model::{Model, ModelResponse};

/// Re-export commonly used types
pub mod prelude {
    // Agent types
    pub use crate::agent::{
        Agent, AgentExt, AgentState, AgentStatus, BaseAgent, ReactAgent, ReactAgentBuilder,
        ReactConfig,
    };

    // Config types
    pub use crate::config::{Config, ModelConfig, ModelProvider};

    // Error types
    pub use crate::error::{Error, Result};

    // Memory types
    pub use crate::memory::{Memory, WorkingMemory};

    // Message types
    pub use crate::message::{Message, Role, ToolCall};

    // Model types
    pub use crate::model::{
        AnthropicModel, GenerateOptions, Model, ModelExt, ModelFactory, ModelResponse,
        OllamaModel, OpenAIModel,
    };

    // Tool types
    pub use crate::tool::{
        ExecutionResult, Tool, ToolError, ToolExecutor, ToolRegistry, ToolResponse,
    };

    // Pipeline types
    pub use crate::pipeline::{
        Branch, Combiner, ForEach, IfElse, Loop, MsgHub, MsgHubBuilder, Parallel, Pipeline,
        PipelineOperator, Sequential,
    };

    // A2A types
    pub use crate::a2a::{
        A2AAgent, A2AClient, A2AError, A2AMessage, A2AServer, AgentCapability, AgentCard,
        TaskRequest, TaskResponse, TaskStatus,
    };

    // MCP types
    pub use crate::mcp::{McpClient, McpToolWrapper};

    // RAG types
    pub use crate::rag::{
        Document, DocumentChunk, Embedder, InMemoryVectorStore, MockEmbedder, OpenAIEmbedder,
        Retriever, RetrieverBuilder, SearchQuery, SearchResult, VectorStore,
    };

    // Long-term memory
    pub use crate::memory::{
        InMemoryStore, LongTermMemory, LongTermStorage, MemoryQuery, MemoryRecord,
    };

    // Common types
    pub use crate::types::{Content, Metadata, StopReason, TokenUsage};
}
