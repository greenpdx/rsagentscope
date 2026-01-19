//! Tool system for agent function calling
//!
//! This module provides:
//! - `Tool` trait for implementing custom tools
//! - `ToolRegistry` for managing available tools
//! - `ToolExecutor` for parallel tool execution
//! - Built-in tools for common operations

pub mod builtin;
mod executor;
mod registry;
mod traits;

pub use builtin::{Calculator, Clock, FileReader, HttpFetch, JsonParser};
pub use executor::{ExecutionResult, ToolExecutor};
pub use registry::ToolRegistry;
pub use traits::{Tool, ToolError, ToolResponse, ToolResult};
