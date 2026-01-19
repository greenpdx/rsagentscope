//! MCP (Model Context Protocol) support
//!
//! This module provides:
//! - MCP protocol types (JSON-RPC, tools, resources, prompts)
//! - MCP client for connecting to MCP servers
//! - Tool wrapper to use MCP tools as rsagentscope tools
//!
//! ## Example
//!
//! ```rust,ignore
//! use rsagentscope::mcp::McpClient;
//!
//! let mut client = McpClient::new("rsagentscope", "0.1.0");
//!
//! // Connect to an MCP server
//! client.connect_stdio(
//!     "filesystem",
//!     "npx",
//!     vec!["-y", "@modelcontextprotocol/server-filesystem", "/tmp"],
//!     None
//! ).await?;
//!
//! // List available tools
//! for (server, tool) in client.list_tools() {
//!     println!("{}: {}", server, tool.name);
//! }
//!
//! // Call a tool
//! let result = client.call_tool(
//!     "filesystem",
//!     "read_file",
//!     [("path".to_string(), json!("/tmp/test.txt"))].into()
//! ).await?;
//! ```

mod client;
mod types;

pub use client::{McpClient, McpToolWrapper};
pub use types::*;
