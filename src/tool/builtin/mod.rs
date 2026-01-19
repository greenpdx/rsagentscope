//! Built-in tools for common operations

mod calculator;
mod clock;
mod file_reader;
mod http_fetch;
mod json_parser;

pub use calculator::Calculator;
pub use clock::Clock;
pub use file_reader::FileReader;
pub use http_fetch::HttpFetch;
pub use json_parser::JsonParser;

use crate::tool::ToolRegistry;

/// Create a registry with all built-in tools
pub fn all_builtin_tools() -> ToolRegistry {
    let mut registry = ToolRegistry::new();
    registry
        .register(Calculator)
        .register(Clock)
        .register(JsonParser);
    // FileReader and HttpFetch require configuration, so not included by default
    registry
}

/// Create a registry with safe built-in tools (no I/O)
pub fn safe_builtin_tools() -> ToolRegistry {
    let mut registry = ToolRegistry::new();
    registry
        .register(Calculator)
        .register(Clock)
        .register(JsonParser);
    registry
}
