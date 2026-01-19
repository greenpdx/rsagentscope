//! Telemetry and tracing support
//!
//! This module provides OpenTelemetry integration for distributed tracing
//! and metrics collection across agent operations.
//!
//! ## Features
//!
//! - Distributed tracing with span propagation
//! - Metrics for model calls, tool executions, agent steps
//! - OTLP exporter support (Jaeger, Zipkin, etc.)
//!
//! ## Example
//!
//! ```rust,ignore
//! use rsagentscope::telemetry::{TelemetryConfig, init_telemetry};
//!
//! // Initialize telemetry with OTLP exporter
//! let config = TelemetryConfig::new("rsagentscope")
//!     .with_otlp_endpoint("http://localhost:4317");
//!
//! let _guard = init_telemetry(config)?;
//!
//! // Now all agent operations will be traced
//! ```

#[cfg(feature = "telemetry")]
mod otel;
mod spans;

#[cfg(feature = "telemetry")]
pub use otel::{init_telemetry, shutdown_telemetry, TelemetryConfig, TelemetryGuard};
pub use spans::{AgentSpan, ModelSpan, ToolSpan};

use std::collections::HashMap;

/// Span attributes for agent operations
#[derive(Debug, Clone, Default)]
pub struct SpanAttributes {
    /// Key-value pairs
    pub attributes: HashMap<String, SpanValue>,
}

impl SpanAttributes {
    /// Create new empty attributes
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a string attribute
    pub fn string(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.attributes
            .insert(key.into(), SpanValue::String(value.into()));
        self
    }

    /// Add an integer attribute
    pub fn int(mut self, key: impl Into<String>, value: i64) -> Self {
        self.attributes.insert(key.into(), SpanValue::Int(value));
        self
    }

    /// Add a float attribute
    pub fn float(mut self, key: impl Into<String>, value: f64) -> Self {
        self.attributes.insert(key.into(), SpanValue::Float(value));
        self
    }

    /// Add a boolean attribute
    pub fn bool(mut self, key: impl Into<String>, value: bool) -> Self {
        self.attributes.insert(key.into(), SpanValue::Bool(value));
        self
    }
}

/// Span attribute value
#[derive(Debug, Clone)]
pub enum SpanValue {
    String(String),
    Int(i64),
    Float(f64),
    Bool(bool),
}

/// Event to record in a span
#[derive(Debug, Clone)]
pub struct SpanEvent {
    /// Event name
    pub name: String,
    /// Event attributes
    pub attributes: SpanAttributes,
}

impl SpanEvent {
    /// Create a new event
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            attributes: SpanAttributes::new(),
        }
    }

    /// Add attributes
    pub fn with_attributes(mut self, attributes: SpanAttributes) -> Self {
        self.attributes = attributes;
        self
    }
}

/// Metrics for tracking agent performance
#[derive(Debug, Clone, Default)]
pub struct AgentMetrics {
    /// Total model calls
    pub model_calls: u64,
    /// Total tokens used (input)
    pub input_tokens: u64,
    /// Total tokens used (output)
    pub output_tokens: u64,
    /// Total tool executions
    pub tool_executions: u64,
    /// Total errors
    pub errors: u64,
    /// Average latency in milliseconds
    pub avg_latency_ms: f64,
}

impl AgentMetrics {
    /// Create new metrics
    pub fn new() -> Self {
        Self::default()
    }

    /// Record a model call
    pub fn record_model_call(&mut self, input_tokens: u64, output_tokens: u64, latency_ms: f64) {
        self.model_calls += 1;
        self.input_tokens += input_tokens;
        self.output_tokens += output_tokens;

        // Update running average
        let total = self.avg_latency_ms * (self.model_calls - 1) as f64 + latency_ms;
        self.avg_latency_ms = total / self.model_calls as f64;
    }

    /// Record a tool execution
    pub fn record_tool_execution(&mut self) {
        self.tool_executions += 1;
    }

    /// Record an error
    pub fn record_error(&mut self) {
        self.errors += 1;
    }

    /// Get total tokens
    pub fn total_tokens(&self) -> u64 {
        self.input_tokens + self.output_tokens
    }
}
