//! Span helpers for tracing agent operations

use tracing::{info_span, Span};

/// Create a span for agent operations
pub struct AgentSpan;

impl AgentSpan {
    /// Create a span for agent.run
    pub fn run(agent_name: &str) -> Span {
        info_span!(
            "agent.run",
            agent.name = agent_name,
            otel.kind = "internal"
        )
    }

    /// Create a span for agent.chat
    pub fn chat(agent_name: &str) -> Span {
        info_span!(
            "agent.chat",
            agent.name = agent_name,
            otel.kind = "internal"
        )
    }

    /// Create a span for agent step (ReAct loop iteration)
    pub fn step(agent_name: &str, step_number: usize) -> Span {
        info_span!(
            "agent.step",
            agent.name = agent_name,
            step.number = step_number,
            otel.kind = "internal"
        )
    }

    /// Create a span for pipeline execution
    pub fn pipeline(pipeline_name: &str) -> Span {
        info_span!(
            "pipeline.execute",
            pipeline.name = pipeline_name,
            otel.kind = "internal"
        )
    }
}

/// Create a span for model operations
pub struct ModelSpan;

impl ModelSpan {
    /// Create a span for model.generate
    pub fn generate(model_name: &str) -> Span {
        info_span!(
            "model.generate",
            model.name = model_name,
            otel.kind = "client"
        )
    }

    /// Create a span for model.generate_stream
    pub fn generate_stream(model_name: &str) -> Span {
        info_span!(
            "model.generate_stream",
            model.name = model_name,
            otel.kind = "client"
        )
    }

    /// Create a span for embedding generation
    pub fn embed(model_name: &str) -> Span {
        info_span!(
            "model.embed",
            model.name = model_name,
            otel.kind = "client"
        )
    }
}

/// Create a span for tool operations
pub struct ToolSpan;

impl ToolSpan {
    /// Create a span for tool.execute
    pub fn execute(tool_name: &str) -> Span {
        info_span!(
            "tool.execute",
            tool.name = tool_name,
            otel.kind = "internal"
        )
    }

    /// Create a span for parallel tool execution
    pub fn execute_many(count: usize) -> Span {
        info_span!(
            "tool.execute_many",
            tool.count = count,
            otel.kind = "internal"
        )
    }
}

/// Macro to instrument an async function with a span
#[macro_export]
macro_rules! instrument_agent {
    ($agent_name:expr, $body:expr) => {{
        use tracing::Instrument;
        let span = $crate::telemetry::AgentSpan::run($agent_name);
        async move { $body }.instrument(span).await
    }};
}

/// Macro to instrument a model call
#[macro_export]
macro_rules! instrument_model {
    ($model_name:expr, $body:expr) => {{
        use tracing::Instrument;
        let span = $crate::telemetry::ModelSpan::generate($model_name);
        async move { $body }.instrument(span).await
    }};
}

/// Macro to instrument a tool execution
#[macro_export]
macro_rules! instrument_tool {
    ($tool_name:expr, $body:expr) => {{
        use tracing::Instrument;
        let span = $crate::telemetry::ToolSpan::execute($tool_name);
        async move { $body }.instrument(span).await
    }};
}
