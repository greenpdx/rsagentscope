# RSAgentScope

A flexible multi-agent LLM framework written in Rust. This is a Rust port of the [AgentScope](https://github.com/modelscope/agentscope) framework, designed for easy Rust integration while maintaining AgentScope's core philosophy.

## Features

- **Model-agnostic LLM integration** - Support for OpenAI, Anthropic, and Ollama
- **ReAct agent pattern** - Reasoning + Acting with tool use
- **Memory systems** - Working memory and long-term persistent storage with semantic search
- **Tool execution framework** - Built-in tools and custom tool support
- **Multi-agent orchestration** - Sequential, parallel, and conditional pipelines
- **A2A protocol** - Agent-to-agent communication
- **MCP client** - Model Context Protocol for tool integration
- **RAG** - Retrieval Augmented Generation with vector stores and embeddings
- **OpenTelemetry tracing** - Observability support
- **Multiple storage backends** - In-memory and SQLite

## Installation

Add to your `Cargo.toml`:

```toml
[dependencies]
rsagentscope = "0.1.0"
```

### Feature Flags

```toml
# Enable SQLite storage backend
rsagentscope = { version = "0.1.0", features = ["sqlite"] }

# Enable OpenTelemetry tracing
rsagentscope = { version = "0.1.0", features = ["telemetry"] }

# Enable all features
rsagentscope = { version = "0.1.0", features = ["full"] }
```

## Quick Start

### Environment Setup

Set your API keys via environment variables or a `.env` file:

```bash
# OpenAI
export OPENAI_API_KEY="your-key"
export OPENAI_MODEL="gpt-4"  # optional

# Anthropic
export ANTHROPIC_API_KEY="your-key"
export ANTHROPIC_MODEL="claude-sonnet-4-20250514"  # optional
```

### Basic Agent

```rust
use rsagentscope::{
    agent::BaseAgent,
    model::ModelFactory,
    config::{Config, ModelProvider},
};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // Create a model
    let config = Config::from_env()?;
    let model = ModelFactory::create(&config.model)?;

    // Create an agent
    let mut agent = BaseAgent::new(
        "assistant",
        model,
        Some("You are a helpful assistant.".to_string()),
    );

    // Chat with the agent
    let response = agent.reply("Hello, who are you?").await?;
    println!("{}", response.content);

    Ok(())
}
```

### ReAct Agent with Tools

```rust
use rsagentscope::{
    agent::ReactAgent,
    model::ModelFactory,
    tool::{ToolRegistry, builtin::{Calculator, Clock}},
    config::Config,
};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let config = Config::from_env()?;
    let model = ModelFactory::create(&config.model)?;

    // Register tools
    let mut registry = ToolRegistry::new();
    registry.register(Calculator::new());
    registry.register(Clock::new());

    // Create a ReAct agent
    let mut agent = ReactAgent::new(
        "calculator",
        model,
        registry,
        Some("You are a helpful assistant that can perform calculations.".to_string()),
    );

    let response = agent.reply("What is 42 * 17?").await?;
    println!("{}", response.content);

    Ok(())
}
```

### Multi-Agent Pipeline

```rust
use rsagentscope::{
    agent::BaseAgent,
    pipeline::{Sequential, MsgHub},
    model::ModelFactory,
    config::Config,
};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let config = Config::from_env()?;

    // Create multiple agents
    let researcher = BaseAgent::new(
        "researcher",
        ModelFactory::create(&config.model)?,
        Some("You are a research assistant.".to_string()),
    );

    let writer = BaseAgent::new(
        "writer",
        ModelFactory::create(&config.model)?,
        Some("You are a technical writer.".to_string()),
    );

    // Create a sequential pipeline
    let pipeline = Sequential::new(vec![
        Box::new(researcher),
        Box::new(writer),
    ]);

    // Run the pipeline
    let hub = MsgHub::new();
    let result = pipeline.run(&hub, "Research and write about Rust async").await?;

    Ok(())
}
```

## Architecture

```
rsagentscope/
├── src/
│   ├── agent/          # Agent implementations (BaseAgent, ReactAgent)
│   ├── model/          # LLM providers (OpenAI, Anthropic, Ollama)
│   ├── memory/         # Memory systems (working, long-term, storage)
│   ├── tool/           # Tool framework and built-in tools
│   ├── pipeline/       # Multi-agent orchestration
│   ├── message/        # Message types and roles
│   ├── rag/            # RAG components (chunking, embedding, retrieval)
│   ├── a2a/            # Agent-to-Agent protocol
│   ├── mcp/            # Model Context Protocol client
│   ├── telemetry/      # OpenTelemetry integration
│   ├── config.rs       # Configuration management
│   ├── error.rs        # Error types
│   └── types.rs        # Common types
```

## Built-in Tools

| Tool | Description |
|------|-------------|
| `Calculator` | Mathematical operations |
| `Clock` | Date and time operations |
| `FileReader` | File system operations |
| `HttpFetch` | HTTP requests |
| `JsonParser` | JSON manipulation |

## Creating Custom Tools

```rust
use rsagentscope::tool::{Tool, ToolResult};
use async_trait::async_trait;
use serde_json::{json, Value};

struct MyTool;

#[async_trait]
impl Tool for MyTool {
    fn name(&self) -> &str {
        "my_tool"
    }

    fn description(&self) -> &str {
        "Description of what my tool does"
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "input": {
                    "type": "string",
                    "description": "The input parameter"
                }
            },
            "required": ["input"]
        })
    }

    async fn execute(&self, params: Value) -> ToolResult {
        let input = params["input"].as_str().unwrap_or("");
        Ok(json!({ "result": format!("Processed: {}", input) }))
    }
}
```

## Configuration

### Model Configuration

```rust
use rsagentscope::config::{ModelConfig, ModelProvider};

let config = ModelConfig {
    provider: ModelProvider::OpenAI,
    model: "gpt-4".to_string(),
    api_key: Some("your-key".to_string()),
    base_url: None,
    temperature: Some(0.7),
    max_tokens: Some(4096),
    ..Default::default()
};
```

### Memory Configuration

```rust
use rsagentscope::config::MemoryConfig;

let memory_config = MemoryConfig {
    max_messages: Some(100),
    max_tokens: Some(8000),
    ..Default::default()
};
```

## RAG (Retrieval Augmented Generation)

```rust
use rsagentscope::rag::{
    Document, Retriever, InMemoryVectorStore,
    embedding::OpenAIEmbedder,
    chunking::RecursiveTextChunker,
};

// Create embedder and store
let embedder = OpenAIEmbedder::new(api_key);
let store = InMemoryVectorStore::new();

// Create retriever
let mut retriever = Retriever::new(embedder, store);

// Add documents
let doc = Document::new("content", "Title", "source");
retriever.add_document(doc, &RecursiveTextChunker::default()).await?;

// Search
let results = retriever.search("query", 5).await?;
```

## License

Apache License 2.0
