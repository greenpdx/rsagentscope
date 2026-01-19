//! RSAgentScope - Example Usage
//!
//! This example demonstrates the RSAgentScope framework including:
//! - Basic agents
//! - Tool-using ReAct agents
//! - Multi-agent pipelines
//! - A2A protocol
//! - Long-term memory
//! - RAG (Retrieval Augmented Generation)
//!
//! Set the OPENAI_API_KEY environment variable to run with a real model.

use rsagentscope::a2a::{AgentCapability, AgentCard, TaskRequest};
use rsagentscope::agent::{Agent, AgentExt, BaseAgent, ReactAgentBuilder};
use rsagentscope::config::Config;
use rsagentscope::error::Result;
use rsagentscope::model::OpenAIModel;
use rsagentscope::tool::builtin::{Calculator, Clock, JsonParser};
use rsagentscope::tool::ToolRegistry;
use std::sync::Arc;

#[tokio::main]
async fn main() -> Result<()> {
    // Initialize logging
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::from_default_env()
                .add_directive("rsagentscope=info".parse().unwrap()),
        )
        .init();

    println!("RSAgentScope v{}", env!("CARGO_PKG_VERSION"));
    println!("================================\n");

    // Try to load config from environment
    let config = Config::from_env()?;

    // Check if we have a model configured
    if let Ok(model_config) = config.get_default_model() {
        println!(
            "Using model: {} ({:?})\n",
            model_config.model_name, model_config.provider
        );

        // Create the model
        let model = Arc::new(OpenAIModel::from_config(model_config)?);

        // Demo 1: Simple BaseAgent
        demo_base_agent(model.clone()).await?;

        // Demo 2: ReAct Agent with Tools
        demo_react_agent(model.clone()).await?;

        // Note: Multi-agent demos require multiple agents with real models
        // which can be expensive, so we skip them in live mode
        println!("\n--- Skipping multi-agent demos in live mode (cost savings) ---");
        println!("Run without API key to see multi-agent demo structure.\n");
    } else {
        println!("No API key configured. Running in demo mode.\n");
        demo_without_api().await?;
    }

    Ok(())
}

/// Demo 1: Simple BaseAgent
async fn demo_base_agent(model: Arc<OpenAIModel>) -> Result<()> {
    println!("--- Demo 1: Base Agent ---\n");

    let mut agent = BaseAgent::new("simple-assistant", model)
        .with_system_prompt("You are a helpful assistant. Be concise.");

    let response = agent.chat("What is the capital of France?").await?;
    println!("Q: What is the capital of France?");
    println!("A: {}\n", response);

    Ok(())
}

/// Demo 2: ReAct Agent with Tools
async fn demo_react_agent(model: Arc<OpenAIModel>) -> Result<()> {
    println!("--- Demo 2: ReAct Agent with Tools ---\n");

    let mut agent = ReactAgentBuilder::new("calculator-agent")
        .model(model)
        .tool(Calculator)
        .tool(Clock)
        .tool(JsonParser)
        .system_prompt(
            "You are a helpful assistant with access to tools. \
             Use tools when they would help answer the user's question accurately.",
        )
        .max_steps(5)
        .build()?;

    println!("Available tools: {:?}", agent.tools().names());

    // Test calculation
    let response = agent.chat("What is 15% of 230?").await?;
    println!("Q: What is 15% of 230?");
    println!("A: {}\n", response);

    // Show agent state
    println!("Agent state: {}\n", agent.state().summary());

    Ok(())
}

/// Demo without an actual API connection
async fn demo_without_api() -> Result<()> {

    // Demo: Tool System
    demo_tools().await?;

    // Demo: Pipeline Structure
    demo_pipeline_structure();

    // Demo: A2A Protocol
    demo_a2a_protocol();

    // Demo: Memory
    demo_memory();

    // Demo: Long-term Memory
    demo_long_term_memory().await?;

    // Demo: RAG
    demo_rag().await?;

    println!("\n================================");
    println!("Set OPENAI_API_KEY to test with a real model.");

    Ok(())
}

/// Demo: Tool System
async fn demo_tools() -> Result<()> {
    println!("--- Tool System Demo ---\n");

    let mut registry = ToolRegistry::new();
    registry.register(Calculator);
    registry.register(Clock);
    registry.register(JsonParser);

    println!("Registered tools:");
    for name in registry.names() {
        let tool = registry.get(name).unwrap();
        println!("  - {}: {}", tool.name(), tool.description());
    }

    // Test calculator
    println!("\n--- Calculator Tool Test ---");
    let calc_result = registry
        .execute(
            "calculator",
            serde_json::json!({
                "operation": "multiply",
                "a": 15,
                "b": 23
            }),
        )
        .await?;
    println!("15 × 23 = {}", calc_result.as_string());

    // Test clock
    println!("\n--- Clock Tool Test ---");
    let time_result = registry
        .execute(
            "clock",
            serde_json::json!({
                "format": "human"
            }),
        )
        .await?;
    println!("Current time: {}", time_result.as_string());

    Ok(())
}

/// Demo: Pipeline Structure (structure only, no execution)
fn demo_pipeline_structure() {
    println!("\n--- Pipeline Structure Demo ---\n");

    println!("RSAgentScope supports various pipeline patterns:\n");

    println!("1. Sequential Pipeline:");
    println!("   Input -> Agent A -> Agent B -> Agent C -> Output");
    println!("   ```rust");
    println!("   let pipeline = Sequential::new(\"review\")");
    println!("       .then(\"writer\", writer_agent)");
    println!("       .then(\"reviewer\", reviewer_agent);");
    println!("   ```\n");

    println!("2. Parallel Pipeline:");
    println!("   Input -> [Agent A, Agent B, Agent C] -> Combined Output");
    println!("   ```rust");
    println!("   let pipeline = Parallel::new(\"multi-perspective\")");
    println!("       .add(\"optimist\", optimist_agent)");
    println!("       .add(\"pessimist\", pessimist_agent)");
    println!("       .with_combiner(Combiner::Named);");
    println!("   ```\n");

    println!("3. Conditional Pipeline:");
    println!("   Input -> [condition] -> Agent A or Agent B");
    println!("   ```rust");
    println!("   let pipeline = IfElse::new(\"router\",");
    println!("       |msg| msg.text().contains(\"math\"),");
    println!("       math_agent");
    println!("   ).otherwise(general_agent);");
    println!("   ```\n");

    println!("4. MsgHub (Multi-Agent Chat):");
    println!("   Agents communicate in rounds, each seeing previous messages");
    println!("   ```rust");
    println!("   let mut hub = MsgHub::new(\"debate\")");
    println!("       .with_max_rounds(5);");
    println!("   hub.add_agent(\"pro\", pro_agent);");
    println!("   hub.add_agent(\"con\", con_agent);");
    println!("   let messages = hub.run_conversation(topic, 3).await?;");
    println!("   ```");
}

/// Demo: A2A Protocol
fn demo_a2a_protocol() {
    println!("\n--- A2A Protocol Demo ---\n");

    // Create agent cards
    let card1 = AgentCard::new("math-expert", "An agent specializing in mathematical calculations")
        .with_capability(AgentCapability::new(
            "calculate",
            "Perform mathematical calculations",
        ))
        .with_capability(AgentCapability::new(
            "solve_equation",
            "Solve mathematical equations",
        ));

    let card2 = AgentCard::new("writer", "An agent specializing in writing and editing")
        .with_capability(AgentCapability::new(
            "write",
            "Write content on various topics",
        ))
        .with_capability(AgentCapability::new(
            "edit",
            "Edit and improve existing text",
        ));

    println!("Agent Cards:");
    println!("  {} (ID: {})", card1.name, &card1.id.to_string()[..8]);
    println!("    Capabilities: {:?}", card1.capabilities.iter().map(|c| &c.name).collect::<Vec<_>>());
    println!("  {} (ID: {})", card2.name, &card2.id.to_string()[..8]);
    println!("    Capabilities: {:?}", card2.capabilities.iter().map(|c| &c.name).collect::<Vec<_>>());

    // Create task request
    let request = TaskRequest::new(
        "calculate",
        serde_json::json!({"operation": "add", "a": 10, "b": 20}),
    );

    println!("\nTask Request:");
    println!("  ID: {}", &request.id.to_string()[..8]);
    println!("  Capability: {}", request.capability);
    println!("  Input: {}", request.input);

    println!("\nA2A Protocol enables:");
    println!("  - Agent discovery by capability");
    println!("  - Task delegation between agents");
    println!("  - Structured request/response");
    println!("  - Agent health monitoring (ping/pong)");
}

/// Demo: Memory System
fn demo_memory() {
    use rsagentscope::memory::WorkingMemory;

    println!("\n--- Memory System Demo ---\n");

    let mut memory = WorkingMemory::new();
    memory.set_system_prompt("You are a helpful assistant.");

    memory.add_user("Hello!");
    memory.add_assistant("Hi there! How can I help you today?");
    memory.add_user("What's the weather like?");

    println!("Memory contents:");
    for (i, msg) in memory.get_all_messages().iter().enumerate() {
        println!("  [{}] {}: {}", i, msg.role, msg.text());
    }

    println!("\n{}", memory.summarize());
}

/// Demo: Long-term Memory
async fn demo_long_term_memory() -> Result<()> {
    use rsagentscope::memory::{InMemoryStore, LongTermMemory};
    use rsagentscope::message::Message;
    use rsagentscope::types::new_id;

    println!("\n--- Long-term Memory Demo ---\n");

    // Create a long-term memory store
    let store = Box::new(InMemoryStore::new());
    let agent_id = new_id();
    let mut memory = LongTermMemory::new(store, agent_id);

    // Start a session
    let session_id = memory.new_session();
    println!("Started session: {}", &session_id.to_string()[..8]);

    // Store some messages
    memory.store_message(Message::user("What is Rust?")).await?;
    memory.store_message(Message::assistant(
        "Rust is a systems programming language focused on safety and performance.",
    )).await?;
    memory.store_message(Message::user("What about memory safety?")).await?;

    // Retrieve recent messages
    let recent = memory.get_recent(5).await?;
    println!("\nRecent memories ({}):", recent.len());
    for record in &recent {
        println!("  - {}: {}", record.message.role, record.message.text());
    }

    // Get stats
    let stats = memory.stats().await?;
    println!("\nStorage stats:");
    println!("  Total records: {}", stats.total_records);
    println!("  Unique agents: {}", stats.unique_agents);
    println!("  Unique sessions: {}", stats.unique_sessions);

    Ok(())
}

/// Demo: RAG (Retrieval Augmented Generation)
async fn demo_rag() -> Result<()> {
    use rsagentscope::rag::{
        ChunkingConfig, Document, InMemoryVectorStore, MockEmbedder, Retriever,
    };
    use std::sync::Arc;

    println!("\n--- RAG Demo ---\n");

    // Create embedder and vector store
    let embedder = Arc::new(MockEmbedder::new(128));
    let store = Arc::new(InMemoryVectorStore::new(embedder.clone()));

    // Create retriever with custom chunking
    let retriever = Retriever::new(store, embedder)
        .with_chunking_config(ChunkingConfig::new(200).with_overlap(50));

    // Ingest some documents
    let docs = vec![
        Document::new(
            "Rust is a multi-paradigm, general-purpose programming language that emphasizes \
             performance, type safety, and concurrency. It enforces memory safety without \
             a garbage collector.",
        )
        .with_title("Rust Overview")
        .with_source("rust-lang.org"),
        Document::new(
            "Python is a high-level, general-purpose programming language. Its design philosophy \
             emphasizes code readability with the use of significant indentation. Python is \
             dynamically typed and garbage-collected.",
        )
        .with_title("Python Overview")
        .with_source("python.org"),
        Document::new(
            "Cargo is Rust's build system and package manager. It handles downloading dependencies, \
             compiling packages, making distributable packages, and uploading them to crates.io.",
        )
        .with_title("Cargo")
        .with_source("doc.rust-lang.org/cargo"),
    ];

    let chunk_ids = retriever.ingest_batch(docs).await?;
    println!("Ingested {} chunks", chunk_ids.len());

    // Search for relevant context
    let query = "What is Rust's memory model?";
    let context = retriever.retrieve(query, 2).await?;

    println!("\nQuery: \"{}\"\n", query);
    println!("Retrieved {} relevant chunks:", context.len());
    for (i, result) in context.chunks.iter().enumerate() {
        println!(
            "  [{}] Score: {:.3} - {}",
            i + 1,
            result.score,
            result.chunk.metadata.title.as_deref().unwrap_or("Untitled")
        );
        let preview: String = result.chunk.content.chars().take(80).collect();
        println!("      \"{}...\"", preview);
    }

    println!("\nRAG enables:");
    println!("  - Document ingestion with automatic chunking");
    println!("  - Semantic search using embeddings");
    println!("  - Context retrieval for LLM augmentation");
    println!("  - Multiple chunking strategies (fixed, recursive, sentence)");

    Ok(())
}
