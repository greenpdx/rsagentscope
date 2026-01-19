//! RAG (Retrieval Augmented Generation) support
//!
//! This module provides:
//! - Document types and metadata
//! - Document chunking strategies
//! - Embedding generation (OpenAI, mock)
//! - Vector store abstraction
//! - High-level retriever interface
//!
//! ## Example
//!
//! ```rust,ignore
//! use rsagentscope::rag::{Retriever, Document, InMemoryVectorStore, OpenAIEmbedder};
//! use std::sync::Arc;
//!
//! // Create embedder and store
//! let embedder = Arc::new(OpenAIEmbedder::new("your-api-key"));
//! let store = Arc::new(InMemoryVectorStore::new(embedder.clone()));
//!
//! // Create retriever
//! let retriever = Retriever::new(store, embedder);
//!
//! // Ingest documents
//! let doc = Document::new("Rust is a systems programming language...")
//!     .with_title("Rust Overview")
//!     .with_source("https://rust-lang.org");
//!
//! retriever.ingest(doc).await?;
//!
//! // Retrieve relevant context
//! let context = retriever.retrieve("What is Rust?", 5).await?;
//! println!("{}", context.format_context());
//! ```

mod chunking;
mod embedding;
mod retriever;
mod store;
mod types;

pub use chunking::{Chunker, ChunkingConfig, FixedSizeChunker, RecursiveTextChunker, SentenceChunker};
pub use embedding::{Embedder, MockEmbedder, OpenAIEmbedder};
pub use retriever::{Retriever, RetrieverBuilder};
pub use store::{InMemoryVectorStore, VectorStore};
pub use types::{
    Document, DocumentChunk, DocumentMetadata, DocumentType, RetrievalContext, SearchQuery,
    SearchResult,
};
