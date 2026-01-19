//! RAG (Retrieval Augmented Generation) types
//!
//! Core types for document processing and retrieval.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use crate::types::Id;

/// A document to be processed and stored
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Document {
    /// Unique document ID
    pub id: Id,
    /// Document content
    pub content: String,
    /// Document metadata
    pub metadata: DocumentMetadata,
}

impl Document {
    /// Create a new document
    pub fn new(content: impl Into<String>) -> Self {
        Self {
            id: crate::types::new_id(),
            content: content.into(),
            metadata: DocumentMetadata::default(),
        }
    }

    /// Add title
    pub fn with_title(mut self, title: impl Into<String>) -> Self {
        self.metadata.title = Some(title.into());
        self
    }

    /// Add source
    pub fn with_source(mut self, source: impl Into<String>) -> Self {
        self.metadata.source = Some(source.into());
        self
    }

    /// Add custom metadata
    pub fn with_metadata(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.metadata.custom.insert(key.into(), value.into());
        self
    }

    /// Set document type
    pub fn with_doc_type(mut self, doc_type: DocumentType) -> Self {
        self.metadata.doc_type = doc_type;
        self
    }

    /// Get content length
    pub fn len(&self) -> usize {
        self.content.len()
    }

    /// Check if empty
    pub fn is_empty(&self) -> bool {
        self.content.is_empty()
    }
}

/// Document metadata
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DocumentMetadata {
    /// Document title
    pub title: Option<String>,
    /// Source URL or path
    pub source: Option<String>,
    /// Document type
    pub doc_type: DocumentType,
    /// Custom metadata
    pub custom: HashMap<String, String>,
}

/// Document type
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum DocumentType {
    #[default]
    Text,
    Markdown,
    Html,
    Code,
    Pdf,
    Json,
}

/// A chunk of a document
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DocumentChunk {
    /// Chunk ID
    pub id: Id,
    /// Parent document ID
    pub document_id: Id,
    /// Chunk content
    pub content: String,
    /// Chunk index within the document
    pub index: usize,
    /// Start character position in original document
    pub start_pos: usize,
    /// End character position in original document
    pub end_pos: usize,
    /// Optional embedding vector
    pub embedding: Option<Vec<f32>>,
    /// Inherited metadata from document
    pub metadata: DocumentMetadata,
}

impl DocumentChunk {
    /// Create a new chunk
    pub fn new(
        document_id: Id,
        content: impl Into<String>,
        index: usize,
        start_pos: usize,
        end_pos: usize,
    ) -> Self {
        Self {
            id: crate::types::new_id(),
            document_id,
            content: content.into(),
            index,
            start_pos,
            end_pos,
            embedding: None,
            metadata: DocumentMetadata::default(),
        }
    }

    /// Set embedding
    pub fn with_embedding(mut self, embedding: Vec<f32>) -> Self {
        self.embedding = Some(embedding);
        self
    }

    /// Set metadata
    pub fn with_metadata(mut self, metadata: DocumentMetadata) -> Self {
        self.metadata = metadata;
        self
    }

    /// Get content length
    pub fn len(&self) -> usize {
        self.content.len()
    }

    /// Check if empty
    pub fn is_empty(&self) -> bool {
        self.content.is_empty()
    }
}

/// Search result from vector store
#[derive(Debug, Clone)]
pub struct SearchResult {
    /// The matching chunk
    pub chunk: DocumentChunk,
    /// Similarity score (0.0 - 1.0)
    pub score: f32,
}

impl SearchResult {
    /// Create a new search result
    pub fn new(chunk: DocumentChunk, score: f32) -> Self {
        Self { chunk, score }
    }
}

/// Query for searching the vector store
#[derive(Debug, Clone)]
pub struct SearchQuery {
    /// Query text
    pub text: String,
    /// Query embedding (optional, will be computed if not provided)
    pub embedding: Option<Vec<f32>>,
    /// Maximum number of results
    pub top_k: usize,
    /// Minimum similarity threshold
    pub threshold: Option<f32>,
    /// Filter by document IDs
    pub document_ids: Option<Vec<Id>>,
    /// Filter by metadata
    pub metadata_filter: Option<HashMap<String, String>>,
}

impl SearchQuery {
    /// Create a new search query
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            embedding: None,
            top_k: 5,
            threshold: None,
            document_ids: None,
            metadata_filter: None,
        }
    }

    /// Set embedding
    pub fn with_embedding(mut self, embedding: Vec<f32>) -> Self {
        self.embedding = Some(embedding);
        self
    }

    /// Set top_k
    pub fn with_top_k(mut self, top_k: usize) -> Self {
        self.top_k = top_k;
        self
    }

    /// Set threshold
    pub fn with_threshold(mut self, threshold: f32) -> Self {
        self.threshold = Some(threshold);
        self
    }

    /// Filter by document IDs
    pub fn with_document_ids(mut self, ids: Vec<Id>) -> Self {
        self.document_ids = Some(ids);
        self
    }

    /// Add metadata filter
    pub fn with_metadata(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.metadata_filter
            .get_or_insert_with(HashMap::new)
            .insert(key.into(), value.into());
        self
    }
}

/// Retrieval context for RAG
#[derive(Debug, Clone)]
pub struct RetrievalContext {
    /// Retrieved chunks
    pub chunks: Vec<SearchResult>,
    /// Query that was used
    pub query: String,
}

impl RetrievalContext {
    /// Create a new retrieval context
    pub fn new(query: impl Into<String>, chunks: Vec<SearchResult>) -> Self {
        Self {
            query: query.into(),
            chunks,
        }
    }

    /// Get the combined text from all chunks
    pub fn combined_text(&self) -> String {
        self.chunks
            .iter()
            .map(|r| r.chunk.content.as_str())
            .collect::<Vec<_>>()
            .join("\n\n")
    }

    /// Format as context for LLM
    pub fn format_context(&self) -> String {
        let mut context = String::new();
        for (i, result) in self.chunks.iter().enumerate() {
            context.push_str(&format!("[Source {}]", i + 1));
            if let Some(ref title) = result.chunk.metadata.title {
                context.push_str(&format!(" - {}", title));
            }
            if let Some(ref source) = result.chunk.metadata.source {
                context.push_str(&format!(" ({})", source));
            }
            context.push_str(&format!("\n{}\n\n", result.chunk.content));
        }
        context
    }

    /// Check if empty
    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }

    /// Get number of chunks
    pub fn len(&self) -> usize {
        self.chunks.len()
    }
}
