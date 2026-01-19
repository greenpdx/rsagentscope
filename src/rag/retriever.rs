//! RAG Retriever
//!
//! High-level interface for document ingestion and retrieval.

use std::sync::Arc;

use crate::error::Result;
use crate::rag::chunking::{Chunker, ChunkingConfig, RecursiveTextChunker};
use crate::rag::embedding::Embedder;
use crate::rag::store::VectorStore;
use crate::rag::types::{Document, DocumentChunk, RetrievalContext, SearchQuery, SearchResult};
use crate::types::Id;

/// RAG Retriever for document ingestion and retrieval
pub struct Retriever {
    /// Vector store for chunk storage
    store: Arc<dyn VectorStore>,
    /// Embedder for generating embeddings
    embedder: Arc<dyn Embedder>,
    /// Chunker for splitting documents
    chunker: Box<dyn Chunker>,
}

impl Retriever {
    /// Create a new retriever
    pub fn new(store: Arc<dyn VectorStore>, embedder: Arc<dyn Embedder>) -> Self {
        Self {
            store,
            embedder,
            chunker: Box::new(RecursiveTextChunker::default_config()),
        }
    }

    /// Set custom chunker
    pub fn with_chunker(mut self, chunker: Box<dyn Chunker>) -> Self {
        self.chunker = chunker;
        self
    }

    /// Set chunking config
    pub fn with_chunking_config(mut self, config: ChunkingConfig) -> Self {
        self.chunker = Box::new(RecursiveTextChunker::new(config));
        self
    }

    /// Ingest a single document
    pub async fn ingest(&self, document: Document) -> Result<Vec<Id>> {
        self.ingest_batch(vec![document]).await
    }

    /// Ingest multiple documents
    pub async fn ingest_batch(&self, documents: Vec<Document>) -> Result<Vec<Id>> {
        let mut all_chunk_ids = Vec::new();

        for document in documents {
            // Chunk the document
            let chunks = self.chunker.chunk(&document);

            // Generate embeddings for all chunks
            let texts: Vec<String> = chunks.iter().map(|c| c.content.clone()).collect();
            let embeddings = self.embedder.embed_batch(&texts).await?;

            // Attach embeddings to chunks
            let chunks_with_embeddings: Vec<DocumentChunk> = chunks
                .into_iter()
                .zip(embeddings)
                .map(|(chunk, embedding)| chunk.with_embedding(embedding))
                .collect();

            // Store chunk IDs
            let chunk_ids: Vec<Id> = chunks_with_embeddings.iter().map(|c| c.id).collect();
            all_chunk_ids.extend(chunk_ids);

            // Add to store
            self.store.add(chunks_with_embeddings).await?;
        }

        Ok(all_chunk_ids)
    }

    /// Search for relevant chunks
    pub async fn search(&self, query: impl Into<String>, top_k: usize) -> Result<Vec<SearchResult>> {
        let query_text = query.into();

        // Generate query embedding
        let embedding = self.embedder.embed(&query_text).await?;

        // Search
        let search_query = SearchQuery::new(&query_text)
            .with_embedding(embedding)
            .with_top_k(top_k);

        self.store.search(search_query).await
    }

    /// Search with custom query
    pub async fn search_with_query(&self, mut query: SearchQuery) -> Result<Vec<SearchResult>> {
        // Generate embedding if not provided
        if query.embedding.is_none() {
            query.embedding = Some(self.embedder.embed(&query.text).await?);
        }

        self.store.search(query).await
    }

    /// Retrieve context for a query
    pub async fn retrieve(&self, query: impl Into<String>, top_k: usize) -> Result<RetrievalContext> {
        let query_text = query.into();
        let results = self.search(&query_text, top_k).await?;
        Ok(RetrievalContext::new(query_text, results))
    }

    /// Retrieve with minimum similarity threshold
    pub async fn retrieve_with_threshold(
        &self,
        query: impl Into<String>,
        top_k: usize,
        threshold: f32,
    ) -> Result<RetrievalContext> {
        let query_text = query.into();
        let embedding = self.embedder.embed(&query_text).await?;

        let search_query = SearchQuery::new(&query_text)
            .with_embedding(embedding)
            .with_top_k(top_k)
            .with_threshold(threshold);

        let results = self.store.search(search_query).await?;
        Ok(RetrievalContext::new(query_text, results))
    }

    /// Delete a document and all its chunks
    pub async fn delete_document(&self, document_id: &Id) -> Result<usize> {
        self.store.delete_by_document(document_id).await
    }

    /// Get all chunks for a document
    pub async fn get_document_chunks(&self, document_id: &Id) -> Result<Vec<DocumentChunk>> {
        self.store.get_by_document(document_id).await
    }

    /// Get total chunk count
    pub async fn chunk_count(&self) -> Result<usize> {
        self.store.count().await
    }

    /// Clear all data
    pub async fn clear(&self) -> Result<()> {
        self.store.clear().await
    }

    /// Get the embedder
    pub fn embedder(&self) -> &Arc<dyn Embedder> {
        &self.embedder
    }
}

/// Builder for Retriever
pub struct RetrieverBuilder {
    store: Option<Arc<dyn VectorStore>>,
    embedder: Option<Arc<dyn Embedder>>,
    chunking_config: Option<ChunkingConfig>,
}

impl RetrieverBuilder {
    /// Create a new builder
    pub fn new() -> Self {
        Self {
            store: None,
            embedder: None,
            chunking_config: None,
        }
    }

    /// Set the vector store
    pub fn store(mut self, store: Arc<dyn VectorStore>) -> Self {
        self.store = Some(store);
        self
    }

    /// Set the embedder
    pub fn embedder(mut self, embedder: Arc<dyn Embedder>) -> Self {
        self.embedder = Some(embedder);
        self
    }

    /// Set chunking config
    pub fn chunking_config(mut self, config: ChunkingConfig) -> Self {
        self.chunking_config = Some(config);
        self
    }

    /// Build the retriever
    pub fn build(self) -> Result<Retriever> {
        let store = self
            .store
            .ok_or_else(|| crate::error::Error::Rag("Vector store is required".to_string()))?;
        let embedder = self
            .embedder
            .ok_or_else(|| crate::error::Error::Rag("Embedder is required".to_string()))?;

        let mut retriever = Retriever::new(store, embedder);

        if let Some(config) = self.chunking_config {
            retriever = retriever.with_chunking_config(config);
        }

        Ok(retriever)
    }
}

impl Default for RetrieverBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rag::embedding::MockEmbedder;
    use crate::rag::store::InMemoryVectorStore;

    #[tokio::test]
    async fn test_ingest_and_retrieve() {
        let embedder = Arc::new(MockEmbedder::new(128));
        let store = Arc::new(InMemoryVectorStore::new(embedder.clone()));
        let retriever = Retriever::new(store, embedder);

        // Ingest a document
        let doc = Document::new("Rust is a systems programming language that is blazingly fast, memory-efficient, and guarantees memory safety.")
            .with_title("Rust Overview");

        retriever.ingest(doc).await.unwrap();

        // Retrieve
        let context = retriever.retrieve("What is Rust?", 3).await.unwrap();

        assert!(!context.is_empty());
        assert!(context.chunks[0].chunk.content.contains("Rust"));
    }

    #[tokio::test]
    async fn test_multiple_documents() {
        let embedder = Arc::new(MockEmbedder::new(128));
        let store = Arc::new(InMemoryVectorStore::new(embedder.clone()));
        let retriever = Retriever::new(store, embedder);

        let docs = vec![
            Document::new("Python is a high-level programming language.").with_title("Python"),
            Document::new("JavaScript runs in web browsers.").with_title("JavaScript"),
            Document::new("Rust provides memory safety without garbage collection.")
                .with_title("Rust"),
        ];

        retriever.ingest_batch(docs).await.unwrap();

        assert_eq!(retriever.chunk_count().await.unwrap(), 3);
    }
}
