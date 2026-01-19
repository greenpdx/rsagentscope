//! Vector store implementations
//!
//! Storage and retrieval of document chunks with embeddings.

use async_trait::async_trait;
use parking_lot::RwLock;
use std::collections::HashMap;
use std::sync::Arc;

use crate::error::Result;
use crate::memory::cosine_similarity;
use crate::rag::embedding::Embedder;
use crate::rag::types::{DocumentChunk, SearchQuery, SearchResult};
use crate::types::Id;

/// Trait for vector stores
#[async_trait]
pub trait VectorStore: Send + Sync {
    /// Add chunks to the store
    async fn add(&self, chunks: Vec<DocumentChunk>) -> Result<()>;

    /// Search for similar chunks
    async fn search(&self, query: SearchQuery) -> Result<Vec<SearchResult>>;

    /// Delete chunks by document ID
    async fn delete_by_document(&self, document_id: &Id) -> Result<usize>;

    /// Delete a specific chunk
    async fn delete(&self, chunk_id: &Id) -> Result<bool>;

    /// Get a chunk by ID
    async fn get(&self, chunk_id: &Id) -> Result<Option<DocumentChunk>>;

    /// Get all chunks for a document
    async fn get_by_document(&self, document_id: &Id) -> Result<Vec<DocumentChunk>>;

    /// Count total chunks
    async fn count(&self) -> Result<usize>;

    /// Clear all chunks
    async fn clear(&self) -> Result<()>;
}

/// In-memory vector store
pub struct InMemoryVectorStore {
    /// Stored chunks
    chunks: RwLock<HashMap<Id, DocumentChunk>>,
    /// Document to chunk index
    document_index: RwLock<HashMap<Id, Vec<Id>>>,
    /// Embedder for query embedding
    embedder: Arc<dyn Embedder>,
}

impl InMemoryVectorStore {
    /// Create a new in-memory vector store
    pub fn new(embedder: Arc<dyn Embedder>) -> Self {
        Self {
            chunks: RwLock::new(HashMap::new()),
            document_index: RwLock::new(HashMap::new()),
            embedder,
        }
    }

    /// Get number of chunks
    pub fn len(&self) -> usize {
        self.chunks.read().len()
    }

    /// Check if empty
    pub fn is_empty(&self) -> bool {
        self.chunks.read().is_empty()
    }
}

#[async_trait]
impl VectorStore for InMemoryVectorStore {
    async fn add(&self, chunks: Vec<DocumentChunk>) -> Result<()> {
        let mut storage = self.chunks.write();
        let mut doc_index = self.document_index.write();

        for chunk in chunks {
            // Update document index
            doc_index
                .entry(chunk.document_id)
                .or_default()
                .push(chunk.id);

            // Store chunk
            storage.insert(chunk.id, chunk);
        }

        Ok(())
    }

    async fn search(&self, query: SearchQuery) -> Result<Vec<SearchResult>> {
        // Get or compute query embedding
        let query_embedding = if let Some(embedding) = query.embedding {
            embedding
        } else {
            self.embedder.embed(&query.text).await?
        };

        let storage = self.chunks.read();
        let mut results: Vec<SearchResult> = Vec::new();

        for chunk in storage.values() {
            // Apply document filter
            if let Some(ref doc_ids) = query.document_ids {
                if !doc_ids.contains(&chunk.document_id) {
                    continue;
                }
            }

            // Apply metadata filter
            if let Some(ref filters) = query.metadata_filter {
                let mut matches = true;
                for (key, value) in filters {
                    if chunk.metadata.custom.get(key) != Some(value) {
                        matches = false;
                        break;
                    }
                }
                if !matches {
                    continue;
                }
            }

            // Calculate similarity
            if let Some(ref chunk_embedding) = chunk.embedding {
                let score = cosine_similarity(&query_embedding, chunk_embedding);

                // Apply threshold filter
                if let Some(threshold) = query.threshold {
                    if score < threshold {
                        continue;
                    }
                }

                results.push(SearchResult::new(chunk.clone(), score));
            }
        }

        // Sort by score descending
        results.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        // Apply top_k
        results.truncate(query.top_k);

        Ok(results)
    }

    async fn delete_by_document(&self, document_id: &Id) -> Result<usize> {
        let mut storage = self.chunks.write();
        let mut doc_index = self.document_index.write();

        let chunk_ids = doc_index.remove(document_id).unwrap_or_default();
        let count = chunk_ids.len();

        for chunk_id in chunk_ids {
            storage.remove(&chunk_id);
        }

        Ok(count)
    }

    async fn delete(&self, chunk_id: &Id) -> Result<bool> {
        let mut storage = self.chunks.write();
        let mut doc_index = self.document_index.write();

        if let Some(chunk) = storage.remove(chunk_id) {
            // Update document index
            if let Some(ids) = doc_index.get_mut(&chunk.document_id) {
                ids.retain(|id| id != chunk_id);
            }
            Ok(true)
        } else {
            Ok(false)
        }
    }

    async fn get(&self, chunk_id: &Id) -> Result<Option<DocumentChunk>> {
        let storage = self.chunks.read();
        Ok(storage.get(chunk_id).cloned())
    }

    async fn get_by_document(&self, document_id: &Id) -> Result<Vec<DocumentChunk>> {
        let storage = self.chunks.read();
        let doc_index = self.document_index.read();

        let chunk_ids = doc_index.get(document_id);
        let mut chunks = Vec::new();

        if let Some(ids) = chunk_ids {
            for id in ids {
                if let Some(chunk) = storage.get(id) {
                    chunks.push(chunk.clone());
                }
            }
        }

        // Sort by index
        chunks.sort_by_key(|c| c.index);

        Ok(chunks)
    }

    async fn count(&self) -> Result<usize> {
        Ok(self.chunks.read().len())
    }

    async fn clear(&self) -> Result<()> {
        self.chunks.write().clear();
        self.document_index.write().clear();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rag::embedding::MockEmbedder;
    use crate::rag::types::Document;

    #[tokio::test]
    async fn test_add_and_search() {
        let embedder = Arc::new(MockEmbedder::new(128));
        let store = InMemoryVectorStore::new(embedder.clone());

        let doc = Document::new("Test document content");

        // Create chunk with embedding
        let embedding = embedder.embed("Test document content").await.unwrap();
        let chunk =
            crate::rag::types::DocumentChunk::new(doc.id, "Test document content", 0, 0, 21)
                .with_embedding(embedding);

        store.add(vec![chunk]).await.unwrap();

        assert_eq!(store.len(), 1);

        // Search
        let results = store
            .search(SearchQuery::new("Test document").with_top_k(5))
            .await
            .unwrap();

        assert!(!results.is_empty());
        assert!(results[0].score > 0.0);
    }

    #[tokio::test]
    async fn test_delete() {
        let embedder = Arc::new(MockEmbedder::new(128));
        let store = InMemoryVectorStore::new(embedder.clone());

        let doc = Document::new("Test");
        let embedding = embedder.embed("Test").await.unwrap();
        let chunk = crate::rag::types::DocumentChunk::new(doc.id, "Test", 0, 0, 4)
            .with_embedding(embedding);
        let chunk_id = chunk.id;

        store.add(vec![chunk]).await.unwrap();
        assert_eq!(store.len(), 1);

        store.delete(&chunk_id).await.unwrap();
        assert_eq!(store.len(), 0);
    }
}
