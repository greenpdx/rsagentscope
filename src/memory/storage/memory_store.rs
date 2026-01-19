//! In-memory storage backend for long-term memory
//!
//! Fast, ephemeral storage suitable for testing and short-lived applications.

use async_trait::async_trait;
use parking_lot::RwLock;
use std::collections::HashMap;

use crate::error::Result;
use crate::memory::long_term::{
    cosine_similarity, LongTermStorage, MemoryQuery, MemoryRecord, MemorySearchResult,
    StorageStats,
};
use crate::types::Id;

/// In-memory storage backend
pub struct InMemoryStore {
    /// Records indexed by ID
    records: RwLock<HashMap<Id, MemoryRecord>>,
    /// Agent index
    agent_index: RwLock<HashMap<Id, Vec<Id>>>,
    /// Session index
    session_index: RwLock<HashMap<Id, Vec<Id>>>,
}

impl InMemoryStore {
    /// Create a new in-memory store
    pub fn new() -> Self {
        Self {
            records: RwLock::new(HashMap::new()),
            agent_index: RwLock::new(HashMap::new()),
            session_index: RwLock::new(HashMap::new()),
        }
    }

    /// Get the number of records
    pub fn len(&self) -> usize {
        self.records.read().len()
    }

    /// Check if the store is empty
    pub fn is_empty(&self) -> bool {
        self.records.read().is_empty()
    }

    fn matches_query(record: &MemoryRecord, query: &MemoryQuery) -> bool {
        // Agent filter
        if let Some(agent_id) = query.agent_id {
            if record.agent_id != agent_id {
                return false;
            }
        }

        // Session filter
        if let Some(session_id) = query.session_id {
            if record.session_id != Some(session_id) {
                return false;
            }
        }

        // Text search
        if let Some(ref text_query) = query.text_query {
            let text = record.message.text().to_lowercase();
            let query_lower = text_query.to_lowercase();
            if !text.contains(&query_lower) {
                return false;
            }
        }

        // Tag filter
        if let Some(ref tags) = query.tags {
            let has_tag = tags.iter().any(|t| record.tags.contains(t));
            if !has_tag && !tags.is_empty() {
                return false;
            }
        }

        // Time range
        if let Some(from) = query.from_time {
            if record.created_at < from {
                return false;
            }
        }
        if let Some(to) = query.to_time {
            if record.created_at > to {
                return false;
            }
        }

        true
    }

    fn calculate_score(record: &MemoryRecord, query: &MemoryQuery) -> f32 {
        // Embedding similarity
        if let (Some(ref query_embedding), Some(ref record_embedding)) =
            (&query.embedding, &record.embedding)
        {
            let similarity = cosine_similarity(query_embedding, record_embedding);
            if let Some(threshold) = query.similarity_threshold {
                if similarity < threshold {
                    return 0.0;
                }
            }
            return similarity;
        }

        // Text relevance (simple TF scoring)
        if let Some(ref text_query) = query.text_query {
            let text = record.message.text().to_lowercase();
            let query_lower = text_query.to_lowercase();
            let query_words: Vec<&str> = query_lower.split_whitespace().collect();
            let text_words: Vec<&str> = text.split_whitespace().collect();

            if text_words.is_empty() || query_words.is_empty() {
                return 0.0;
            }

            let matches = query_words
                .iter()
                .filter(|w| text_words.contains(w))
                .count();
            return matches as f32 / query_words.len() as f32;
        }

        // Default score based on recency
        1.0
    }
}

impl Default for InMemoryStore {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl LongTermStorage for InMemoryStore {
    async fn store(&self, record: MemoryRecord) -> Result<Id> {
        let id = record.id;

        // Update indexes
        {
            let mut agent_index = self.agent_index.write();
            agent_index
                .entry(record.agent_id)
                .or_default()
                .push(id);
        }

        if let Some(session_id) = record.session_id {
            let mut session_index = self.session_index.write();
            session_index.entry(session_id).or_default().push(id);
        }

        // Store record
        self.records.write().insert(id, record);

        Ok(id)
    }

    async fn get(&self, id: &Id) -> Result<Option<MemoryRecord>> {
        let records = self.records.read();
        Ok(records.get(id).cloned())
    }

    async fn search(&self, query: MemoryQuery) -> Result<Vec<MemorySearchResult>> {
        let records = self.records.read();
        let mut results: Vec<MemorySearchResult> = Vec::new();

        // Filter by agent index if available
        let candidate_ids: Vec<Id> = if let Some(agent_id) = query.agent_id {
            let agent_index = self.agent_index.read();
            agent_index.get(&agent_id).cloned().unwrap_or_default()
        } else {
            records.keys().copied().collect()
        };

        // Further filter by session if specified
        let candidate_ids: Vec<Id> = if let Some(session_id) = query.session_id {
            let session_index = self.session_index.read();
            let session_ids = session_index.get(&session_id);
            match session_ids {
                Some(ids) => candidate_ids
                    .into_iter()
                    .filter(|id| ids.contains(id))
                    .collect(),
                None => Vec::new(),
            }
        } else {
            candidate_ids
        };

        // Score and filter candidates
        for id in candidate_ids {
            if let Some(record) = records.get(&id) {
                if Self::matches_query(record, &query) {
                    let score = Self::calculate_score(record, &query);
                    if score > 0.0 || query.embedding.is_none() {
                        results.push(MemorySearchResult {
                            record: record.clone(),
                            score,
                        });
                    }
                }
            }
        }

        // Sort by score descending, then by created_at descending
        results.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.record.created_at.cmp(&a.record.created_at))
        });

        // Apply offset and limit
        let offset = query.offset.unwrap_or(0);
        let limit = query.limit.unwrap_or(usize::MAX);

        Ok(results.into_iter().skip(offset).take(limit).collect())
    }

    async fn delete(&self, id: &Id) -> Result<bool> {
        let mut records = self.records.write();
        if let Some(record) = records.remove(id) {
            // Update indexes
            {
                let mut agent_index = self.agent_index.write();
                if let Some(ids) = agent_index.get_mut(&record.agent_id) {
                    ids.retain(|i| i != id);
                }
            }

            if let Some(session_id) = record.session_id {
                let mut session_index = self.session_index.write();
                if let Some(ids) = session_index.get_mut(&session_id) {
                    ids.retain(|i| i != id);
                }
            }

            Ok(true)
        } else {
            Ok(false)
        }
    }

    async fn delete_by_agent(&self, agent_id: &Id) -> Result<usize> {
        let ids: Vec<Id> = {
            let agent_index = self.agent_index.read();
            agent_index.get(agent_id).cloned().unwrap_or_default()
        };

        let count = ids.len();
        for id in ids {
            self.delete(&id).await?;
        }

        Ok(count)
    }

    async fn delete_by_session(&self, session_id: &Id) -> Result<usize> {
        let ids: Vec<Id> = {
            let session_index = self.session_index.read();
            session_index.get(session_id).cloned().unwrap_or_default()
        };

        let count = ids.len();
        for id in ids {
            self.delete(&id).await?;
        }

        Ok(count)
    }

    async fn update(&self, record: MemoryRecord) -> Result<bool> {
        let mut records = self.records.write();
        if records.contains_key(&record.id) {
            records.insert(record.id, record);
            Ok(true)
        } else {
            Ok(false)
        }
    }

    async fn count(&self, query: MemoryQuery) -> Result<usize> {
        let results = self.search(query).await?;
        Ok(results.len())
    }

    async fn stats(&self) -> Result<StorageStats> {
        let records = self.records.read();
        let agent_index = self.agent_index.read();
        let session_index = self.session_index.read();

        let with_embeddings = records.values().filter(|r| r.embedding.is_some()).count();

        Ok(StorageStats {
            total_records: records.len(),
            unique_agents: agent_index.len(),
            unique_sessions: session_index.len(),
            with_embeddings,
            size_bytes: None,
        })
    }

    async fn clear(&self) -> Result<()> {
        self.records.write().clear();
        self.agent_index.write().clear();
        self.session_index.write().clear();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::Message;
    use crate::types::new_id;

    #[tokio::test]
    async fn test_store_and_retrieve() {
        let store = InMemoryStore::new();
        let agent_id = new_id();
        let record = MemoryRecord::new(agent_id, Message::user("Hello, world!"));
        let id = record.id;

        store.store(record).await.unwrap();

        let retrieved = store.get(&id).await.unwrap();
        assert!(retrieved.is_some());
        assert_eq!(retrieved.unwrap().message.text(), "Hello, world!");
    }

    #[tokio::test]
    async fn test_search_by_text() {
        let store = InMemoryStore::new();
        let agent_id = new_id();

        store
            .store(MemoryRecord::new(agent_id, Message::user("The quick brown fox")))
            .await
            .unwrap();
        store
            .store(MemoryRecord::new(agent_id, Message::user("jumps over the lazy dog")))
            .await
            .unwrap();
        store
            .store(MemoryRecord::new(agent_id, Message::user("Hello world")))
            .await
            .unwrap();

        let results = store
            .search(MemoryQuery::new().agent(agent_id).text("fox"))
            .await
            .unwrap();

        assert_eq!(results.len(), 1);
        assert!(results[0].record.message.text().contains("fox"));
    }

    #[tokio::test]
    async fn test_delete() {
        let store = InMemoryStore::new();
        let agent_id = new_id();
        let record = MemoryRecord::new(agent_id, Message::user("Delete me"));
        let id = record.id;

        store.store(record).await.unwrap();
        assert_eq!(store.len(), 1);

        store.delete(&id).await.unwrap();
        assert_eq!(store.len(), 0);
    }

    #[tokio::test]
    async fn test_embedding_similarity() {
        let store = InMemoryStore::new();
        let agent_id = new_id();

        // Store records with embeddings
        let record1 = MemoryRecord::new(agent_id, Message::user("cats are great"))
            .with_embedding(vec![1.0, 0.0, 0.0]);
        let record2 = MemoryRecord::new(agent_id, Message::user("dogs are friendly"))
            .with_embedding(vec![0.0, 1.0, 0.0]);
        let record3 = MemoryRecord::new(agent_id, Message::user("cats love naps"))
            .with_embedding(vec![0.9, 0.1, 0.0]);

        store.store(record1).await.unwrap();
        store.store(record2).await.unwrap();
        store.store(record3).await.unwrap();

        // Search for similar to "cats" embedding
        let results = store
            .search(
                MemoryQuery::new()
                    .agent(agent_id)
                    .similar_to(vec![1.0, 0.0, 0.0])
                    .min_similarity(0.5),
            )
            .await
            .unwrap();

        assert_eq!(results.len(), 2);
        assert!(results[0].record.message.text().contains("cats"));
    }
}
