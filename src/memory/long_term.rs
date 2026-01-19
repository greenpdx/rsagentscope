//! Long-term memory system with persistent storage
//!
//! Provides durable storage for conversation history, embeddings,
//! and semantic search capabilities.

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;

use crate::error::Result;
use crate::message::Message;
use crate::types::Id;

/// A memory record stored in long-term memory
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryRecord {
    /// Unique ID
    pub id: Id,
    /// Agent ID this memory belongs to
    pub agent_id: Id,
    /// Session ID for grouping related memories
    pub session_id: Option<Id>,
    /// The message content
    pub message: Message,
    /// Content hash for deduplication
    pub content_hash: String,
    /// Optional embedding vector
    pub embedding: Option<Vec<f32>>,
    /// Creation timestamp
    pub created_at: DateTime<Utc>,
    /// Last accessed timestamp
    pub accessed_at: DateTime<Utc>,
    /// Access count for importance tracking
    pub access_count: u32,
    /// Custom metadata
    pub metadata: HashMap<String, serde_json::Value>,
    /// Tags for categorization
    pub tags: Vec<String>,
}

impl MemoryRecord {
    /// Create a new memory record
    pub fn new(agent_id: Id, message: Message) -> Self {
        let content_hash = Self::hash_content(&message.text());
        let now = Utc::now();
        Self {
            id: crate::types::new_id(),
            agent_id,
            session_id: None,
            message,
            content_hash,
            embedding: None,
            created_at: now,
            accessed_at: now,
            access_count: 0,
            metadata: HashMap::new(),
            tags: Vec::new(),
        }
    }

    /// Create with session ID
    pub fn with_session(mut self, session_id: Id) -> Self {
        self.session_id = Some(session_id);
        self
    }

    /// Add embedding
    pub fn with_embedding(mut self, embedding: Vec<f32>) -> Self {
        self.embedding = Some(embedding);
        self
    }

    /// Add metadata
    pub fn with_metadata(mut self, key: impl Into<String>, value: serde_json::Value) -> Self {
        self.metadata.insert(key.into(), value);
        self
    }

    /// Add tags
    pub fn with_tags(mut self, tags: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.tags.extend(tags.into_iter().map(|t| t.into()));
        self
    }

    /// Hash content for deduplication
    fn hash_content(content: &str) -> String {
        let mut hasher = Sha256::new();
        hasher.update(content.as_bytes());
        let result = hasher.finalize();
        base64::Engine::encode(&base64::engine::general_purpose::STANDARD, result)
    }

    /// Mark as accessed
    pub fn mark_accessed(&mut self) {
        self.accessed_at = Utc::now();
        self.access_count += 1;
    }
}

/// Query options for searching memories
#[derive(Debug, Clone, Default)]
pub struct MemoryQuery {
    /// Agent ID filter
    pub agent_id: Option<Id>,
    /// Session ID filter
    pub session_id: Option<Id>,
    /// Text search query
    pub text_query: Option<String>,
    /// Embedding for similarity search
    pub embedding: Option<Vec<f32>>,
    /// Maximum results
    pub limit: Option<usize>,
    /// Offset for pagination
    pub offset: Option<usize>,
    /// Filter by tags (any match)
    pub tags: Option<Vec<String>>,
    /// Time range start
    pub from_time: Option<DateTime<Utc>>,
    /// Time range end
    pub to_time: Option<DateTime<Utc>>,
    /// Minimum similarity threshold (0.0 - 1.0)
    pub similarity_threshold: Option<f32>,
}

impl MemoryQuery {
    /// Create a new query
    pub fn new() -> Self {
        Self::default()
    }

    /// Filter by agent
    pub fn agent(mut self, agent_id: Id) -> Self {
        self.agent_id = Some(agent_id);
        self
    }

    /// Filter by session
    pub fn session(mut self, session_id: Id) -> Self {
        self.session_id = Some(session_id);
        self
    }

    /// Search by text
    pub fn text(mut self, query: impl Into<String>) -> Self {
        self.text_query = Some(query.into());
        self
    }

    /// Search by embedding similarity
    pub fn similar_to(mut self, embedding: Vec<f32>) -> Self {
        self.embedding = Some(embedding);
        self
    }

    /// Limit results
    pub fn limit(mut self, limit: usize) -> Self {
        self.limit = Some(limit);
        self
    }

    /// Set offset
    pub fn offset(mut self, offset: usize) -> Self {
        self.offset = Some(offset);
        self
    }

    /// Filter by tags
    pub fn with_tags(mut self, tags: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.tags = Some(tags.into_iter().map(|t| t.into()).collect());
        self
    }

    /// Set time range
    pub fn time_range(mut self, from: DateTime<Utc>, to: DateTime<Utc>) -> Self {
        self.from_time = Some(from);
        self.to_time = Some(to);
        self
    }

    /// Set similarity threshold
    pub fn min_similarity(mut self, threshold: f32) -> Self {
        self.similarity_threshold = Some(threshold);
        self
    }
}

/// Search result with relevance score
#[derive(Debug, Clone)]
pub struct MemorySearchResult {
    /// The memory record
    pub record: MemoryRecord,
    /// Relevance score (0.0 - 1.0)
    pub score: f32,
}

/// Trait for long-term memory storage backends
#[async_trait]
pub trait LongTermStorage: Send + Sync {
    /// Store a memory record
    async fn store(&self, record: MemoryRecord) -> Result<Id>;

    /// Store multiple records
    async fn store_batch(&self, records: Vec<MemoryRecord>) -> Result<Vec<Id>> {
        let mut ids = Vec::with_capacity(records.len());
        for record in records {
            ids.push(self.store(record).await?);
        }
        Ok(ids)
    }

    /// Retrieve a record by ID
    async fn get(&self, id: &Id) -> Result<Option<MemoryRecord>>;

    /// Retrieve multiple records by IDs
    async fn get_batch(&self, ids: &[Id]) -> Result<Vec<MemoryRecord>> {
        let mut records = Vec::new();
        for id in ids {
            if let Some(record) = self.get(id).await? {
                records.push(record);
            }
        }
        Ok(records)
    }

    /// Search memories
    async fn search(&self, query: MemoryQuery) -> Result<Vec<MemorySearchResult>>;

    /// Delete a record
    async fn delete(&self, id: &Id) -> Result<bool>;

    /// Delete multiple records
    async fn delete_batch(&self, ids: &[Id]) -> Result<usize> {
        let mut deleted = 0;
        for id in ids {
            if self.delete(id).await? {
                deleted += 1;
            }
        }
        Ok(deleted)
    }

    /// Delete all records for an agent
    async fn delete_by_agent(&self, agent_id: &Id) -> Result<usize>;

    /// Delete all records for a session
    async fn delete_by_session(&self, session_id: &Id) -> Result<usize>;

    /// Update a record
    async fn update(&self, record: MemoryRecord) -> Result<bool>;

    /// Count records matching a query
    async fn count(&self, query: MemoryQuery) -> Result<usize>;

    /// Get storage statistics
    async fn stats(&self) -> Result<StorageStats>;

    /// Clear all records
    async fn clear(&self) -> Result<()>;
}

/// Storage statistics
#[derive(Debug, Clone, Default)]
pub struct StorageStats {
    /// Total number of records
    pub total_records: usize,
    /// Number of unique agents
    pub unique_agents: usize,
    /// Number of unique sessions
    pub unique_sessions: usize,
    /// Records with embeddings
    pub with_embeddings: usize,
    /// Storage size in bytes (if available)
    pub size_bytes: Option<u64>,
}

/// Long-term memory manager
pub struct LongTermMemory {
    /// Storage backend
    storage: Box<dyn LongTermStorage>,
    /// Default agent ID
    agent_id: Id,
    /// Current session ID
    session_id: Option<Id>,
}

impl LongTermMemory {
    /// Create a new long-term memory manager
    pub fn new(storage: Box<dyn LongTermStorage>, agent_id: Id) -> Self {
        Self {
            storage,
            agent_id,
            session_id: None,
        }
    }

    /// Set the current session
    pub fn with_session(mut self, session_id: Id) -> Self {
        self.session_id = Some(session_id);
        self
    }

    /// Start a new session
    pub fn new_session(&mut self) -> Id {
        let session_id = crate::types::new_id();
        self.session_id = Some(session_id);
        session_id
    }

    /// Get the current session ID
    pub fn session_id(&self) -> Option<Id> {
        self.session_id
    }

    /// Store a message
    pub async fn store_message(&self, message: Message) -> Result<Id> {
        let mut record = MemoryRecord::new(self.agent_id, message);
        if let Some(session_id) = self.session_id {
            record = record.with_session(session_id);
        }
        self.storage.store(record).await
    }

    /// Store a message with embedding
    pub async fn store_with_embedding(
        &self,
        message: Message,
        embedding: Vec<f32>,
    ) -> Result<Id> {
        let mut record = MemoryRecord::new(self.agent_id, message).with_embedding(embedding);
        if let Some(session_id) = self.session_id {
            record = record.with_session(session_id);
        }
        self.storage.store(record).await
    }

    /// Search memories by text
    pub async fn search_text(
        &self,
        query: &str,
        limit: usize,
    ) -> Result<Vec<MemorySearchResult>> {
        let q = MemoryQuery::new()
            .agent(self.agent_id)
            .text(query)
            .limit(limit);
        self.storage.search(q).await
    }

    /// Search memories by embedding similarity
    pub async fn search_similar(
        &self,
        embedding: Vec<f32>,
        limit: usize,
        threshold: f32,
    ) -> Result<Vec<MemorySearchResult>> {
        let q = MemoryQuery::new()
            .agent(self.agent_id)
            .similar_to(embedding)
            .min_similarity(threshold)
            .limit(limit);
        self.storage.search(q).await
    }

    /// Get recent memories
    pub async fn get_recent(&self, limit: usize) -> Result<Vec<MemoryRecord>> {
        let results = self
            .storage
            .search(MemoryQuery::new().agent(self.agent_id).limit(limit))
            .await?;
        Ok(results.into_iter().map(|r| r.record).collect())
    }

    /// Get session history
    pub async fn get_session_history(&self, session_id: Id) -> Result<Vec<MemoryRecord>> {
        let results = self
            .storage
            .search(MemoryQuery::new().agent(self.agent_id).session(session_id))
            .await?;
        Ok(results.into_iter().map(|r| r.record).collect())
    }

    /// Delete old memories
    pub async fn prune_before(&self, before: DateTime<Utc>) -> Result<usize> {
        let query = MemoryQuery::new()
            .agent(self.agent_id)
            .time_range(DateTime::<Utc>::MIN_UTC, before);
        let results = self.storage.search(query).await?;
        let ids: Vec<Id> = results.iter().map(|r| r.record.id).collect();
        self.storage.delete_batch(&ids).await
    }

    /// Get storage statistics
    pub async fn stats(&self) -> Result<StorageStats> {
        self.storage.stats().await
    }

    /// Clear all memories for this agent
    pub async fn clear(&self) -> Result<usize> {
        self.storage.delete_by_agent(&self.agent_id).await
    }
}

/// Compute cosine similarity between two vectors
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }

    let mut dot = 0.0;
    let mut norm_a = 0.0;
    let mut norm_b = 0.0;

    for (x, y) in a.iter().zip(b.iter()) {
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }

    if norm_a == 0.0 || norm_b == 0.0 {
        return 0.0;
    }

    dot / (norm_a.sqrt() * norm_b.sqrt())
}
