//! SQLite storage backend for long-term memory
//!
//! Persistent storage using SQLite database.

use async_trait::async_trait;
use rusqlite::{params, Connection, OptionalExtension};
use std::path::Path;
use std::sync::Arc;
use tokio::sync::Mutex;

use crate::error::{Error, Result};
use crate::memory::long_term::{
    cosine_similarity, LongTermStorage, MemoryQuery, MemoryRecord, MemorySearchResult,
    StorageStats,
};
use crate::message::{Message, Role};
use crate::types::Id;

/// SQLite storage backend
pub struct SqliteStore {
    /// Database connection
    conn: Arc<Mutex<Connection>>,
}

impl SqliteStore {
    /// Create a new SQLite store with the given path
    pub fn new(path: impl AsRef<Path>) -> Result<Self> {
        let conn = Connection::open(path).map_err(|e| Error::Storage(e.to_string()))?;
        let store = Self {
            conn: Arc::new(Mutex::new(conn)),
        };
        futures::executor::block_on(store.init_schema())?;
        Ok(store)
    }

    /// Create an in-memory SQLite store (useful for testing)
    pub fn in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory().map_err(|e| Error::Storage(e.to_string()))?;
        let store = Self {
            conn: Arc::new(Mutex::new(conn)),
        };
        futures::executor::block_on(store.init_schema())?;
        Ok(store)
    }

    async fn init_schema(&self) -> Result<()> {
        let conn = self.conn.lock().await;
        conn.execute_batch(
            r#"
            CREATE TABLE IF NOT EXISTS memory_records (
                id TEXT PRIMARY KEY,
                agent_id TEXT NOT NULL,
                session_id TEXT,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                embedding BLOB,
                created_at TEXT NOT NULL,
                accessed_at TEXT NOT NULL,
                access_count INTEGER NOT NULL DEFAULT 0,
                metadata TEXT,
                tags TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_agent_id ON memory_records(agent_id);
            CREATE INDEX IF NOT EXISTS idx_session_id ON memory_records(session_id);
            CREATE INDEX IF NOT EXISTS idx_created_at ON memory_records(created_at);
            CREATE INDEX IF NOT EXISTS idx_content_hash ON memory_records(content_hash);
            "#,
        )
        .map_err(|e| Error::Storage(e.to_string()))?;
        Ok(())
    }

    fn record_from_row(row: &rusqlite::Row) -> rusqlite::Result<MemoryRecord> {
        let id_str: String = row.get(0)?;
        let agent_id_str: String = row.get(1)?;
        let session_id_str: Option<String> = row.get(2)?;
        let role_str: String = row.get(3)?;
        let content: String = row.get(4)?;
        let content_hash: String = row.get(5)?;
        let embedding_blob: Option<Vec<u8>> = row.get(6)?;
        let created_at_str: String = row.get(7)?;
        let accessed_at_str: String = row.get(8)?;
        let access_count: u32 = row.get(9)?;
        let metadata_json: Option<String> = row.get(10)?;
        let tags_json: Option<String> = row.get(11)?;

        let id = Id::parse_str(&id_str).unwrap_or_else(|_| crate::types::new_id());
        let agent_id = Id::parse_str(&agent_id_str).unwrap_or_else(|_| crate::types::new_id());
        let session_id = session_id_str.and_then(|s| Id::parse_str(&s).ok());

        let role = match role_str.as_str() {
            "user" => Role::User,
            "assistant" => Role::Assistant,
            "system" => Role::System,
            "tool" => Role::Tool,
            _ => Role::User,
        };

        let message = Message::new(role, content);

        let embedding = embedding_blob.map(|blob| {
            blob.chunks(4)
                .map(|chunk| {
                    let arr: [u8; 4] = chunk.try_into().unwrap_or([0; 4]);
                    f32::from_le_bytes(arr)
                })
                .collect()
        });

        let created_at = chrono::DateTime::parse_from_rfc3339(&created_at_str)
            .map(|dt| dt.with_timezone(&chrono::Utc))
            .unwrap_or_else(|_| chrono::Utc::now());
        let accessed_at = chrono::DateTime::parse_from_rfc3339(&accessed_at_str)
            .map(|dt| dt.with_timezone(&chrono::Utc))
            .unwrap_or_else(|_| chrono::Utc::now());

        let metadata = metadata_json
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default();

        let tags: Vec<String> = tags_json
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default();

        Ok(MemoryRecord {
            id,
            agent_id,
            session_id,
            message,
            content_hash,
            embedding,
            created_at,
            accessed_at,
            access_count,
            metadata,
            tags,
        })
    }

    fn embedding_to_blob(embedding: &[f32]) -> Vec<u8> {
        embedding.iter().flat_map(|f| f.to_le_bytes()).collect()
    }
}

#[async_trait]
impl LongTermStorage for SqliteStore {
    async fn store(&self, record: MemoryRecord) -> Result<Id> {
        let conn = self.conn.lock().await;

        let embedding_blob = record.embedding.as_ref().map(|e| Self::embedding_to_blob(e));
        let metadata_json = serde_json::to_string(&record.metadata).ok();
        let tags_json = serde_json::to_string(&record.tags).ok();

        conn.execute(
            r#"
            INSERT OR REPLACE INTO memory_records
            (id, agent_id, session_id, role, content, content_hash, embedding,
             created_at, accessed_at, access_count, metadata, tags)
            VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)
            "#,
            params![
                record.id.to_string(),
                record.agent_id.to_string(),
                record.session_id.map(|id| id.to_string()),
                record.message.role.to_string(),
                record.message.text(),
                record.content_hash,
                embedding_blob,
                record.created_at.to_rfc3339(),
                record.accessed_at.to_rfc3339(),
                record.access_count,
                metadata_json,
                tags_json,
            ],
        )
        .map_err(|e| Error::Storage(e.to_string()))?;

        Ok(record.id)
    }

    async fn get(&self, id: &Id) -> Result<Option<MemoryRecord>> {
        let conn = self.conn.lock().await;

        let result = conn
            .query_row(
                "SELECT * FROM memory_records WHERE id = ?1",
                params![id.to_string()],
                Self::record_from_row,
            )
            .optional()
            .map_err(|e| Error::Storage(e.to_string()))?;

        Ok(result)
    }

    async fn search(&self, query: MemoryQuery) -> Result<Vec<MemorySearchResult>> {
        let conn = self.conn.lock().await;

        // Build SQL query
        let mut sql = String::from("SELECT * FROM memory_records WHERE 1=1");
        let mut params_vec: Vec<Box<dyn rusqlite::ToSql>> = Vec::new();
        let mut param_idx = 1;

        if let Some(agent_id) = query.agent_id {
            sql.push_str(&format!(" AND agent_id = ?{}", param_idx));
            params_vec.push(Box::new(agent_id.to_string()));
            param_idx += 1;
        }

        if let Some(session_id) = query.session_id {
            sql.push_str(&format!(" AND session_id = ?{}", param_idx));
            params_vec.push(Box::new(session_id.to_string()));
            param_idx += 1;
        }

        if let Some(ref text_query) = query.text_query {
            sql.push_str(&format!(" AND content LIKE ?{}", param_idx));
            params_vec.push(Box::new(format!("%{}%", text_query)));
            param_idx += 1;
        }

        if let Some(from_time) = query.from_time {
            sql.push_str(&format!(" AND created_at >= ?{}", param_idx));
            params_vec.push(Box::new(from_time.to_rfc3339()));
            param_idx += 1;
        }

        if let Some(to_time) = query.to_time {
            sql.push_str(&format!(" AND created_at <= ?{}", param_idx));
            params_vec.push(Box::new(to_time.to_rfc3339()));
            let _ = param_idx;
        }

        sql.push_str(" ORDER BY created_at DESC");

        // Execute query
        let params_refs: Vec<&dyn rusqlite::ToSql> = params_vec.iter().map(|p| p.as_ref()).collect();
        let mut stmt = conn
            .prepare(&sql)
            .map_err(|e| Error::Storage(e.to_string()))?;

        let records: Vec<MemoryRecord> = stmt
            .query_map(params_refs.as_slice(), Self::record_from_row)
            .map_err(|e| Error::Storage(e.to_string()))?
            .filter_map(|r| r.ok())
            .collect();

        // Post-process for embedding similarity and tags
        let mut results: Vec<MemorySearchResult> = records
            .into_iter()
            .filter_map(|record| {
                // Tag filter
                if let Some(ref tags) = query.tags {
                    if !tags.is_empty() && !tags.iter().any(|t| record.tags.contains(t)) {
                        return None;
                    }
                }

                // Calculate score
                let score = if let (Some(ref query_embedding), Some(ref record_embedding)) =
                    (&query.embedding, &record.embedding)
                {
                    let sim = cosine_similarity(query_embedding, record_embedding);
                    if let Some(threshold) = query.similarity_threshold {
                        if sim < threshold {
                            return None;
                        }
                    }
                    sim
                } else {
                    1.0
                };

                Some(MemorySearchResult { record, score })
            })
            .collect();

        // Sort by score
        results.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        // Apply offset and limit
        let offset = query.offset.unwrap_or(0);
        let limit = query.limit.unwrap_or(usize::MAX);

        Ok(results.into_iter().skip(offset).take(limit).collect())
    }

    async fn delete(&self, id: &Id) -> Result<bool> {
        let conn = self.conn.lock().await;

        let rows = conn
            .execute(
                "DELETE FROM memory_records WHERE id = ?1",
                params![id.to_string()],
            )
            .map_err(|e| Error::Storage(e.to_string()))?;

        Ok(rows > 0)
    }

    async fn delete_by_agent(&self, agent_id: &Id) -> Result<usize> {
        let conn = self.conn.lock().await;

        let rows = conn
            .execute(
                "DELETE FROM memory_records WHERE agent_id = ?1",
                params![agent_id.to_string()],
            )
            .map_err(|e| Error::Storage(e.to_string()))?;

        Ok(rows)
    }

    async fn delete_by_session(&self, session_id: &Id) -> Result<usize> {
        let conn = self.conn.lock().await;

        let rows = conn
            .execute(
                "DELETE FROM memory_records WHERE session_id = ?1",
                params![session_id.to_string()],
            )
            .map_err(|e| Error::Storage(e.to_string()))?;

        Ok(rows)
    }

    async fn update(&self, record: MemoryRecord) -> Result<bool> {
        // Use store with INSERT OR REPLACE
        self.store(record).await?;
        Ok(true)
    }

    async fn count(&self, query: MemoryQuery) -> Result<usize> {
        let results = self.search(query).await?;
        Ok(results.len())
    }

    async fn stats(&self) -> Result<StorageStats> {
        let conn = self.conn.lock().await;

        let total_records: usize = conn
            .query_row("SELECT COUNT(*) FROM memory_records", [], |row| row.get(0))
            .map_err(|e| Error::Storage(e.to_string()))?;

        let unique_agents: usize = conn
            .query_row(
                "SELECT COUNT(DISTINCT agent_id) FROM memory_records",
                [],
                |row| row.get(0),
            )
            .map_err(|e| Error::Storage(e.to_string()))?;

        let unique_sessions: usize = conn
            .query_row(
                "SELECT COUNT(DISTINCT session_id) FROM memory_records WHERE session_id IS NOT NULL",
                [],
                |row| row.get(0),
            )
            .map_err(|e| Error::Storage(e.to_string()))?;

        let with_embeddings: usize = conn
            .query_row(
                "SELECT COUNT(*) FROM memory_records WHERE embedding IS NOT NULL",
                [],
                |row| row.get(0),
            )
            .map_err(|e| Error::Storage(e.to_string()))?;

        // Get database file size
        let size_bytes: Option<u64> = conn
            .query_row(
                "SELECT page_count * page_size FROM pragma_page_count(), pragma_page_size()",
                [],
                |row| row.get(0),
            )
            .ok();

        Ok(StorageStats {
            total_records,
            unique_agents,
            unique_sessions,
            with_embeddings,
            size_bytes,
        })
    }

    async fn clear(&self) -> Result<()> {
        let conn = self.conn.lock().await;
        conn.execute("DELETE FROM memory_records", [])
            .map_err(|e| Error::Storage(e.to_string()))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::Message;
    use crate::types::new_id;

    #[tokio::test]
    async fn test_sqlite_store_and_retrieve() {
        let store = SqliteStore::in_memory().unwrap();
        let agent_id = new_id();
        let record = MemoryRecord::new(agent_id, Message::user("Hello, SQLite!"));
        let id = record.id;

        store.store(record).await.unwrap();

        let retrieved = store.get(&id).await.unwrap();
        assert!(retrieved.is_some());
        assert_eq!(retrieved.unwrap().message.text(), "Hello, SQLite!");
    }

    #[tokio::test]
    async fn test_sqlite_search() {
        let store = SqliteStore::in_memory().unwrap();
        let agent_id = new_id();

        store
            .store(MemoryRecord::new(
                agent_id,
                Message::user("The quick brown fox"),
            ))
            .await
            .unwrap();
        store
            .store(MemoryRecord::new(
                agent_id,
                Message::user("jumps over the lazy dog"),
            ))
            .await
            .unwrap();

        let results = store
            .search(MemoryQuery::new().agent(agent_id).text("fox"))
            .await
            .unwrap();

        assert_eq!(results.len(), 1);
    }

    #[tokio::test]
    async fn test_sqlite_stats() {
        let store = SqliteStore::in_memory().unwrap();
        let agent_id = new_id();

        store
            .store(MemoryRecord::new(agent_id, Message::user("Test 1")))
            .await
            .unwrap();
        store
            .store(MemoryRecord::new(agent_id, Message::user("Test 2")))
            .await
            .unwrap();

        let stats = store.stats().await.unwrap();
        assert_eq!(stats.total_records, 2);
        assert_eq!(stats.unique_agents, 1);
    }
}
