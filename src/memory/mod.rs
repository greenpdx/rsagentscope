//! Memory systems for agents
//!
//! This module provides:
//! - `WorkingMemory` for short-term conversation context
//! - `LongTermMemory` for persistent storage with semantic search
//! - Storage backends (in-memory, SQLite)

mod long_term;
pub mod storage;
mod traits;
mod working;

pub use long_term::{
    cosine_similarity, LongTermMemory, LongTermStorage, MemoryQuery, MemoryRecord,
    MemorySearchResult, StorageStats,
};
pub use storage::InMemoryStore;
#[cfg(feature = "sqlite")]
pub use storage::SqliteStore;
pub use traits::Memory;
pub use working::WorkingMemory;
