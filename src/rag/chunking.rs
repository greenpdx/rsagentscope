//! Document chunking strategies
//!
//! Various strategies for splitting documents into chunks for embedding.

use crate::rag::types::{Document, DocumentChunk};

/// Configuration for chunking
#[derive(Debug, Clone)]
pub struct ChunkingConfig {
    /// Maximum chunk size in characters
    pub chunk_size: usize,
    /// Overlap between chunks in characters
    pub chunk_overlap: usize,
    /// Minimum chunk size (discard smaller chunks)
    pub min_chunk_size: usize,
    /// Separators to use for splitting (in order of preference)
    pub separators: Vec<String>,
}

impl Default for ChunkingConfig {
    fn default() -> Self {
        Self {
            chunk_size: 1000,
            chunk_overlap: 200,
            min_chunk_size: 50,
            separators: vec![
                "\n\n".to_string(),
                "\n".to_string(),
                ". ".to_string(),
                "! ".to_string(),
                "? ".to_string(),
                "; ".to_string(),
                ", ".to_string(),
                " ".to_string(),
            ],
        }
    }
}

impl ChunkingConfig {
    /// Create a new config with specified chunk size
    pub fn new(chunk_size: usize) -> Self {
        Self {
            chunk_size,
            ..Default::default()
        }
    }

    /// Set overlap
    pub fn with_overlap(mut self, overlap: usize) -> Self {
        self.chunk_overlap = overlap;
        self
    }

    /// Set minimum chunk size
    pub fn with_min_size(mut self, min_size: usize) -> Self {
        self.min_chunk_size = min_size;
        self
    }

    /// Set custom separators
    pub fn with_separators(mut self, separators: Vec<String>) -> Self {
        self.separators = separators;
        self
    }
}

/// Trait for document chunking strategies
pub trait Chunker: Send + Sync {
    /// Split a document into chunks
    fn chunk(&self, document: &Document) -> Vec<DocumentChunk>;
}

/// Simple fixed-size chunker
pub struct FixedSizeChunker {
    config: ChunkingConfig,
}

impl FixedSizeChunker {
    /// Create a new fixed-size chunker
    pub fn new(config: ChunkingConfig) -> Self {
        Self { config }
    }

    /// Create with default config
    pub fn default_config() -> Self {
        Self {
            config: ChunkingConfig::default(),
        }
    }
}

impl Chunker for FixedSizeChunker {
    fn chunk(&self, document: &Document) -> Vec<DocumentChunk> {
        let mut chunks = Vec::new();
        let content = &document.content;

        if content.len() <= self.config.chunk_size {
            // Document fits in one chunk
            chunks.push(DocumentChunk::new(
                document.id,
                content.clone(),
                0,
                0,
                content.len(),
            ).with_metadata(document.metadata.clone()));
            return chunks;
        }

        let mut start = 0;
        let mut index = 0;

        while start < content.len() {
            let end = (start + self.config.chunk_size).min(content.len());
            let chunk_content = &content[start..end];

            if chunk_content.len() >= self.config.min_chunk_size {
                chunks.push(DocumentChunk::new(
                    document.id,
                    chunk_content.to_string(),
                    index,
                    start,
                    end,
                ).with_metadata(document.metadata.clone()));
                index += 1;
            }

            // Move start with overlap
            start = end.saturating_sub(self.config.chunk_overlap);
            if start >= content.len() || (end == content.len() && start < end) {
                break;
            }
        }

        chunks
    }
}

/// Recursive text splitter that respects semantic boundaries
pub struct RecursiveTextChunker {
    config: ChunkingConfig,
}

impl RecursiveTextChunker {
    /// Create a new recursive text chunker
    pub fn new(config: ChunkingConfig) -> Self {
        Self { config }
    }

    /// Create with default config
    pub fn default_config() -> Self {
        Self {
            config: ChunkingConfig::default(),
        }
    }

    fn split_text(&self, text: &str, separators: &[String]) -> Vec<String> {
        let mut final_chunks = Vec::new();

        // Find the appropriate separator
        let separator = separators
            .iter()
            .find(|sep| text.contains(sep.as_str()))
            .cloned();

        let splits: Vec<&str> = if let Some(ref sep) = separator {
            text.split(sep.as_str()).collect()
        } else {
            // No separator found, split by character
            return self.split_by_char(text);
        };

        let mut current_chunk = String::new();

        for split in splits {
            let potential_chunk = if current_chunk.is_empty() {
                split.to_string()
            } else {
                format!(
                    "{}{}{}",
                    current_chunk,
                    separator.as_ref().unwrap(),
                    split
                )
            };

            if potential_chunk.len() <= self.config.chunk_size {
                current_chunk = potential_chunk;
            } else {
                if !current_chunk.is_empty() && current_chunk.len() >= self.config.min_chunk_size {
                    final_chunks.push(current_chunk);
                }

                // If the split itself is too large, recursively split it
                if split.len() > self.config.chunk_size {
                    let next_separators = if separators.len() > 1 {
                        &separators[1..]
                    } else {
                        &[]
                    };
                    let sub_chunks = self.split_text(split, next_separators);
                    final_chunks.extend(sub_chunks);
                    current_chunk = String::new();
                } else {
                    current_chunk = split.to_string();
                }
            }
        }

        if !current_chunk.is_empty() && current_chunk.len() >= self.config.min_chunk_size {
            final_chunks.push(current_chunk);
        }

        final_chunks
    }

    fn split_by_char(&self, text: &str) -> Vec<String> {
        let mut chunks = Vec::new();
        let chars: Vec<char> = text.chars().collect();

        let mut start = 0;
        while start < chars.len() {
            let end = (start + self.config.chunk_size).min(chars.len());
            let chunk: String = chars[start..end].iter().collect();
            if chunk.len() >= self.config.min_chunk_size {
                chunks.push(chunk);
            }
            start = end.saturating_sub(self.config.chunk_overlap);
            if start >= chars.len() {
                break;
            }
        }

        chunks
    }

    fn merge_with_overlap(&self, chunks: Vec<String>) -> Vec<String> {
        if chunks.len() <= 1 || self.config.chunk_overlap == 0 {
            return chunks;
        }

        let mut result = Vec::new();
        let mut current = chunks[0].clone();

        for next in chunks.into_iter().skip(1) {
            // Check if we can add overlap
            let overlap_size = self.config.chunk_overlap.min(current.len());
            let overlap = &current[current.len().saturating_sub(overlap_size)..];

            // If the overlap is at the start of next, don't duplicate
            if next.starts_with(overlap) {
                result.push(current);
                current = next;
            } else {
                result.push(current);
                current = next;
            }
        }

        result.push(current);
        result
    }
}

impl Chunker for RecursiveTextChunker {
    fn chunk(&self, document: &Document) -> Vec<DocumentChunk> {
        if document.content.len() <= self.config.chunk_size {
            return vec![DocumentChunk::new(
                document.id,
                document.content.clone(),
                0,
                0,
                document.content.len(),
            ).with_metadata(document.metadata.clone())];
        }

        let text_chunks = self.split_text(&document.content, &self.config.separators);
        let merged_chunks = self.merge_with_overlap(text_chunks);

        let mut chunks = Vec::new();
        let mut current_pos = 0;

        for (index, chunk_content) in merged_chunks.into_iter().enumerate() {
            // Try to find the chunk position in the original document
            let start_pos = document.content[current_pos..]
                .find(&chunk_content)
                .map(|pos| current_pos + pos)
                .unwrap_or(current_pos);
            let end_pos = start_pos + chunk_content.len();

            chunks.push(DocumentChunk::new(
                document.id,
                chunk_content,
                index,
                start_pos,
                end_pos,
            ).with_metadata(document.metadata.clone()));

            current_pos = end_pos.saturating_sub(self.config.chunk_overlap);
        }

        chunks
    }
}

/// Sentence-based chunker
pub struct SentenceChunker {
    config: ChunkingConfig,
}

impl SentenceChunker {
    /// Create a new sentence chunker
    pub fn new(config: ChunkingConfig) -> Self {
        Self { config }
    }

    fn split_sentences(text: &str) -> Vec<&str> {
        let mut sentences = Vec::new();
        let mut start = 0;

        for (i, c) in text.char_indices() {
            if c == '.' || c == '!' || c == '?' {
                // Check if followed by space or end of text
                let next_idx = i + c.len_utf8();
                if next_idx >= text.len()
                    || text[next_idx..].starts_with(' ')
                    || text[next_idx..].starts_with('\n')
                {
                    let sentence = text[start..=i].trim();
                    if !sentence.is_empty() {
                        sentences.push(sentence);
                    }
                    start = next_idx;
                }
            }
        }

        // Add remaining text
        let remaining = text[start..].trim();
        if !remaining.is_empty() {
            sentences.push(remaining);
        }

        sentences
    }
}

impl Chunker for SentenceChunker {
    fn chunk(&self, document: &Document) -> Vec<DocumentChunk> {
        let sentences = Self::split_sentences(&document.content);
        let mut chunks = Vec::new();
        let mut current_chunk = String::new();
        let mut current_start = 0;
        let mut index = 0;

        for sentence in sentences {
            let potential_chunk = if current_chunk.is_empty() {
                sentence.to_string()
            } else {
                format!("{} {}", current_chunk, sentence)
            };

            if potential_chunk.len() <= self.config.chunk_size {
                current_chunk = potential_chunk;
            } else {
                if current_chunk.len() >= self.config.min_chunk_size {
                    let end = current_start + current_chunk.len();
                    chunks.push(DocumentChunk::new(
                        document.id,
                        current_chunk,
                        index,
                        current_start,
                        end,
                    ).with_metadata(document.metadata.clone()));
                    index += 1;
                    current_start = end;
                }
                current_chunk = sentence.to_string();
            }
        }

        // Add remaining chunk
        if current_chunk.len() >= self.config.min_chunk_size {
            let end = current_start + current_chunk.len();
            chunks.push(DocumentChunk::new(
                document.id,
                current_chunk,
                index,
                current_start,
                end,
            ).with_metadata(document.metadata.clone()));
        }

        chunks
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fixed_size_chunker() {
        let doc = Document::new("This is a test document. It has multiple sentences. We want to chunk it properly.");
        let chunker = FixedSizeChunker::new(ChunkingConfig::new(30).with_overlap(10).with_min_size(5));
        let chunks = chunker.chunk(&doc);

        assert!(!chunks.is_empty());
        for chunk in &chunks {
            assert!(chunk.content.len() <= 30 || chunks.len() == 1);
        }
    }

    #[test]
    fn test_recursive_text_chunker() {
        let doc = Document::new(
            "First paragraph with some content.\n\nSecond paragraph with more content.\n\nThird paragraph to test chunking."
        );
        let chunker = RecursiveTextChunker::new(ChunkingConfig::new(50).with_min_size(10));
        let chunks = chunker.chunk(&doc);

        assert!(!chunks.is_empty());
    }

    #[test]
    fn test_sentence_chunker() {
        let doc = Document::new(
            "This is sentence one. This is sentence two. This is sentence three. This is sentence four."
        );
        let chunker = SentenceChunker::new(ChunkingConfig::new(50).with_min_size(10));
        let chunks = chunker.chunk(&doc);

        assert!(!chunks.is_empty());
    }

    #[test]
    fn test_small_document() {
        let doc = Document::new("Small doc.");
        let chunker = RecursiveTextChunker::default_config();
        let chunks = chunker.chunk(&doc);

        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].content, "Small doc.");
    }
}
