//! File reader tool for reading files

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{json, Value};
use std::path::PathBuf;

use crate::tool::traits::{Tool, ToolError, ToolResponse, ToolResult};

/// A tool for reading files from the filesystem
pub struct FileReader {
    /// Allowed directories (empty = all allowed, but still restricted)
    allowed_dirs: Vec<PathBuf>,
    /// Maximum file size to read (in bytes)
    max_size: usize,
}

impl FileReader {
    /// Create a new file reader with no restrictions
    pub fn new() -> Self {
        Self {
            allowed_dirs: Vec::new(),
            max_size: 10 * 1024 * 1024, // 10MB default
        }
    }

    /// Create with restricted directories
    pub fn with_allowed_dirs(dirs: Vec<PathBuf>) -> Self {
        Self {
            allowed_dirs: dirs,
            max_size: 10 * 1024 * 1024,
        }
    }

    /// Set maximum file size
    pub fn with_max_size(mut self, max_size: usize) -> Self {
        self.max_size = max_size;
        self
    }

    /// Check if a path is allowed
    fn is_path_allowed(&self, path: &PathBuf) -> bool {
        if self.allowed_dirs.is_empty() {
            return true;
        }

        let canonical = match path.canonicalize() {
            Ok(p) => p,
            Err(_) => return false,
        };

        self.allowed_dirs.iter().any(|dir| {
            if let Ok(allowed) = dir.canonicalize() {
                canonical.starts_with(allowed)
            } else {
                false
            }
        })
    }
}

impl Default for FileReader {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Deserialize)]
struct FileReaderParams {
    path: String,
    #[serde(default)]
    encoding: Option<String>,
    #[serde(default)]
    lines: Option<usize>,
    #[serde(default)]
    offset: Option<usize>,
}

#[async_trait]
impl Tool for FileReader {
    fn name(&self) -> &str {
        "file_reader"
    }

    fn description(&self) -> &str {
        "Reads the contents of a file from the filesystem. Can read text files with optional line limits."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "The path to the file to read"
                },
                "encoding": {
                    "type": "string",
                    "description": "Text encoding (default: utf-8)"
                },
                "lines": {
                    "type": "integer",
                    "description": "Maximum number of lines to read"
                },
                "offset": {
                    "type": "integer",
                    "description": "Line offset to start reading from"
                }
            },
            "required": ["path"]
        })
    }

    async fn execute(&self, params: Value) -> ToolResult {
        let params: FileReaderParams = serde_json::from_value(params)
            .map_err(|e| ToolError::new(format!("Invalid parameters: {}", e)))?;

        let path = PathBuf::from(&params.path);

        // Security check
        if !self.is_path_allowed(&path) {
            return Ok(ToolResponse::error(
                ToolError::new("Access denied: path not in allowed directories")
                    .with_code("ACCESS_DENIED"),
            ));
        }

        // Check if file exists
        if !path.exists() {
            return Ok(ToolResponse::error(
                ToolError::new(format!("File not found: {}", params.path)).with_code("NOT_FOUND"),
            ));
        }

        // Check file size
        let metadata = tokio::fs::metadata(&path)
            .await
            .map_err(|e| ToolError::new(format!("Cannot read file metadata: {}", e)))?;

        if metadata.len() > self.max_size as u64 {
            return Ok(ToolResponse::error(
                ToolError::new(format!(
                    "File too large: {} bytes (max: {} bytes)",
                    metadata.len(),
                    self.max_size
                ))
                .with_code("FILE_TOO_LARGE"),
            ));
        }

        // Read file
        let content = tokio::fs::read_to_string(&path)
            .await
            .map_err(|e| ToolError::new(format!("Cannot read file: {}", e)))?;

        // Apply line limits if specified
        let result = if params.lines.is_some() || params.offset.is_some() {
            let lines: Vec<&str> = content.lines().collect();
            let offset = params.offset.unwrap_or(0);
            let limit = params.lines.unwrap_or(lines.len());

            let selected: Vec<&str> = lines.iter().skip(offset).take(limit).cloned().collect();

            json!({
                "content": selected.join("\n"),
                "total_lines": lines.len(),
                "returned_lines": selected.len(),
                "offset": offset
            })
        } else {
            json!({
                "content": content,
                "size_bytes": metadata.len()
            })
        };

        Ok(ToolResponse::json(result))
    }

    fn requires_confirmation(&self) -> bool {
        true // File operations should require confirmation
    }

    fn tags(&self) -> Vec<&str> {
        vec!["file", "io", "read"]
    }
}
