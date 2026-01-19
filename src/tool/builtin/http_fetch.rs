//! HTTP fetch tool for making web requests

use async_trait::async_trait;
use reqwest::Client;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::time::Duration;

use crate::tool::traits::{Tool, ToolError, ToolResponse, ToolResult};

/// A tool for making HTTP requests
pub struct HttpFetch {
    client: Client,
    /// Allowed domains (empty = all allowed)
    allowed_domains: Vec<String>,
    /// Maximum response size
    max_response_size: usize,
}

impl HttpFetch {
    /// Create a new HTTP fetch tool
    pub fn new() -> Self {
        let client = Client::builder()
            .timeout(Duration::from_secs(30))
            .build()
            .expect("Failed to create HTTP client");

        Self {
            client,
            allowed_domains: Vec::new(),
            max_response_size: 5 * 1024 * 1024, // 5MB
        }
    }

    /// Create with restricted domains
    pub fn with_allowed_domains(domains: Vec<String>) -> Self {
        let mut fetch = Self::new();
        fetch.allowed_domains = domains;
        fetch
    }

    /// Set maximum response size
    pub fn with_max_response_size(mut self, size: usize) -> Self {
        self.max_response_size = size;
        self
    }

    /// Check if a URL is allowed
    fn is_url_allowed(&self, url: &str) -> bool {
        if self.allowed_domains.is_empty() {
            return true;
        }

        if let Ok(parsed) = reqwest::Url::parse(url) {
            if let Some(host) = parsed.host_str() {
                return self
                    .allowed_domains
                    .iter()
                    .any(|d| host == d.as_str() || host.ends_with(&format!(".{}", d)));
            }
        }
        false
    }
}

impl Default for HttpFetch {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Deserialize)]
struct HttpFetchParams {
    url: String,
    #[serde(default = "default_method")]
    method: String,
    #[serde(default)]
    headers: Option<HashMap<String, String>>,
    #[serde(default)]
    body: Option<Value>,
    #[serde(default)]
    timeout_secs: Option<u64>,
}

fn default_method() -> String {
    "GET".to_string()
}

#[async_trait]
impl Tool for HttpFetch {
    fn name(&self) -> &str {
        "http_fetch"
    }

    fn description(&self) -> &str {
        "Makes HTTP requests to URLs. Supports GET, POST, PUT, DELETE methods with custom headers and body."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "The URL to fetch"
                },
                "method": {
                    "type": "string",
                    "enum": ["GET", "POST", "PUT", "DELETE", "PATCH", "HEAD"],
                    "description": "HTTP method (default: GET)"
                },
                "headers": {
                    "type": "object",
                    "description": "HTTP headers to send"
                },
                "body": {
                    "description": "Request body (for POST, PUT, PATCH)"
                },
                "timeout_secs": {
                    "type": "integer",
                    "description": "Request timeout in seconds"
                }
            },
            "required": ["url"]
        })
    }

    async fn execute(&self, params: Value) -> ToolResult {
        let params: HttpFetchParams = serde_json::from_value(params)
            .map_err(|e| ToolError::new(format!("Invalid parameters: {}", e)))?;

        // Security check
        if !self.is_url_allowed(&params.url) {
            return Ok(ToolResponse::error(
                ToolError::new("Access denied: domain not allowed").with_code("ACCESS_DENIED"),
            ));
        }

        // Build request
        let mut request = match params.method.to_uppercase().as_str() {
            "GET" => self.client.get(&params.url),
            "POST" => self.client.post(&params.url),
            "PUT" => self.client.put(&params.url),
            "DELETE" => self.client.delete(&params.url),
            "PATCH" => self.client.patch(&params.url),
            "HEAD" => self.client.head(&params.url),
            method => {
                return Ok(ToolResponse::error(ToolError::new(format!(
                    "Unsupported HTTP method: {}",
                    method
                ))));
            }
        };

        // Add headers
        if let Some(headers) = params.headers {
            for (key, value) in headers {
                request = request.header(&key, &value);
            }
        }

        // Add body
        if let Some(body) = params.body {
            request = request.json(&body);
        }

        // Set timeout
        if let Some(timeout) = params.timeout_secs {
            request = request.timeout(Duration::from_secs(timeout));
        }

        // Execute request
        let response = request
            .send()
            .await
            .map_err(|e| ToolError::retryable(format!("Request failed: {}", e)))?;

        let status = response.status();
        let headers: HashMap<String, String> = response
            .headers()
            .iter()
            .filter_map(|(k, v)| v.to_str().ok().map(|v| (k.to_string(), v.to_string())))
            .collect();

        // Get response body
        let body_bytes = response
            .bytes()
            .await
            .map_err(|e| ToolError::new(format!("Failed to read response: {}", e)))?;

        if body_bytes.len() > self.max_response_size {
            return Ok(ToolResponse::error(
                ToolError::new(format!(
                    "Response too large: {} bytes (max: {} bytes)",
                    body_bytes.len(),
                    self.max_response_size
                ))
                .with_code("RESPONSE_TOO_LARGE"),
            ));
        }

        // Try to parse as JSON, otherwise return as text
        let body: Value = if let Ok(json) = serde_json::from_slice(&body_bytes) {
            json
        } else {
            Value::String(String::from_utf8_lossy(&body_bytes).to_string())
        };

        let result = json!({
            "status": status.as_u16(),
            "status_text": status.canonical_reason().unwrap_or(""),
            "headers": headers,
            "body": body,
            "size_bytes": body_bytes.len()
        });

        if status.is_success() {
            Ok(ToolResponse::json(result))
        } else {
            Ok(ToolResponse::json(result).with_metadata("is_error_response", true))
        }
    }

    fn requires_confirmation(&self) -> bool {
        true // Network requests should require confirmation
    }

    fn tags(&self) -> Vec<&str> {
        vec!["http", "network", "fetch", "api"]
    }
}
