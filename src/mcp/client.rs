//! MCP Client implementation
//!
//! Connects to MCP servers via stdio transport.

use async_trait::async_trait;
use std::collections::HashMap;
use std::process::Stdio;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::{mpsc, oneshot, Mutex};

use crate::error::{Error, Result};
use crate::mcp::types::*;
use crate::tool::{Tool, ToolResponse, ToolResult};

/// MCP Client for communicating with MCP servers
pub struct McpClient {
    /// Client info
    client_info: ClientInfo,
    /// Connected servers
    servers: HashMap<String, McpServerConnection>,
    /// Request ID counter
    request_id: AtomicI64,
}

impl McpClient {
    /// Create a new MCP client
    pub fn new(name: impl Into<String>, version: impl Into<String>) -> Self {
        Self {
            client_info: ClientInfo {
                name: name.into(),
                version: version.into(),
            },
            servers: HashMap::new(),
            request_id: AtomicI64::new(1),
        }
    }

    fn next_id(&self) -> JsonRpcId {
        JsonRpcId::Number(self.request_id.fetch_add(1, Ordering::SeqCst))
    }

    /// Connect to an MCP server via stdio
    pub async fn connect_stdio(
        &mut self,
        name: impl Into<String>,
        command: impl Into<String>,
        args: Vec<String>,
        env: Option<HashMap<String, String>>,
    ) -> Result<()> {
        let name = name.into();
        let command = command.into();

        let mut cmd = Command::new(&command);
        cmd.args(&args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        if let Some(env_vars) = env {
            for (key, value) in env_vars {
                cmd.env(key, value);
            }
        }

        let mut child = cmd.spawn().map_err(|e| {
            Error::Mcp(format!("Failed to spawn MCP server '{}': {}", command, e))
        })?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| Error::Mcp("Failed to capture stdin".to_string()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| Error::Mcp("Failed to capture stdout".to_string()))?;

        let (tx, rx) = mpsc::channel(100);
        let pending: Arc<Mutex<HashMap<JsonRpcId, oneshot::Sender<JsonRpcResponse>>>> =
            Arc::new(Mutex::new(HashMap::new()));

        // Spawn reader task
        let pending_clone = pending.clone();
        let reader = BufReader::new(stdout);
        tokio::spawn(async move {
            let mut lines = reader.lines();
            while let Ok(Some(line)) = lines.next_line().await {
                if let Ok(response) = serde_json::from_str::<JsonRpcResponse>(&line) {
                    let mut pending = pending_clone.lock().await;
                    if let Some(sender) = pending.remove(&response.id) {
                        let _ = sender.send(response);
                    }
                }
            }
        });

        // Spawn writer task
        let stdin = Arc::new(Mutex::new(stdin));
        let stdin_clone = stdin.clone();
        tokio::spawn(async move {
            let mut rx = rx;
            while let Some(msg) = rx.recv().await {
                let (request, response_tx): (JsonRpcRequest, oneshot::Sender<JsonRpcResponse>) = msg;
                let mut stdin = stdin_clone.lock().await;
                let json = serde_json::to_string(&request).unwrap();
                if stdin.write_all(json.as_bytes()).await.is_ok()
                    && stdin.write_all(b"\n").await.is_ok()
                    && stdin.flush().await.is_ok()
                {
                    // Request sent successfully
                } else {
                    // Send error response
                    let _ = response_tx.send(JsonRpcResponse::error(
                        request.id,
                        JsonRpcError::internal_error("Failed to send request"),
                    ));
                }
            }
        });

        let connection = McpServerConnection {
            name: name.clone(),
            child: Some(child),
            sender: tx,
            pending,
            server_info: None,
            capabilities: None,
            tools: Vec::new(),
            resources: Vec::new(),
            prompts: Vec::new(),
        };

        self.servers.insert(name.clone(), connection);

        // Initialize the connection
        self.initialize(&name).await?;

        Ok(())
    }

    /// Initialize connection with a server
    async fn initialize(&mut self, server_name: &str) -> Result<()> {
        let init_params = InitializeParams {
            protocol_version: MCP_VERSION.to_string(),
            capabilities: ClientCapabilities::default(),
            client_info: self.client_info.clone(),
        };

        let result: InitializeResult = self
            .send_request(server_name, "initialize", Some(serde_json::to_value(init_params)?))
            .await?;

        if let Some(conn) = self.servers.get_mut(server_name) {
            conn.server_info = Some(result.server_info);
            conn.capabilities = Some(result.capabilities);
        }

        // Send initialized notification
        self.send_notification(server_name, "notifications/initialized", None)
            .await?;

        // Fetch available tools, resources, prompts
        self.refresh_tools(server_name).await?;
        self.refresh_resources(server_name).await?;
        self.refresh_prompts(server_name).await?;

        Ok(())
    }

    /// Send a JSON-RPC request
    async fn send_request<T: serde::de::DeserializeOwned>(
        &self,
        server_name: &str,
        method: &str,
        params: Option<serde_json::Value>,
    ) -> Result<T> {
        let conn = self
            .servers
            .get(server_name)
            .ok_or_else(|| Error::Mcp(format!("Server '{}' not connected", server_name)))?;

        let id = self.next_id();
        let mut request = JsonRpcRequest::new(id.clone(), method);
        if let Some(p) = params {
            request = request.with_params(p);
        }

        let (response_tx, response_rx) = oneshot::channel();

        // Store pending request
        conn.pending.lock().await.insert(id.clone(), response_tx);

        // Create a new sender for the writer task
        let (writer_tx, _) = oneshot::channel();

        // Send request through channel
        conn.sender
            .send((request.clone(), writer_tx))
            .await
            .map_err(|_| Error::Mcp("Failed to send request".to_string()))?;

        // Wait for response with timeout
        let response = tokio::time::timeout(
            std::time::Duration::from_secs(30),
            response_rx,
        )
        .await
        .map_err(|_| Error::Mcp("Request timed out".to_string()))?
        .map_err(|_| Error::Mcp("Response channel closed".to_string()))?;

        if let Some(error) = response.error {
            return Err(Error::Mcp(format!(
                "Server error {}: {}",
                error.code, error.message
            )));
        }

        let result = response
            .result
            .ok_or_else(|| Error::Mcp("Empty response".to_string()))?;

        serde_json::from_value(result).map_err(|e| Error::Mcp(format!("Invalid response: {}", e)))
    }

    /// Send a notification (no response expected)
    async fn send_notification(
        &self,
        server_name: &str,
        method: &str,
        params: Option<serde_json::Value>,
    ) -> Result<()> {
        let _conn = self
            .servers
            .get(server_name)
            .ok_or_else(|| Error::Mcp(format!("Server '{}' not connected", server_name)))?;

        let mut notification = JsonRpcNotification::new(method);
        if let Some(p) = params {
            notification = notification.with_params(p);
        }

        // Notifications don't expect a response
        // In a real implementation, we'd send via the connection
        let _ = notification;

        Ok(())
    }

    /// Refresh available tools from a server
    pub async fn refresh_tools(&mut self, server_name: &str) -> Result<()> {
        let result: ListToolsResult = self
            .send_request(server_name, "tools/list", None)
            .await
            .unwrap_or(ListToolsResult {
                tools: Vec::new(),
                next_cursor: None,
            });

        if let Some(conn) = self.servers.get_mut(server_name) {
            conn.tools = result.tools;
        }

        Ok(())
    }

    /// Refresh available resources from a server
    pub async fn refresh_resources(&mut self, server_name: &str) -> Result<()> {
        let result: ListResourcesResult = self
            .send_request(server_name, "resources/list", None)
            .await
            .unwrap_or(ListResourcesResult {
                resources: Vec::new(),
                next_cursor: None,
            });

        if let Some(conn) = self.servers.get_mut(server_name) {
            conn.resources = result.resources;
        }

        Ok(())
    }

    /// Refresh available prompts from a server
    pub async fn refresh_prompts(&mut self, server_name: &str) -> Result<()> {
        let result: ListPromptsResult = self
            .send_request(server_name, "prompts/list", None)
            .await
            .unwrap_or(ListPromptsResult {
                prompts: Vec::new(),
                next_cursor: None,
            });

        if let Some(conn) = self.servers.get_mut(server_name) {
            conn.prompts = result.prompts;
        }

        Ok(())
    }

    /// Get all available tools across all servers
    pub fn list_tools(&self) -> Vec<(&str, &McpTool)> {
        self.servers
            .iter()
            .flat_map(|(name, conn)| conn.tools.iter().map(move |t| (name.as_str(), t)))
            .collect()
    }

    /// Get all available resources across all servers
    pub fn list_resources(&self) -> Vec<(&str, &McpResource)> {
        self.servers
            .iter()
            .flat_map(|(name, conn)| conn.resources.iter().map(move |r| (name.as_str(), r)))
            .collect()
    }

    /// Get all available prompts across all servers
    pub fn list_prompts(&self) -> Vec<(&str, &McpPrompt)> {
        self.servers
            .iter()
            .flat_map(|(name, conn)| conn.prompts.iter().map(move |p| (name.as_str(), p)))
            .collect()
    }

    /// Call a tool on a specific server
    pub async fn call_tool(
        &self,
        server_name: &str,
        tool_name: &str,
        arguments: HashMap<String, serde_json::Value>,
    ) -> Result<CallToolResult> {
        let params = CallToolParams {
            name: tool_name.to_string(),
            arguments,
        };

        self.send_request(server_name, "tools/call", Some(serde_json::to_value(params)?))
            .await
    }

    /// Read a resource from a specific server
    pub async fn read_resource(&self, server_name: &str, uri: &str) -> Result<ReadResourceResult> {
        self.send_request(
            server_name,
            "resources/read",
            Some(serde_json::json!({"uri": uri})),
        )
        .await
    }

    /// Get a prompt from a specific server
    pub async fn get_prompt(
        &self,
        server_name: &str,
        prompt_name: &str,
        arguments: Option<HashMap<String, String>>,
    ) -> Result<GetPromptResult> {
        let params = serde_json::json!({
            "name": prompt_name,
            "arguments": arguments.unwrap_or_default()
        });

        self.send_request(server_name, "prompts/get", Some(params))
            .await
    }

    /// Disconnect from a server
    pub async fn disconnect(&mut self, server_name: &str) -> Result<()> {
        if let Some(mut conn) = self.servers.remove(server_name) {
            if let Some(mut child) = conn.child.take() {
                let _ = child.kill().await;
            }
        }
        Ok(())
    }

    /// Disconnect from all servers
    pub async fn disconnect_all(&mut self) -> Result<()> {
        let names: Vec<String> = self.servers.keys().cloned().collect();
        for name in names {
            self.disconnect(&name).await?;
        }
        Ok(())
    }

    /// Get connected server names
    pub fn server_names(&self) -> Vec<&str> {
        self.servers.keys().map(|s| s.as_str()).collect()
    }

    /// Get server info
    pub fn get_server_info(&self, server_name: &str) -> Option<&ServerInfo> {
        self.servers
            .get(server_name)
            .and_then(|c| c.server_info.as_ref())
    }
}

/// Connection to an MCP server
struct McpServerConnection {
    /// Server name
    name: String,
    /// Child process
    child: Option<Child>,
    /// Request sender
    sender: mpsc::Sender<(JsonRpcRequest, oneshot::Sender<JsonRpcResponse>)>,
    /// Pending requests
    pending: Arc<Mutex<HashMap<JsonRpcId, oneshot::Sender<JsonRpcResponse>>>>,
    /// Server info
    server_info: Option<ServerInfo>,
    /// Server capabilities
    capabilities: Option<ServerCapabilities>,
    /// Available tools
    tools: Vec<McpTool>,
    /// Available resources
    resources: Vec<McpResource>,
    /// Available prompts
    prompts: Vec<McpPrompt>,
}

/// Wrapper to use MCP tools as rsagentscope Tools
pub struct McpToolWrapper {
    client: Arc<Mutex<McpClient>>,
    server_name: String,
    tool: McpTool,
}

impl McpToolWrapper {
    /// Create a new MCP tool wrapper
    pub fn new(client: Arc<Mutex<McpClient>>, server_name: String, tool: McpTool) -> Self {
        Self {
            client,
            server_name,
            tool,
        }
    }
}

#[async_trait]
impl Tool for McpToolWrapper {
    fn name(&self) -> &str {
        &self.tool.name
    }

    fn description(&self) -> &str {
        self.tool.description.as_deref().unwrap_or("")
    }

    fn parameters_schema(&self) -> serde_json::Value {
        self.tool.input_schema.clone()
    }

    async fn execute(&self, params: serde_json::Value) -> ToolResult {
        let arguments: HashMap<String, serde_json::Value> = if let Some(obj) = params.as_object() {
            obj.iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect()
        } else {
            HashMap::new()
        };

        let client = self.client.lock().await;
        match client
            .call_tool(&self.server_name, &self.tool.name, arguments)
            .await
        {
            Ok(result) => {
                if result.is_error {
                    let error_text = result
                        .content
                        .iter()
                        .filter_map(|c| match c {
                            ToolContent::Text { text } => Some(text.as_str()),
                            _ => None,
                        })
                        .collect::<Vec<_>>()
                        .join("\n");
                    Err(crate::tool::ToolError::new(error_text))
                } else {
                    let text = result
                        .content
                        .iter()
                        .filter_map(|c| match c {
                            ToolContent::Text { text } => Some(text.clone()),
                            _ => None,
                        })
                        .collect::<Vec<_>>()
                        .join("\n");
                    Ok(ToolResponse::text(text))
                }
            }
            Err(e) => Err(crate::tool::ToolError::new(e.to_string())),
        }
    }
}
