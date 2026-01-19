//! Clock tool for time operations

use async_trait::async_trait;
use chrono::{Local, Utc};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::tool::traits::{Tool, ToolError, ToolResponse, ToolResult};

/// A tool for getting current time and date
pub struct Clock;

#[derive(Debug, Deserialize)]
struct ClockParams {
    #[serde(default)]
    timezone: Option<String>,
    #[serde(default = "default_format")]
    format: String,
}

fn default_format() -> String {
    "iso".to_string()
}

#[async_trait]
impl Tool for Clock {
    fn name(&self) -> &str {
        "clock"
    }

    fn description(&self) -> &str {
        "Gets the current date and time. Can return in different formats (iso, unix, human)."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "timezone": {
                    "type": "string",
                    "description": "Timezone: 'utc' or 'local'. Defaults to 'utc'."
                },
                "format": {
                    "type": "string",
                    "enum": ["iso", "unix", "human", "date", "time"],
                    "description": "Output format. Defaults to 'iso'."
                }
            }
        })
    }

    async fn execute(&self, params: Value) -> ToolResult {
        let params: ClockParams = serde_json::from_value(params)
            .map_err(|e| ToolError::new(format!("Invalid parameters: {}", e)))?;

        let use_local = params
            .timezone
            .as_ref()
            .map(|tz| tz.to_lowercase() == "local")
            .unwrap_or(false);

        let now_utc = Utc::now();
        let now_local = Local::now();

        let result = match params.format.as_str() {
            "iso" => {
                if use_local {
                    json!({
                        "datetime": now_local.to_rfc3339(),
                        "timezone": "local"
                    })
                } else {
                    json!({
                        "datetime": now_utc.to_rfc3339(),
                        "timezone": "UTC"
                    })
                }
            }
            "unix" => {
                json!({
                    "timestamp": now_utc.timestamp(),
                    "timestamp_millis": now_utc.timestamp_millis()
                })
            }
            "human" => {
                if use_local {
                    json!({
                        "datetime": now_local.format("%A, %B %d, %Y at %I:%M:%S %p").to_string(),
                        "timezone": "local"
                    })
                } else {
                    json!({
                        "datetime": now_utc.format("%A, %B %d, %Y at %H:%M:%S UTC").to_string(),
                        "timezone": "UTC"
                    })
                }
            }
            "date" => {
                if use_local {
                    json!({
                        "date": now_local.format("%Y-%m-%d").to_string()
                    })
                } else {
                    json!({
                        "date": now_utc.format("%Y-%m-%d").to_string()
                    })
                }
            }
            "time" => {
                if use_local {
                    json!({
                        "time": now_local.format("%H:%M:%S").to_string()
                    })
                } else {
                    json!({
                        "time": now_utc.format("%H:%M:%S").to_string()
                    })
                }
            }
            format => {
                return Ok(ToolResponse::error(ToolError::new(format!(
                    "Unknown format: {}",
                    format
                ))));
            }
        };

        Ok(ToolResponse::json(result))
    }

    fn tags(&self) -> Vec<&str> {
        vec!["time", "date", "safe"]
    }
}
