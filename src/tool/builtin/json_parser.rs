//! JSON parser tool for manipulating JSON data

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::tool::traits::{Tool, ToolError, ToolResponse, ToolResult};

/// A tool for parsing and manipulating JSON data
pub struct JsonParser;

#[derive(Debug, Deserialize)]
struct JsonParserParams {
    operation: String,
    #[serde(default)]
    data: Option<Value>,
    #[serde(default)]
    json_string: Option<String>,
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    value: Option<Value>,
}

#[async_trait]
impl Tool for JsonParser {
    fn name(&self) -> &str {
        "json_parser"
    }

    fn description(&self) -> &str {
        "Parses, queries, and manipulates JSON data. Operations: parse, stringify, get, set, keys, values, merge"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "operation": {
                    "type": "string",
                    "enum": ["parse", "stringify", "get", "set", "keys", "values", "merge", "pretty"],
                    "description": "The operation to perform"
                },
                "data": {
                    "description": "JSON data to operate on"
                },
                "json_string": {
                    "type": "string",
                    "description": "JSON string to parse (for 'parse' operation)"
                },
                "path": {
                    "type": "string",
                    "description": "JSON path for get/set operations (e.g., 'users.0.name')"
                },
                "value": {
                    "description": "Value to set (for 'set' operation)"
                }
            },
            "required": ["operation"]
        })
    }

    async fn execute(&self, params: Value) -> ToolResult {
        let params: JsonParserParams = serde_json::from_value(params)
            .map_err(|e| ToolError::new(format!("Invalid parameters: {}", e)))?;

        match params.operation.as_str() {
            "parse" => {
                let json_str = params
                    .json_string
                    .ok_or_else(|| ToolError::new("json_string is required for parse"))?;
                let parsed: Value = serde_json::from_str(&json_str)
                    .map_err(|e| ToolError::new(format!("Invalid JSON: {}", e)))?;
                Ok(ToolResponse::json(parsed))
            }

            "stringify" => {
                let data = params
                    .data
                    .ok_or_else(|| ToolError::new("data is required for stringify"))?;
                let json_str = serde_json::to_string(&data)
                    .map_err(|e| ToolError::new(format!("Serialization error: {}", e)))?;
                Ok(ToolResponse::text(json_str))
            }

            "pretty" => {
                let data = params
                    .data
                    .ok_or_else(|| ToolError::new("data is required for pretty"))?;
                let json_str = serde_json::to_string_pretty(&data)
                    .map_err(|e| ToolError::new(format!("Serialization error: {}", e)))?;
                Ok(ToolResponse::text(json_str))
            }

            "get" => {
                let data = params
                    .data
                    .ok_or_else(|| ToolError::new("data is required for get"))?;
                let path = params
                    .path
                    .ok_or_else(|| ToolError::new("path is required for get"))?;

                let result = get_json_path(&data, &path);
                Ok(ToolResponse::json(result.cloned().unwrap_or(Value::Null)))
            }

            "set" => {
                let mut data = params
                    .data
                    .ok_or_else(|| ToolError::new("data is required for set"))?;
                let path = params
                    .path
                    .ok_or_else(|| ToolError::new("path is required for set"))?;
                let value = params
                    .value
                    .ok_or_else(|| ToolError::new("value is required for set"))?;

                set_json_path(&mut data, &path, value)?;
                Ok(ToolResponse::json(data))
            }

            "keys" => {
                let data = params
                    .data
                    .ok_or_else(|| ToolError::new("data is required for keys"))?;
                match data {
                    Value::Object(map) => {
                        let keys: Vec<&str> = map.keys().map(|s| s.as_str()).collect();
                        Ok(ToolResponse::success(keys))
                    }
                    _ => Ok(ToolResponse::error(ToolError::new(
                        "data must be an object for keys operation",
                    ))),
                }
            }

            "values" => {
                let data = params
                    .data
                    .ok_or_else(|| ToolError::new("data is required for values"))?;
                match data {
                    Value::Object(map) => {
                        let values: Vec<&Value> = map.values().collect();
                        Ok(ToolResponse::success(values))
                    }
                    _ => Ok(ToolResponse::error(ToolError::new(
                        "data must be an object for values operation",
                    ))),
                }
            }

            "merge" => {
                let data = params
                    .data
                    .ok_or_else(|| ToolError::new("data is required for merge"))?;
                let value = params
                    .value
                    .ok_or_else(|| ToolError::new("value is required for merge"))?;

                match (data, value) {
                    (Value::Object(mut a), Value::Object(b)) => {
                        for (k, v) in b {
                            a.insert(k, v);
                        }
                        Ok(ToolResponse::json(Value::Object(a)))
                    }
                    _ => Ok(ToolResponse::error(ToolError::new(
                        "both data and value must be objects for merge",
                    ))),
                }
            }

            op => Ok(ToolResponse::error(ToolError::new(format!(
                "Unknown operation: {}",
                op
            )))),
        }
    }

    fn tags(&self) -> Vec<&str> {
        vec!["json", "data", "safe"]
    }
}

/// Get a value at a JSON path (e.g., "users.0.name")
fn get_json_path<'a>(data: &'a Value, path: &str) -> Option<&'a Value> {
    let mut current = data;
    for part in path.split('.') {
        current = match current {
            Value::Object(map) => map.get(part)?,
            Value::Array(arr) => {
                let idx: usize = part.parse().ok()?;
                arr.get(idx)?
            }
            _ => return None,
        };
    }
    Some(current)
}

/// Set a value at a JSON path
fn set_json_path(data: &mut Value, path: &str, value: Value) -> Result<(), ToolError> {
    let parts: Vec<&str> = path.split('.').collect();
    if parts.is_empty() {
        return Err(ToolError::new("Empty path"));
    }

    let mut current = data;
    for (i, part) in parts.iter().enumerate() {
        let is_last = i == parts.len() - 1;

        if is_last {
            match current {
                Value::Object(map) => {
                    map.insert(part.to_string(), value);
                    return Ok(());
                }
                Value::Array(arr) => {
                    let idx: usize = part
                        .parse()
                        .map_err(|_| ToolError::new("Invalid array index"))?;
                    if idx < arr.len() {
                        arr[idx] = value;
                        return Ok(());
                    } else if idx == arr.len() {
                        arr.push(value);
                        return Ok(());
                    } else {
                        return Err(ToolError::new("Array index out of bounds"));
                    }
                }
                _ => return Err(ToolError::new("Cannot set value on non-container")),
            }
        } else {
            current = match current {
                Value::Object(map) => map
                    .get_mut(*part)
                    .ok_or_else(|| ToolError::new(format!("Path '{}' not found", part)))?,
                Value::Array(arr) => {
                    let idx: usize = part
                        .parse()
                        .map_err(|_| ToolError::new("Invalid array index"))?;
                    arr.get_mut(idx)
                        .ok_or_else(|| ToolError::new("Array index out of bounds"))?
                }
                _ => return Err(ToolError::new("Cannot traverse non-container")),
            };
        }
    }

    Err(ToolError::new("Failed to set value"))
}
