//! Calculator tool for mathematical operations

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::tool::traits::{Tool, ToolError, ToolResponse, ToolResult};

/// A simple calculator tool
pub struct Calculator;

#[derive(Debug, Deserialize)]
struct CalculatorParams {
    operation: String,
    a: f64,
    b: f64,
}

#[async_trait]
impl Tool for Calculator {
    fn name(&self) -> &str {
        "calculator"
    }

    fn description(&self) -> &str {
        "Performs basic mathematical operations (add, subtract, multiply, divide, power, modulo)"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "operation": {
                    "type": "string",
                    "enum": ["add", "subtract", "multiply", "divide", "power", "modulo"],
                    "description": "The mathematical operation to perform"
                },
                "a": {
                    "type": "number",
                    "description": "The first operand"
                },
                "b": {
                    "type": "number",
                    "description": "The second operand"
                }
            },
            "required": ["operation", "a", "b"]
        })
    }

    async fn execute(&self, params: Value) -> ToolResult {
        let params: CalculatorParams = serde_json::from_value(params)
            .map_err(|e| ToolError::new(format!("Invalid parameters: {}", e)))?;

        let result = match params.operation.as_str() {
            "add" => params.a + params.b,
            "subtract" => params.a - params.b,
            "multiply" => params.a * params.b,
            "divide" => {
                if params.b == 0.0 {
                    return Ok(ToolResponse::error(ToolError::new("Division by zero")));
                }
                params.a / params.b
            }
            "power" => params.a.powf(params.b),
            "modulo" => {
                if params.b == 0.0 {
                    return Ok(ToolResponse::error(ToolError::new("Modulo by zero")));
                }
                params.a % params.b
            }
            op => {
                return Ok(ToolResponse::error(ToolError::new(format!(
                    "Unknown operation: {}",
                    op
                ))));
            }
        };

        Ok(ToolResponse::success(result))
    }

    fn tags(&self) -> Vec<&str> {
        vec!["math", "calculation", "safe"]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_add() {
        let calc = Calculator;
        let result = calc
            .execute(json!({"operation": "add", "a": 5, "b": 3}))
            .await
            .unwrap();
        assert!(result.is_success());
        assert_eq!(result.content, json!(8.0));
    }

    #[tokio::test]
    async fn test_divide_by_zero() {
        let calc = Calculator;
        let result = calc
            .execute(json!({"operation": "divide", "a": 5, "b": 0}))
            .await
            .unwrap();
        assert!(!result.is_success());
    }
}
