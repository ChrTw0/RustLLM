use async_trait::async_trait;
use serde_json::Value;
use llm_providers::LocalProvider;
use llm_graph::reactive::Agent;
use llm_graph::reactive::tool::{Tool, ToolError, ToolResult};
use llm_runtime::Runtime;

struct CalculatorTool;

#[async_trait]
impl Tool for CalculatorTool {
    fn name(&self) -> &str { "calculate" }

    fn description(&self) -> &str {
        "Evaluates a simple math expression. Use this when the user asks for calculations."
    }

    fn parameters_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "A math expression, e.g. '1234 * 5678'"
                }
            },
            "required": ["expression"]
        })
    }

    async fn execute(&self, arguments: Value) -> Result<ToolResult, ToolError> {
        let expr = arguments["expression"]
            .as_str()
            .ok_or_else(|| ToolError::InvalidArgs("missing 'expression'".to_string()))?;

        let result = eval_simple(expr)
            .ok_or_else(|| ToolError::Execution(format!("Could not evaluate: {expr}")))?;

        Ok(ToolResult {
            tool_name: "calculate".to_string(),
            output: result.to_string(),
            success: true,
        })
    }
}

fn eval_simple(expr: &str) -> Option<f64> {
    let expr = expr.trim();
    for op in ['+', '-', '*', '/'] {
        if let Some(pos) = expr.rfind(op) {
            let left: f64  = expr[..pos].trim().parse().ok()?;
            let right: f64 = expr[pos + 1..].trim().parse().ok()?;
            return Some(match op {
                '+' => left + right,
                '-' => left - right,
                '*' => left * right,
                '/' => left / right,
                _   => return None,
            });
        }
    }
    None
}

#[tokio::main]
async fn main() {
    let provider = LocalProvider::new("http://localhost:8080", "qwen3");

    let agent = Agent::new(
        Box::new(provider),
        "You are a helpful assistant. When the user asks for a calculation, \
         always use the 'calculate' tool instead of computing it yourself.",
        "qwen3",
    )
    .with_tool(Box::new(CalculatorTool))
    .with_max_turns(5);

    let mut rt = Runtime::new(agent);

    let question = "What is 1234 * 5678?";
    println!("User: {question}\n");

    match rt.invoke(question).await {
        Ok(response) => {
            println!("Agent: {}", response.content);
            println!("\n--- turns: {} ---", response.turns);
        }
        Err(e) => eprintln!("Error: {e}"),
    }
}
