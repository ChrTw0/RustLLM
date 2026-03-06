use std::sync::Arc;
use async_trait::async_trait;
use serde_json::Value;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ToolError {
    #[error("Tool execution failed: {0}")]
    Execution(String),
    #[error("Invalid arguments: {0}")]
    InvalidArgs(String),
}

/// Resultado de ejecutar una tool
#[derive(Debug, Clone)]
pub struct ToolResult {
    pub tool_name: String,
    pub output: String,
    pub success: bool,
}

/// Una tool call detectada en el stream del LLM
#[derive(Debug, Clone)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

/// Trait que toda tool debe implementar.
/// Solo responsabilidad: dado un input JSON, retornar un resultado.
#[async_trait]
pub trait Tool: Send + Sync {
    /// Nombre único de la tool — el LLM la invoca por este nombre
    fn name(&self) -> &str;

    /// Descripción que se inyecta al system prompt para que el LLM sepa cuándo usarla
    fn description(&self) -> &str;

    /// Schema JSON de los argumentos esperados (OpenAI function calling format)
    fn parameters_schema(&self) -> Value;

    /// Ejecuta la tool con los argumentos dados
    async fn execute(&self, arguments: Value) -> Result<ToolResult, ToolError>;
}

/// Registry de tools disponibles para el agente.
/// Usa Arc<dyn Tool> internamente para ser Clone sin costo.
#[derive(Clone)]
pub struct ToolRegistry {
    tools: Vec<Arc<dyn Tool>>,
}

impl ToolRegistry {
    pub fn new() -> Self {
        Self { tools: vec![] }
    }

    pub fn register(mut self, tool: Box<dyn Tool>) -> Self {
        self.tools.push(Arc::from(tool));
        self
    }

    /// Agrega una tool mutando el registry — usado durante el build con Arc::get_mut
    pub fn push(&mut self, tool: Box<dyn Tool>) {
        self.tools.push(Arc::from(tool));
    }

    pub fn get(&self, name: &str) -> Option<&dyn Tool> {
        self.tools.iter().find(|t| t.name() == name).map(|t| t.as_ref())
    }

    /// Genera el JSON de tools para incluir en el request al LLM
    pub fn to_json(&self) -> Value {
        let tools: Vec<Value> = self.tools.iter().map(|t| {
            serde_json::json!({
                "type": "function",
                "function": {
                    "name": t.name(),
                    "description": t.description(),
                    "parameters": t.parameters_schema(),
                }
            })
        }).collect();
        serde_json::json!(tools)
    }

    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }
}

impl Default for ToolRegistry {
    fn default() -> Self {
        Self::new()
    }
}

/// Abstracción de ejecución de tools.
/// Permite intercambiar la estrategia de ejecución sin tocar el loop del agente.
///
/// Implementaciones posibles:
/// - `DirectExecutor`    → ejecución directa en el mismo proceso (default)
/// - `SandboxedExecutor` → ejecución aislada (proceso separado, WASM, etc.)
#[async_trait]
pub trait ToolExecutor: Send + Sync {
    async fn execute(&self, call: ToolCall, registry: &ToolRegistry) -> ToolResult;
}

/// Ejecución directa — implementación por defecto.
pub struct DirectExecutor;

#[async_trait]
impl ToolExecutor for DirectExecutor {
    async fn execute(&self, call: ToolCall, registry: &ToolRegistry) -> ToolResult {
        match registry.get(&call.name) {
            Some(tool) => tool.execute(call.arguments.clone()).await
                .unwrap_or_else(|e| ToolResult {
                    tool_name: call.name.clone(),
                    output: format!("Error: {e}"),
                    success: false,
                }),
            None => ToolResult {
                tool_name: call.name.clone(),
                output: format!("Tool '{}' not found", call.name),
                success: false,
            },
        }
    }
}
