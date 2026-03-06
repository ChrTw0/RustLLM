/// Serialización al formato estándar OpenAI para mensajes.
/// Compartido por cualquier provider compatible con /v1/chat/completions:
/// OpenAI, OpenRouter, llama.cpp, Ollama, LM Studio, etc.
///
/// Referencia: https://platform.openai.com/docs/api-reference/chat
use serde::Serialize;
use crate::message::{Message, Role, ToolCallRef};

/// Mensaje serializable en formato OpenAI con soporte completo de tool calls
#[derive(Serialize)]
pub struct RequestMessage {
    pub role: String,
    /// None cuando el assistant emite tool calls (OpenAI espera null, no "")
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    /// Solo presente en mensajes assistant con tool calls
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    /// Solo presente en mensajes role=tool (resultado de una tool)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

#[derive(Serialize)]
pub struct ToolCall {
    pub id: String,
    pub r#type: String,
    pub function: ToolFunction,
}

#[derive(Serialize)]
pub struct ToolFunction {
    pub name: String,
    pub arguments: String,
}

fn role_to_str(role: &Role) -> &'static str {
    match role {
        Role::System    => "system",
        Role::User      => "user",
        Role::Assistant => "assistant",
        Role::Tool      => "tool",
    }
}

fn convert_tool_calls(refs: &[ToolCallRef]) -> Vec<ToolCall> {
    refs.iter().map(|tc| ToolCall {
        id: tc.id.clone(),
        r#type: tc.r#type.clone(),
        function: ToolFunction {
            name: tc.function.name.clone(),
            arguments: tc.function.arguments.clone(),
        },
    }).collect()
}

/// Convierte una lista de Message al formato JSON de OpenAI.
/// Maneja los cuatro casos según la spec:
///   - system / user          → role + content
///   - assistant sin tools    → role + content
///   - assistant con tools    → role + content=None + tool_calls
///   - tool (resultado)       → role + content + tool_call_id
pub fn to_request_messages(messages: &[Message]) -> Vec<RequestMessage> {
    messages.iter().map(|m| {
        let tool_calls = m.tool_calls.as_deref().map(convert_tool_calls);

        // Según la spec de OpenAI: content debe ser null cuando hay tool_calls
        let content = if tool_calls.is_some() && m.content.is_empty() {
            None
        } else {
            Some(m.content.clone())
        };

        RequestMessage {
            role: role_to_str(&m.role).to_string(),
            content,
            tool_calls,
            tool_call_id: m.tool_call_id.clone(),
        }
    }).collect()
}
