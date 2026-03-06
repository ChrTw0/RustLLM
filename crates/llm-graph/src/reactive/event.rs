use crate::reactive::tool::ToolResult;

/// Eventos emitidos por el agente durante su ejecución.
/// El llamador consume este stream y decide qué hacer con cada evento.
#[derive(Debug)]
pub enum AgentEvent {
    /// Token de texto generado por el LLM en tiempo real
    Token(String),

    /// El LLM decidió llamar una tool
    ToolStart {
        name: String,
        arguments: String,
    },

    /// La tool terminó de ejecutarse
    ToolEnd(ToolResult),

    /// El agente terminó — respuesta final completa
    Done {
        content: String,
        turns: usize,
    },
}
