use llm_core::Message;
use crate::context::ContextAssembler;

/// Implementación por defecto del ensamblado de contexto.
/// Estrategia: system prompt + historial + mensaje actual del usuario.
/// Para cambiar el formato, implementa ContextAssembler y pásalo con with_context_assembler().
#[derive(Clone)]
pub struct DefaultContextAssembler;

impl ContextAssembler for DefaultContextAssembler {
    fn assemble(&self, user_message: &str, history: &[Message], system_prompt: &str, memory_context: &[String]) -> Vec<Message> {
        let system = if memory_context.is_empty() {
            system_prompt.to_string()
        } else {
            format!("{system_prompt}\n\n## Relevant Context\n{}", memory_context.join("\n\n"))
        };

        let mut messages = vec![Message::system(system)];

        for msg in history {
            messages.push(msg.clone());
        }

        messages.push(Message::user(user_message));

        messages
    }
}
