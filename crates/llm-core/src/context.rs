use crate::message::Message;

/// Contrato para ensamblar el array de mensajes que se envía al LLM.
/// El usuario puede implementar su propia estrategia de ensamblado:
/// formato XML, JSON estructurado, inyección de memoria, etc.
pub trait ContextAssembler: Send + Sync {
    fn assemble(&self, user_message: &str, history: &[Message], system_prompt: &str, memory_context: &[String]) -> Vec<Message>;
}
