use async_trait::async_trait;
use crate::error::MemoryError;

/// Abstracción de memoria contextual.
/// El usuario decide la implementación: RAG, Redis, Postgres, archivo, etc.
///
/// - `search` se llama antes de ensamblar el prompt — recupera contexto relevante
/// - `store`  se llama después de responder   — persiste lo que el usuario decida
#[async_trait]
pub trait Memory: Send + Sync {
    async fn search(&self, query: &str, top_k: usize) -> Result<Vec<String>, MemoryError>;
    async fn store(&mut self, content: &str) -> Result<(), MemoryError>;
}
