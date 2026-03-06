use async_trait::async_trait;
use crate::error::GraphError;

/// Persiste y recupera el estado del grafo.
/// El usuario decide el storage: Redis, Postgres, archivo, memoria, etc.
///
/// Casos de uso:
/// - Reanudar un grafo desde el último nodo completado
/// - Auditoría del estado en cada paso
/// - Recuperación ante fallos
#[async_trait]
pub trait Checkpointer<S>: Send + Sync
where
    S: Clone + Send + 'static,
{
    /// Guarda el estado asociado a un run_id y el nodo actual
    async fn save(&self, run_id: &str, node: &str, state: &S) -> Result<(), GraphError>;

    /// Recupera el último estado guardado para un run_id
    async fn load(&self, run_id: &str) -> Result<Option<(String, S)>, GraphError>;
}
