use async_trait::async_trait;

/// Decisión que toma un Guard al interceptar la transición entre nodos.
pub enum GuardDecision<S> {
    /// Dejar pasar — el estado continúa sin cambios
    Continue,

    /// Modificar el estado antes de continuar al siguiente nodo
    Modify(S),

    /// Detener la ejecución del grafo con una razón
    Halt(String),
}

/// Intercepta la transición entre nodos.
/// Se ejecuta después de que `from` termina y antes de que `to` comience.
///
/// Casos de uso:
/// - Validar que el estado cumple condiciones antes de continuar
/// - Modificar el estado en tránsito
/// - Human-in-the-loop: implementar un Guard que espera aprobación externa
/// - Logging y auditoría de transiciones
#[async_trait]
pub trait Guard<S>: Send + Sync
where
    S: Clone + Send + 'static,
{
    async fn check(&self, from: &str, to: &str, state: S) -> GuardDecision<S>;
}
