/// Define cómo se mergea el estado entre nodos.
/// Separado del estado mismo — el usuario puede cambiar la estrategia
/// sin modificar la definición de S (SRP).
///
/// Implementaciones posibles:
/// - `ReplaceState`  → el update reemplaza completamente el estado actual
/// - `AppendState`   → acumula (útil para Vec<Message>, logs, etc.)
/// - Custom          → lógica de merge específica del dominio
pub trait StateMerge<S>: Send + Sync {
    fn merge(&self, current: S, update: S) -> S;
}

/// Estrategia por defecto: el update reemplaza al estado actual.
pub struct ReplaceState;

impl<S: Send + Sync> StateMerge<S> for ReplaceState {
    fn merge(&self, _current: S, update: S) -> S {
        update
    }
}
