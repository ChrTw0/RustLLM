/// Eventos emitidos por Graph::stream_run durante la ejecución del grafo.
/// Eventos intermedios no llevan S — evita copias de memoria en cada paso.
/// El estado final llega una sola vez en Done { state }.
#[derive(Debug, Clone)]
pub enum GraphEvent<S> {
    /// Un nodo comenzó a ejecutarse
    NodeStarted { name: String },
    /// Token de texto emitido por un nodo que streamnea internamente
    Token { node: String, token: String },
    /// Un nodo terminó de ejecutarse
    NodeDone { name: String },
    /// Un guard evaluó una transición
    GuardFired { from: String, to: String },
    /// El checkpointer guardó estado
    CheckpointSaved { node: String },
    /// El grafo terminó — estado final disponible sin re-ejecutar
    Done { state: S },
}
