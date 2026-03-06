use std::sync::Arc;
use async_trait::async_trait;
use tokio::sync::mpsc::Sender;
use crate::error::GraphError;
use crate::declarative::event::GraphEvent;

/// Unidad de trabajo en un grafo declarativo.
/// Recibe el estado actual, lo transforma, y devuelve el nuevo estado.
/// S debe ser Clone + Send — el grafo puede necesitar copiar el estado entre nodos.
#[async_trait]
pub trait Node<S>: Send + Sync
where
    S: Clone + Send + 'static,
{
    /// Identificador único del nodo en el grafo
    fn name(&self) -> &str;

    /// Ejecuta la lógica del nodo y devuelve el estado modificado
    async fn run(&self, state: S) -> Result<S, GraphError>;

    /// Opcional — llamado por Graph::stream_run antes de run().
    /// Nodos que quieren emitir tokens sobreescriben este método y guardan el sender.
    /// Por defecto no hace nada — nodos sin streaming no necesitan implementarlo.
    fn set_event_sender(&self, _tx: Arc<Sender<Result<GraphEvent<S>, GraphError>>>) {}
}
