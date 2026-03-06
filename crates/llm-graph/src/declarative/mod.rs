pub mod checkpoint;
pub mod edge;
pub mod event;
pub mod guard;
pub mod node;
pub mod state;

use std::collections::HashMap;
use std::sync::Arc;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use llm_core::EventStream;
use crate::error::GraphError;
use edge::Edge;
use event::GraphEvent;
use guard::{Guard, GuardDecision};
use node::Node;
use state::StateMerge;
use checkpoint::Checkpointer;

/// Grafo declarativo de ejecución.
/// S es el tipo de estado que fluye entre nodos — debe ser Clone + Send.
/// El usuario define nodos, edges, guards y la estrategia de merge.
pub struct Graph<S>
where
    S: Clone + Send + 'static,
{
    nodes:        HashMap<String, Arc<dyn Node<S>>>,
    edges:        Arc<Vec<Edge<S>>>,   // Arc para poder clonar en stream_run sin mover Fn
    guards:       Vec<Arc<dyn Guard<S>>>,
    merger:       Arc<dyn StateMerge<S>>,
    checkpointer: Option<Arc<dyn Checkpointer<S>>>,
    entry:        Option<String>,
    end:          Option<String>,
}

impl<S: Clone + Send + 'static> Graph<S> {
    pub fn new(merger: Box<dyn StateMerge<S>>) -> Self {
        Self {
            nodes:        HashMap::new(),
            edges:        Arc::new(vec![]),
            guards:       vec![],
            merger:       Arc::from(merger),
            checkpointer: None,
            entry:        None,
            end:          None,
        }
    }

    pub fn with_node(mut self, node: Box<dyn Node<S>>) -> Self {
        self.nodes.insert(node.name().to_string(), Arc::from(node));
        self
    }

    pub fn with_edge(mut self, edge: Edge<S>) -> Self {
        Arc::get_mut(&mut self.edges)
            .expect("cannot add edge after sharing graph")
            .push(edge);
        self
    }

    pub fn with_guard(mut self, guard: Box<dyn Guard<S>>) -> Self {
        self.guards.push(Arc::from(guard));
        self
    }

    pub fn with_checkpointer(mut self, checkpointer: Box<dyn Checkpointer<S>>) -> Self {
        self.checkpointer = Some(Arc::from(checkpointer));
        self
    }

    pub fn with_entry(mut self, node_name: impl Into<String>) -> Self {
        self.entry = Some(node_name.into());
        self
    }

    pub fn with_end(mut self, node_name: impl Into<String>) -> Self {
        self.end = Some(node_name.into());
        self
    }

    /// Ejecuta el grafo emitiendo GraphEvent en tiempo real.
    /// Nodos que implementan set_event_sender pueden emitir Token events.
    /// El stream termina con GraphEvent::Done o un error.
    pub fn stream_run(&self, initial_state: S) -> EventStream<GraphEvent<S>, GraphError> {
        let (tx, rx) = mpsc::channel(128);
        let tx = Arc::new(tx);

        let nodes        = self.nodes.clone();
        let edges        = Arc::clone(&self.edges);
        let guards       = self.guards.clone();
        let merger       = Arc::clone(&self.merger);
        let checkpointer = self.checkpointer.clone();
        let entry        = self.entry.clone();
        let end          = self.end.clone();

        tokio::spawn(async move {
            let entry = match entry.as_deref() {
                Some(e) => e.to_string(),
                None => {
                    let _ = tx.send(Err(GraphError::NoEntryNode)).await;
                    return;
                }
            };

            let end = end.as_deref().unwrap_or("__end__").to_string();
            let mut current_node = entry;
            let mut state = initial_state;

            loop {
                if current_node == end {
                    let _ = tx.send(Ok(GraphEvent::Done { state })).await;
                    return;
                }

                let node = match nodes.get(&current_node) {
                    Some(n) => Arc::clone(n),
                    None => {
                        let _ = tx.send(Err(GraphError::NodeNotFound {
                            name: current_node.clone(),
                        })).await;
                        return;
                    }
                };

                // Inyectar sender — nodos streaming lo usan para emitir Token events
                node.set_event_sender(Arc::clone(&tx));

                let _ = tx.send(Ok(GraphEvent::NodeStarted { name: current_node.clone() })).await;

                let new_state = match node.run(state.clone()).await {
                    Ok(s) => s,
                    Err(e) => {
                        let _ = tx.send(Err(GraphError::NodeFailed {
                            name:   current_node.clone(),
                            reason: e.to_string(),
                        })).await;
                        return;
                    }
                };

                let _ = tx.send(Ok(GraphEvent::NodeDone { name: current_node.clone() })).await;

                state = merger.merge(state, new_state);

                let next_node = match edges.iter().find(|e| e.from_node() == current_node) {
                    Some(e) => e.resolve(&state),
                    None => {
                        let _ = tx.send(Err(GraphError::InvalidEdge {
                            from: current_node.clone(),
                            to:   "(none)".to_string(),
                        })).await;
                        return;
                    }
                };

                for guard in &guards {
                    state = match guard.check(&current_node, &next_node, state.clone()).await {
                        GuardDecision::Continue     => state,
                        GuardDecision::Modify(s)    => s,
                        GuardDecision::Halt(reason) => {
                            let _ = tx.send(Err(GraphError::HaltedByGuard {
                                node: current_node.clone(),
                                reason,
                            })).await;
                            return;
                        }
                    };
                }

                let _ = tx.send(Ok(GraphEvent::GuardFired {
                    from: current_node.clone(),
                    to:   next_node.clone(),
                })).await;

                if let Some(cp) = &checkpointer {
                    if let Err(e) = cp.save("default", &next_node, &state).await {
                        let _ = tx.send(Err(e)).await;
                        return;
                    }
                    let _ = tx.send(Ok(GraphEvent::CheckpointSaved {
                        node: next_node.clone(),
                    })).await;
                }

                current_node = next_node;
            }
        });

        Box::pin(ReceiverStream::new(rx))
    }

    /// Ejecuta el grafo desde el nodo entry con el estado inicial dado.
    /// Devuelve el estado final al llegar al nodo end.
    pub async fn run(&self, initial_state: S) -> Result<S, GraphError> {
        let entry = self.entry.as_deref()
            .ok_or(GraphError::NoEntryNode)?;

        let end = self.end.as_deref().unwrap_or("__end__");

        let mut current_node = entry.to_string();
        let mut state = initial_state;

        loop {
            if current_node == end {
                return Ok(state);
            }

            let node = self.nodes.get(&current_node)
                .ok_or_else(|| GraphError::NodeNotFound { name: current_node.clone() })?;

            let new_state = node.run(state.clone()).await
                .map_err(|e| GraphError::NodeFailed {
                    name:   current_node.clone(),
                    reason: e.to_string(),
                })?;

            state = self.merger.merge(state, new_state);

            let next_node = self.edges.iter()
                .find(|e| e.from_node() == current_node)
                .map(|e| e.resolve(&state))
                .ok_or_else(|| GraphError::InvalidEdge {
                    from: current_node.clone(),
                    to:   "(none)".to_string(),
                })?;

            for guard in &self.guards {
                state = match guard.check(&current_node, &next_node, state.clone()).await {
                    GuardDecision::Continue      => state,
                    GuardDecision::Modify(s)     => s,
                    GuardDecision::Halt(reason)  => return Err(GraphError::HaltedByGuard {
                        node: current_node.clone(),
                        reason,
                    }),
                };
            }

            if let Some(cp) = &self.checkpointer {
                cp.save("default", &next_node, &state).await?;
            }

            current_node = next_node;
        }
    }
}
