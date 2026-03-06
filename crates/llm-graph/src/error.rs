use thiserror::Error;
use llm_core::LlmError;

#[derive(Debug, Error)]
pub enum MemoryError {
    #[error("Memory search failed: {reason}")]
    SearchFailed { reason: String },

    #[error("Memory store failed: {reason}")]
    StoreFailed { reason: String },
}

#[derive(Debug, Error)]
pub enum GraphError {
    #[error("Agent reached maximum turns limit of {limit}")]
    MaxTurnsReached { limit: usize },

    #[error("Tool '{name}' not found in registry")]
    ToolNotFound { name: String },

    #[error("Tool '{name}' execution failed: {reason}")]
    ToolExecutionFailed { name: String, reason: String },

    #[error("Stream was interrupted: {reason}")]
    StreamInterrupted { reason: String },

    /// Errores que provienen del LLM provider (HTTP, API, parse)
    #[error("LLM provider error: {0}")]
    ProviderError(#[from] LlmError),

    /// Errores que provienen de la capa de memoria (search o store)
    #[error("Memory error: {0}")]
    MemoryError(#[from] MemoryError),

    // ── Declarative graph ───────────────────────────────────────────────────

    #[error("Node '{name}' not found in graph")]
    NodeNotFound { name: String },

    #[error("Node '{name}' execution failed: {reason}")]
    NodeFailed { name: String, reason: String },

    #[error("Edge from '{from}' to '{to}' is invalid")]
    InvalidEdge { from: String, to: String },

    #[error("Graph has no entry node defined")]
    NoEntryNode,

    #[error("Graph execution halted by guard at '{node}': {reason}")]
    HaltedByGuard { node: String, reason: String },

    #[error("Checkpointer failed: {reason}")]
    CheckpointFailed { reason: String },

    #[error("Graph cycle detected at node '{node}'")]
    CycleDetected { node: String },
}
