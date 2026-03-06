use thiserror::Error;
use llm_core::LlmError;

#[derive(Debug, Error)]
pub enum RagError {
    #[error("Embedding failed for model '{model}': {reason}")]
    EmbeddingFailed { model: String, reason: String },

    #[error("Failed to insert document '{document_id}' into store: {reason}")]
    StoreInsertFailed { document_id: String, reason: String },

    #[error("Chunker produced no output for document '{document_id}'")]
    ChunkerNoOutput { document_id: String },

    #[error("No results found for query: '{query}'")]
    NoResultsFound { query: String },

    #[error("Reranker failed: {reason}")]
    RerankerFailed { reason: String },

    /// Errores que provienen del LLM provider (HTTP, API, parse)
    #[error("LLM provider error: {0}")]
    ProviderError(#[from] LlmError),

    /// Falló la indexación de un documento
    #[error("Index failed for document '{document_id}': {reason}")]
    IndexFailed { document_id: String, reason: String },

    /// Falló la consulta sobre documentos indexados
    #[error("Query failed: {reason}")]
    QueryFailed { reason: String },
}
