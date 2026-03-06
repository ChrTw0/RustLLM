use crate::embedding::{EmbeddingProvider, EmbeddingRequest};
use crate::error::RagError;
use crate::store::{SearchResult, VectorStore};

pub struct Retriever<'a> {
    pub embedder: &'a dyn EmbeddingProvider,
    pub store: &'a dyn VectorStore,
    pub embed_model: String,
    pub top_k: usize,
}

impl<'a> Retriever<'a> {
    pub fn new(
        embedder: &'a dyn EmbeddingProvider,
        store: &'a dyn VectorStore,
        embed_model: impl Into<String>,
        top_k: usize,
    ) -> Self {
        Self { embedder, store, embed_model: embed_model.into(), top_k }
    }

    pub async fn retrieve(&self, question: &str) -> Result<Vec<SearchResult>, RagError> {
        let response = self.embedder.embed(EmbeddingRequest {
            input: vec![question.to_string()],
            model: self.embed_model.clone(),
        }).await.map_err(|e| RagError::EmbeddingFailed {
            model: self.embed_model.clone(),
            reason: e.to_string(),
        })?;

        let query_vector = response.vectors.into_iter().next()
            .ok_or_else(|| RagError::EmbeddingFailed {
                model: self.embed_model.clone(),
                reason: "provider returned empty embedding vector".to_string(),
            })?;

        Ok(self.store.search(&query_vector, self.top_k))
    }
}
