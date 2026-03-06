use crate::chunker::Chunk;
use crate::embedding::{EmbeddingProvider, EmbeddingRequest};
use crate::error::RagError;
use crate::store::{Document, VectorStore};

pub struct Indexer {
    pub embedder: Box<dyn EmbeddingProvider>,
    pub store: Box<dyn VectorStore>,
    pub embed_model: String,
}

impl Indexer {
    pub fn new(
        embedder: Box<dyn EmbeddingProvider>,
        store: Box<dyn VectorStore>,
        embed_model: impl Into<String>,
    ) -> Self {
        Self {
            embedder,
            store,
            embed_model: embed_model.into(),
        }
    }

    pub async fn index(&mut self, chunks: Vec<Chunk>) -> Result<(), RagError> {
        let texts: Vec<String> = chunks.iter().map(|c| c.embed_text.clone()).collect();

        let response = self.embedder.embed(EmbeddingRequest {
            input: texts,
            model: self.embed_model.clone(),
        }).await.map_err(|e| RagError::EmbeddingFailed {
            model: self.embed_model.clone(),
            reason: e.to_string(),
        })?;

        for (chunk, vector) in chunks.into_iter().zip(response.vectors.into_iter()) {
            let doc_id = chunk.source_id.clone();
            self.store.insert(Document {
                id: chunk.source_id.clone(),
                content: chunk.source_content,
                metadata: serde_json::json!({
                    "source_id": chunk.source_id,
                    "embed_text": chunk.embed_text,
                }),
                vector,
            }).map_err(|_| RagError::StoreInsertFailed {
                document_id: doc_id,
                reason: "store rejected the document".to_string(),
            })?;
        }

        Ok(())
    }
}
