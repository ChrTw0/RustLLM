use async_trait::async_trait;
use llm_core::{CompletionRequest, LlmProvider, Message};
use crate::traits::{Indexable, Queryable};
use crate::chunker::Chunker;
use crate::error::RagError;
use crate::indexer::Indexer;
use crate::retriever::Retriever;

pub struct RagEngine {
    pub chunker: Box<dyn Chunker>,
    pub indexer: Indexer,
    pub llm: Box<dyn LlmProvider>,
    pub llm_model: String,
    temperature: Option<f32>,
    max_tokens: Option<u32>,
}

impl RagEngine {
    pub fn new(
        chunker: Box<dyn Chunker>,
        indexer: Indexer,
        llm: Box<dyn LlmProvider>,
        llm_model: impl Into<String>,
    ) -> Self {
        Self { chunker, indexer, llm, llm_model: llm_model.into(), temperature: None, max_tokens: None }
    }

    pub fn with_temperature(mut self, temperature: f32) -> Self {
        self.temperature = Some(temperature);
        self
    }

    pub fn with_max_tokens(mut self, max: u32) -> Self {
        self.max_tokens = Some(max);
        self
    }

    pub async fn index_doc(&mut self, id: &str, content: &str) -> Result<(), RagError> {
        let chunks = self.chunker.chunk(id, content).await?;
        self.indexer.index(chunks).await
    }

    pub async fn query_doc(&self, question: &str, top_k: usize) -> Result<String, RagError> {
        let retriever = Retriever::new(
            self.indexer.embedder.as_ref(),
            self.indexer.store.as_ref(),
            self.indexer.embed_model.clone(),
            top_k,
        );

        let results = retriever.retrieve(question).await?;

        if results.is_empty() {
            return Err(RagError::NoResultsFound { query: question.to_string() });
        }

        let context = results
            .iter()
            .enumerate()
            .map(|(i, r)| format!("[{}] {}", i + 1, r.document.content))
            .collect::<Vec<_>>()
            .join("\n\n");

        let system_prompt = format!(
            "You are a helpful assistant. Answer the question using ONLY the context below.\n\nContext:\n{context}"
        );

        let response = self.llm.complete(CompletionRequest {
            messages: vec![
                Message::system(system_prompt),
                Message::user(question),
            ],
            model: self.llm_model.clone(),
            max_tokens: self.max_tokens,
            temperature: self.temperature,
            tools: None,
            tool_choice: None,
        }).await?;  // LlmError → RagError via From

        Ok(response.content)
    }
}

#[async_trait]
impl Indexable for RagEngine {
    type Error = RagError;
    async fn index(&mut self, id: &str, content: &str) -> Result<(), RagError> {
        self.index_doc(id, content).await
    }
}

#[async_trait]
impl Queryable for RagEngine {
    type Error = RagError;
    async fn query(&self, input: &str, top_k: usize) -> Result<String, RagError> {
        self.query_doc(input, top_k).await
    }
}
