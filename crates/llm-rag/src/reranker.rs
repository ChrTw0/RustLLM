use async_trait::async_trait;
use llm_core::LlmError;
use crate::error::RagError;
use crate::store::SearchResult;

pub struct LogprobRequest {
    pub system: String,
    pub user: String,
    pub token_ids: Vec<u32>,
}

pub struct LogprobResponse {
    pub probs: Vec<f32>,
}

#[async_trait]
pub trait LogprobProvider: Send + Sync {
    async fn complete_with_logprobs(
        &self,
        request: LogprobRequest,
    ) -> Result<LogprobResponse, LlmError>;
}

pub struct Reranker {
    provider: Box<dyn LogprobProvider>,
    yes_token_id: u32,
    no_token_id: u32,
    instruction: String,
}

impl Reranker {
    pub fn new(
        provider: Box<dyn LogprobProvider>,
        yes_token_id: u32,
        no_token_id: u32,
    ) -> Self {
        Self {
            provider,
            yes_token_id,
            no_token_id,
            instruction: "Given a web search query, retrieve relevant passages that answer the query"
                .to_string(),
        }
    }

    pub fn with_instruction(mut self, instruction: impl Into<String>) -> Self {
        self.instruction = instruction.into();
        self
    }

    pub async fn rerank(
        &self,
        query: &str,
        results: Vec<SearchResult>,
    ) -> Result<Vec<(SearchResult, f32)>, RagError> {
        let mut scored = vec![];

        for result in results {
            let user_content = format!(
                "<Instruct>: {}\n<Query>: {}\n<Document>: {}",
                self.instruction, query, result.document.content,
            );

            let system_content =
                "Judge whether the Document meets the requirements based on the Query \
                 and the Instruct provided. Note that the answer can only be \"yes\" or \"no\"."
                    .to_string();

            let response = self.provider.complete_with_logprobs(LogprobRequest {
                system: system_content,
                user: user_content,
                token_ids: vec![self.no_token_id, self.yes_token_id],
            }).await.map_err(|e| RagError::RerankerFailed { reason: e.to_string() })?;

            let score = if response.probs.len() >= 2 {
                response.probs[1]
            } else {
                0.0
            };

            scored.push((result, score));
        }

        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        Ok(scored)
    }
}
