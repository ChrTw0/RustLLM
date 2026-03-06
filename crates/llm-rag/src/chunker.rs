use async_trait::async_trait;
use llm_core::{CompletionRequest, LlmProvider, Message};
use crate::error::RagError;

#[derive(Debug, Clone)]
pub struct Chunk {
    pub embed_text: String,
    pub source_content: String,
    pub source_id: String,
}

#[async_trait]
pub trait Chunker: Send + Sync {
    async fn chunk(&self, id: &str, content: &str) -> Result<Vec<Chunk>, RagError>;
}

// ─────────────────────────────────────────
// SizeChunker
// ─────────────────────────────────────────

pub struct SizeChunker {
    pub chunk_size: usize,
    pub overlap: usize,
}

impl SizeChunker {
    pub fn new(chunk_size: usize, overlap: usize) -> Self {
        Self { chunk_size, overlap }
    }
}

impl Default for SizeChunker {
    fn default() -> Self {
        Self::new(500, 50)
    }
}

#[async_trait]
impl Chunker for SizeChunker {
    async fn chunk(&self, id: &str, content: &str) -> Result<Vec<Chunk>, RagError> {
        let chars: Vec<char> = content.chars().collect();
        let mut chunks = vec![];
        let mut start = 0;

        while start < chars.len() {
            let end = (start + self.chunk_size).min(chars.len());
            let text: String = chars[start..end].iter().collect();

            chunks.push(Chunk {
                embed_text: text.clone(),
                source_content: content.to_string(),
                source_id: format!("{}-{}", id, start),
            });

            if end == chars.len() {
                break;
            }
            start += self.chunk_size - self.overlap;
        }

        if chunks.is_empty() {
            return Err(RagError::ChunkerNoOutput { document_id: id.to_string() });
        }

        Ok(chunks)
    }
}

// ─────────────────────────────────────────
// QAChunker
// ─────────────────────────────────────────

pub struct QAChunker {
    llm: Box<dyn LlmProvider>,
    model: String,
    pub num_questions: usize,
    temperature: Option<f32>,
    max_tokens: Option<u32>,
}

impl QAChunker {
    pub fn new(
        llm: Box<dyn LlmProvider>,
        model: impl Into<String>,
        num_questions: usize,
    ) -> Self {
        Self {
            llm,
            model: model.into(),
            num_questions,
            temperature: None,
            max_tokens: None,
        }
    }

    pub fn with_temperature(mut self, temperature: f32) -> Self {
        self.temperature = Some(temperature);
        self
    }

    pub fn with_max_tokens(mut self, max: u32) -> Self {
        self.max_tokens = Some(max);
        self
    }
}

#[async_trait]
impl Chunker for QAChunker {
    async fn chunk(&self, id: &str, content: &str) -> Result<Vec<Chunk>, RagError> {
        let prompt = format!(
            "Given the following document, generate exactly {} questions that a user might ask \
             whose answer is contained in the document.\n\
             Return ONLY the questions, one per line, no numbering, no extra text.\n\n\
             Document:\n{content}",
            self.num_questions
        );

        let response = self.llm.complete(CompletionRequest {
            messages: vec![Message::user(prompt)],
            model: self.model.clone(),
            max_tokens: self.max_tokens,
            temperature: self.temperature,
            tools: None,
            tool_choice: None,
        }).await?;  // LlmError → RagError via From

        let chunks: Vec<Chunk> = response.content
            .lines()
            .filter(|line| !line.trim().is_empty())
            .map(|question| Chunk {
                embed_text: question.trim().to_string(),
                source_content: content.to_string(),
                source_id: id.to_string(),
            })
            .collect();

        if chunks.is_empty() {
            return Err(RagError::ChunkerNoOutput { document_id: id.to_string() });
        }

        Ok(chunks)
    }
}
