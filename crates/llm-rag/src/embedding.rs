use async_trait::async_trait;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use llm_core::LlmError;

// --- Tipos base ---

pub struct EmbeddingRequest {
    pub input: Vec<String>,
    pub model: String,
}

pub struct EmbeddingResponse {
    pub vectors: Vec<Vec<f32>>,
    pub model: String,
    pub total_tokens: u32,
}

#[async_trait]
pub trait EmbeddingProvider: Send + Sync {
    async fn embed(&self, request: EmbeddingRequest) -> Result<EmbeddingResponse, LlmError>;
}

// ─────────────────────────────────────────
// Proveedor OpenAI
// ─────────────────────────────────────────

#[derive(Serialize)]
struct OpenAiEmbedRequest {
    input: Vec<String>,
    model: String,
}

#[derive(Deserialize)]
struct OpenAiEmbedResponse {
    data: Vec<OpenAiEmbedData>,
    model: String,
    usage: OpenAiEmbedUsage,
}

#[derive(Deserialize)]
struct OpenAiEmbedData {
    embedding: Vec<f32>,
}

#[derive(Deserialize)]
struct OpenAiEmbedUsage {
    total_tokens: u32,
}

pub struct OpenAiEmbedding {
    client: Client,
    api_key: String,
    model: String,
}

impl OpenAiEmbedding {
    pub fn new(api_key: impl Into<String>) -> Self {
        Self {
            client: Client::new(),
            api_key: api_key.into(),
            model: "text-embedding-3-small".to_string(),
        }
    }

    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
    }
}

#[async_trait]
impl EmbeddingProvider for OpenAiEmbedding {
    async fn embed(&self, request: EmbeddingRequest) -> Result<EmbeddingResponse, LlmError> {
        let body = OpenAiEmbedRequest {
            input: request.input,
            model: request.model.clone(),
        };

        let response = self.client
            .post("https://api.openai.com/v1/embeddings")
            .bearer_auth(&self.api_key)
            .json(&body)
            .send()
            .await
            .map_err(|e: reqwest::Error| LlmError::HttpFailed { reason: e.to_string() })?;

        if !response.status().is_success() {
            let status = response.status().as_u16();
            let text = response.text().await.unwrap_or_else(|_| String::new());
            return Err(LlmError::ApiRejected { status, body: text });
        }

        let parsed: OpenAiEmbedResponse = response
            .json()
            .await
            .map_err(|e: reqwest::Error| LlmError::ResponseMalformed { reason: e.to_string() })?;

        Ok(EmbeddingResponse {
            vectors: parsed.data.into_iter().map(|d| d.embedding).collect(),
            model: parsed.model,
            total_tokens: parsed.usage.total_tokens,
        })
    }
}

// ─────────────────────────────────────────
// Proveedor Local (llama.cpp / Ollama)
// Compatible con endpoint /v1/embeddings
// ─────────────────────────────────────────

#[derive(Serialize)]
struct LocalEmbedRequest {
    input: Vec<String>,
    model: String,
}

#[derive(Deserialize)]
struct LocalEmbedResponse {
    data: Vec<LocalEmbedData>,
    model: String,
    // usage es opcional en servidores locales
    usage: Option<LocalEmbedUsage>,
}

#[derive(Deserialize)]
struct LocalEmbedData {
    embedding: Vec<f32>,
}

#[derive(Deserialize)]
struct LocalEmbedUsage {
    total_tokens: u32,
}

pub struct LocalEmbedding {
    client: Client,
    base_url: String,
}

impl LocalEmbedding {
    /// base_url ejemplos:
    /// - llama.cpp: "http://localhost:8080"
    /// - Ollama:    "http://localhost:11434"
    pub fn new(base_url: impl Into<String>) -> Self {
        Self {
            client: Client::new(),
            base_url: base_url.into(),
        }
    }
}

#[async_trait]
impl EmbeddingProvider for LocalEmbedding {
    async fn embed(&self, request: EmbeddingRequest) -> Result<EmbeddingResponse, LlmError> {
        let body = LocalEmbedRequest {
            input: request.input,
            model: request.model.clone(),
        };

        let response = self.client
            .post(format!("{}/v1/embeddings", self.base_url))
            .json(&body)
            .send()
            .await
            .map_err(|e: reqwest::Error| LlmError::HttpFailed { reason: e.to_string() })?;

        if !response.status().is_success() {
            let status = response.status().as_u16();
            let text = response.text().await.unwrap_or_else(|_| String::new());
            return Err(LlmError::ApiRejected { status, body: text });
        }

        let parsed: LocalEmbedResponse = response
            .json()
            .await
            .map_err(|e: reqwest::Error| LlmError::ResponseMalformed { reason: e.to_string() })?;

        let total_tokens = parsed.usage.map(|u| u.total_tokens).unwrap_or(0);

        Ok(EmbeddingResponse {
            vectors: parsed.data.into_iter().map(|d| d.embedding).collect(),
            model: parsed.model,
            total_tokens,
        })
    }
}
