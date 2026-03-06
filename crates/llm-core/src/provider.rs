use async_trait::async_trait;
use std::pin::Pin;
use futures_util::Stream;
use serde_json::Value;
use crate::{LlmError, Message};

#[derive(Debug, Clone)]
pub struct CompletionRequest {
    pub messages: Vec<Message>,
    pub model: String,
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
    /// Tools disponibles para function calling
    pub tools: Option<Value>,
    pub tool_choice: Option<String>,
}

#[derive(Debug, Clone)]
pub struct CompletionResponse {
    pub content: String,
    pub model: String,
    pub input_tokens: u32,
    pub output_tokens: u32,
}

#[async_trait]
pub trait LlmProvider: Send + Sync {
    async fn complete(&self, request: CompletionRequest) -> Result<CompletionResponse, LlmError>;

    fn model_name(&self) -> &str;
}

/// Tool call fragmentada recibida durante el streaming
#[derive(Debug, Clone)]
pub struct StreamToolCall {
    pub index: usize,
    pub id: Option<String>,
    pub name: Option<String>,
    pub arguments_fragment: String,
}

/// Token individual recibido durante el streaming
#[derive(Debug, Clone)]
pub struct StreamToken {
    pub content: String,
    pub tool_calls: Vec<StreamToolCall>,
    pub finish_reason: Option<String>,
    pub done: bool,
}

/// Tipo del stream — Pin<Box<dyn Stream>> es el patrón estándar
/// para retornar streams desde traits en Rust
pub type TokenStream = Pin<Box<dyn Stream<Item = Result<StreamToken, LlmError>> + Send>>;

/// Trait separado para proveedores que soportan streaming.
/// No todos los proveedores lo soportan, por eso es un trait independiente.
#[async_trait]
pub trait StreamingProvider: Send + Sync {
    async fn complete_stream(&self, request: CompletionRequest) -> Result<TokenStream, LlmError>;
}