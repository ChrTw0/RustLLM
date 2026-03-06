use async_trait::async_trait;
use reqwest::Client;
use std::time::Duration;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use futures_util::StreamExt;
use llm_core::{CompletionRequest, CompletionResponse, LlmError, LlmProvider, StreamToken, StreamToolCall, StreamingProvider, TokenStream};
use llm_core::formats::openai::to_request_messages;

// Compatible con llama.cpp server, Ollama, LM Studio — todos exponen
// un endpoint /v1/chat/completions compatible con OpenAI

#[derive(Serialize)]
struct LocalRequest<'a> {
    model: String,
    messages: Vec<llm_core::formats::openai::RequestMessage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    repeat_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<&'a Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<String>,
    stream: bool,
}

#[derive(Deserialize)]
struct LocalResponse {
    choices: Vec<LocalChoice>,
    model: String,
    usage: Option<LocalUsage>,
}

#[derive(Deserialize)]
struct LocalChoice {
    message: LocalMessageResponse,
}

#[derive(Deserialize)]
struct LocalMessageResponse {
    content: String,
}

#[derive(Deserialize)]
struct LocalUsage {
    prompt_tokens: u32,
    completion_tokens: u32,
}

pub struct LocalProvider {
    client: Client,
    model: String,
    base_url: String,
    top_p: Option<f32>,
    repeat_penalty: Option<f32>,
    /// Campos extra que se mezclan en el body del request — útil para
    /// parámetros específicos del servidor (ej: qwen3 `enable_thinking: false`)
    extra_body: Option<Map<String, Value>>,
}

impl LocalProvider {
    /// `base_url` ejemplos:
    /// - llama.cpp:  "http://localhost:8080"
    /// - Ollama:     "http://localhost:11434"
    /// - LM Studio:  "http://localhost:1234"
    pub fn new(base_url: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            client: Client::builder()
                .pool_max_idle_per_host(0)  // SSE streams no deben reutilizar conexiones
                .timeout(Duration::from_secs(300))
                .build()
                .unwrap_or_default(),
            model: model.into(),
            base_url: base_url.into(),
            top_p: None,
            repeat_penalty: None,
            extra_body: None,
        }
    }

    pub fn with_top_p(mut self, top_p: f32) -> Self {
        self.top_p = Some(top_p);
        self
    }

    pub fn with_repeat_penalty(mut self, penalty: f32) -> Self {
        self.repeat_penalty = Some(penalty);
        self
    }

    pub fn with_extra_body(mut self, extra: Map<String, Value>) -> Self {
        self.extra_body = Some(extra);
        self
    }

    fn build_body(&self, request: LocalRequest<'_>) -> Value {
        let mut body = serde_json::to_value(&request).unwrap_or_default();
        if let (Some(obj), Some(extra)) = (body.as_object_mut(), &self.extra_body) {
            for (k, v) in extra {
                obj.insert(k.clone(), v.clone());
            }
        }
        body
    }
}

#[async_trait]
impl LlmProvider for LocalProvider {
    async fn complete(&self, request: CompletionRequest) -> Result<CompletionResponse, LlmError> {
        let body = self.build_body(
            LocalRequest {
                model: request.model.clone(),
                messages: to_request_messages(&request.messages),
                max_tokens: request.max_tokens,
                temperature: request.temperature,
                top_p: self.top_p,
                repeat_penalty: self.repeat_penalty,
                tools: request.tools.as_ref(),
                tool_choice: request.tool_choice.clone(),
                stream: false,
            }
        );

        let response = self.client
            .post(format!("{}/v1/chat/completions", self.base_url))
            .json(&body)
            .send()
            .await
            .map_err(|e: reqwest::Error| LlmError::HttpFailed { reason: e.to_string() })?;

        if !response.status().is_success() {
            let status = response.status().as_u16();
            let body = response.text().await.unwrap_or_else(|_| String::new());
            return Err(LlmError::ApiRejected { status, body });
        }

        let parsed: LocalResponse = response
            .json()
            .await
            .map_err(|e: reqwest::Error| LlmError::ResponseMalformed { reason: e.to_string() })?;

        let (input_tokens, output_tokens) = parsed.usage
            .map(|u| (u.prompt_tokens, u.completion_tokens))
            .unwrap_or((0, 0));

        let choice = parsed.choices.into_iter().next()
            .ok_or_else(|| LlmError::ResponseMalformed { reason: "empty choices array".to_string() })?;

        Ok(CompletionResponse {
            content: choice.message.content,
            model: parsed.model,
            input_tokens,
            output_tokens,
        })
    }

    fn model_name(&self) -> &str {
        &self.model
    }
}

// --- Structs para deserializar chunks SSE ---

#[derive(Deserialize)]
struct StreamChunk {
    choices: Vec<StreamChoice>,
}

#[derive(Deserialize)]
struct StreamChoice {
    delta: StreamDelta,
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(Deserialize, Default)]
struct StreamDelta {
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    tool_calls: Vec<StreamDeltaToolCall>,
}

#[derive(Deserialize)]
struct StreamDeltaToolCall {
    index: usize,
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    function: StreamDeltaFunction,
}

#[derive(Deserialize, Default)]
struct StreamDeltaFunction {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    arguments: Option<String>,
}

fn parse_sse_chunk(chunk: Result<impl AsRef<[u8]>, reqwest::Error>) -> Vec<Result<StreamToken, LlmError>> {
    match chunk {
        Err(e) => vec![Err(LlmError::HttpFailed { reason: e.to_string() })],
        Ok(bytes) => {
            let text = String::from_utf8_lossy(bytes.as_ref());
            text.lines()
                .filter(|line| line.starts_with("data: "))
                .filter_map(|line| {
                    let data = line.trim_start_matches("data: ").trim();
                    if data == "[DONE]" {
                        return Some(Ok(StreamToken {
                            content: String::new(),
                            tool_calls: vec![],
                            finish_reason: None,
                            done: true,
                        }));
                    }
                    match serde_json::from_str::<StreamChunk>(data) {
                        Ok(chunk) => {
                            let choice = chunk.choices.into_iter().next()?;
                            let content = choice.delta.content.unwrap_or_default();
                            let finish_reason = choice.finish_reason.clone();
                            let done = finish_reason.as_deref()
                                .map(|r| r == "stop" || r == "tool_calls")
                                .unwrap_or(false);

                            let tool_calls = choice.delta.tool_calls
                                .into_iter()
                                .map(|tc| StreamToolCall {
                                    index: tc.index,
                                    id: tc.id,
                                    name: tc.function.name,
                                    arguments_fragment: tc.function.arguments.unwrap_or_default(),
                                })
                                .collect();

                            Some(Ok(StreamToken { content, tool_calls, finish_reason, done }))
                        }
                        Err(_) => None,
                    }
                })
                .collect()
        }
    }
}

#[async_trait]
impl StreamingProvider for LocalProvider {
    async fn complete_stream(&self, request: CompletionRequest) -> Result<TokenStream, LlmError> {
        let body = self.build_body(
            LocalRequest {
                model: request.model.clone(),
                messages: to_request_messages(&request.messages),
                max_tokens: request.max_tokens,
                temperature: request.temperature,
                top_p: self.top_p,
                repeat_penalty: self.repeat_penalty,
                tools: request.tools.as_ref(),
                tool_choice: request.tool_choice.clone(),
                stream: true,
            }
        );

        let response = self.client
            .post(format!("{}/v1/chat/completions", self.base_url))
            .json(&body)
            .send()
            .await
            .map_err(|e: reqwest::Error| LlmError::HttpFailed { reason: e.to_string() })?;

        if !response.status().is_success() {
            let status = response.status().as_u16();
            let body = response.text().await.unwrap_or_else(|_| String::new());
            return Err(LlmError::ApiRejected { status, body });
        }

        let byte_stream = response.bytes_stream();

        let token_stream = byte_stream.flat_map(|chunk| {
            let items = parse_sse_chunk(chunk);
            futures_util::stream::iter(items)
        });

        Ok(Box::pin(token_stream))
    }
}
