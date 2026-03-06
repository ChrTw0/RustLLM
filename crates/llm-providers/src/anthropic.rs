use async_trait::async_trait;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use llm_core::{CompletionRequest, CompletionResponse, LlmError, LlmProvider, Role};

#[derive(Serialize)]
struct AnthropicRequest {
    model: String,
    messages: Vec<AnthropicMessage>,
    max_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    system: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
}

#[derive(Serialize)]
struct AnthropicMessage {
    role: String,
    content: String,
}

#[derive(Deserialize)]
struct AnthropicResponse {
    content: Vec<AnthropicContent>,
    model: String,
    usage: AnthropicUsage,
}

#[derive(Deserialize)]
struct AnthropicContent {
    text: String,
}

#[derive(Deserialize)]
struct AnthropicUsage {
    input_tokens: u32,
    output_tokens: u32,
}

pub struct AnthropicProvider {
    client: Client,
    api_key: String,
    model: String,
}

impl AnthropicProvider {
    pub fn new(api_key: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            client: Client::new(),
            api_key: api_key.into(),
            model: model.into(),
        }
    }
}

fn role_to_str(role: &Role) -> &'static str {
    match role {
        Role::System    => "user", // Anthropic maneja system por separado
        Role::User      => "user",
        Role::Assistant => "assistant",
        Role::Tool      => "tool",
    }
}

#[async_trait]
impl LlmProvider for AnthropicProvider {
    async fn complete(&self, request: CompletionRequest) -> Result<CompletionResponse, LlmError> {
        // Anthropic separa el system prompt del resto de mensajes
        let system = request.messages
            .iter()
            .find(|m| matches!(m.role, Role::System))
            .map(|m| m.content.clone());

        let messages: Vec<AnthropicMessage> = request.messages
            .iter()
            .filter(|m| !matches!(m.role, Role::System))
            .map(|m| AnthropicMessage {
                role: role_to_str(&m.role).to_string(),
                content: m.content.clone(),
            })
            .collect();

        let body = AnthropicRequest {
            model: request.model.clone(),
            messages,
            max_tokens: request.max_tokens.unwrap_or(1024),
            system,
            temperature: request.temperature,
        };

        let response = self.client
            .post("https://api.anthropic.com/v1/messages")
            .header("x-api-key", &self.api_key)
            .header("anthropic-version", "2023-06-01")
            .json(&body)
            .send()
            .await
            .map_err(|e: reqwest::Error| LlmError::HttpFailed { reason: e.to_string() })?;

        if !response.status().is_success() {
            let status = response.status().as_u16();
            let text = response.text().await.unwrap_or_else(|_| String::new());
            return Err(LlmError::ApiRejected { status, body: text });
        }

        let parsed: AnthropicResponse = response
            .json()
            .await
            .map_err(|e: reqwest::Error| LlmError::ResponseMalformed { reason: e.to_string() })?;

        let block = parsed.content.into_iter().next()
            .ok_or_else(|| LlmError::ResponseMalformed { reason: "empty content array".to_string() })?;

        Ok(CompletionResponse {
            content: block.text,
            model: parsed.model,
            input_tokens: parsed.usage.input_tokens,
            output_tokens: parsed.usage.output_tokens,
        })
    }

    fn model_name(&self) -> &str {
        &self.model
    }
}
