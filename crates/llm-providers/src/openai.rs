use async_trait::async_trait;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use llm_core::{CompletionRequest, CompletionResponse, LlmError, LlmProvider};
use llm_core::formats::openai::to_request_messages;

#[derive(Serialize)]
struct OpenAiRequest<'a> {
    model: String,
    messages: Vec<llm_core::formats::openai::RequestMessage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<&'a serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<String>,
}

#[derive(Deserialize)]
struct OpenAiResponse {
    choices: Vec<OpenAiChoice>,
    model: String,
    usage: OpenAiUsage,
}

#[derive(Deserialize)]
struct OpenAiChoice {
    message: OpenAiMessageResponse,
}

#[derive(Deserialize)]
struct OpenAiMessageResponse {
    content: String,
}

#[derive(Deserialize)]
struct OpenAiUsage {
    prompt_tokens: u32,
    completion_tokens: u32,
}

pub struct OpenAiProvider {
    client: Client,
    api_key: String,
    model: String,
    base_url: String,
}

impl OpenAiProvider {
    pub fn new(api_key: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            client: Client::new(),
            api_key: api_key.into(),
            model: model.into(),
            base_url: "https://api.openai.com/v1".to_string(),
        }
    }
}

#[async_trait]
impl LlmProvider for OpenAiProvider {
    async fn complete(&self, request: CompletionRequest) -> Result<CompletionResponse, LlmError> {
        let body = OpenAiRequest {
            model: request.model.clone(),
            messages: to_request_messages(&request.messages),
            max_tokens: request.max_tokens,
            temperature: request.temperature,
            tools: request.tools.as_ref(),
            tool_choice: request.tool_choice.clone(),
        };

        let response = self.client
            .post(format!("{}/chat/completions", self.base_url))
            .bearer_auth(&self.api_key)
            .json(&body)
            .send()
            .await
            .map_err(|e: reqwest::Error| LlmError::HttpFailed { reason: e.to_string() })?;

        if !response.status().is_success() {
            let status = response.status().as_u16();
            let body = response.text().await.unwrap_or_else(|_| String::new());
            return Err(LlmError::ApiRejected { status, body });
        }

        let parsed: OpenAiResponse = response
            .json()
            .await
            .map_err(|e: reqwest::Error| LlmError::ResponseMalformed { reason: e.to_string() })?;

        let choice = parsed.choices.into_iter().next()
            .ok_or_else(|| LlmError::ResponseMalformed { reason: "empty choices array".to_string() })?;

        Ok(CompletionResponse {
            content: choice.message.content,
            model: parsed.model,
            input_tokens: parsed.usage.prompt_tokens,
            output_tokens: parsed.usage.completion_tokens,
        })
    }

    fn model_name(&self) -> &str {
        &self.model
    }
}
