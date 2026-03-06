use async_trait::async_trait;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use llm_core::{CompletionRequest, CompletionResponse, LlmError, LlmProvider};
use llm_core::formats::openai::to_request_messages;

#[derive(Serialize)]
struct OpenRouterRequest<'a> {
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
    // Campos específicos de OpenRouter
    #[serde(skip_serializing_if = "Option::is_none")]
    site_url: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    site_name: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    models: Vec<String>,
}

#[derive(Deserialize)]
struct OpenRouterResponse {
    choices: Vec<OpenRouterChoice>,
    model: String,
    usage: OpenRouterUsage,
}

#[derive(Deserialize)]
struct OpenRouterChoice {
    message: OpenRouterMessageResponse,
}

#[derive(Deserialize)]
struct OpenRouterMessageResponse {
    content: String,
}

#[derive(Deserialize)]
struct OpenRouterUsage {
    prompt_tokens: u32,
    completion_tokens: u32,
}

pub struct OpenRouterProvider {
    client: Client,
    api_key: String,
    model: String,
    site_url: Option<String>,
    site_name: Option<String>,
    fallback_models: Vec<String>,
}

impl OpenRouterProvider {
    pub fn new(api_key: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            client: Client::new(),
            api_key: api_key.into(),
            model: model.into(),
            site_url: None,
            site_name: None,
            fallback_models: vec![],
        }
    }

    pub fn with_site(mut self, url: impl Into<String>, name: impl Into<String>) -> Self {
        self.site_url = Some(url.into());
        self.site_name = Some(name.into());
        self
    }

    pub fn with_fallbacks(mut self, models: Vec<String>) -> Self {
        self.fallback_models = models;
        self
    }
}

#[async_trait]
impl LlmProvider for OpenRouterProvider {
    async fn complete(&self, request: CompletionRequest) -> Result<CompletionResponse, LlmError> {
        let body = OpenRouterRequest {
            model: request.model.clone(),
            messages: to_request_messages(&request.messages),
            max_tokens: request.max_tokens,
            temperature: request.temperature,
            tools: request.tools.as_ref(),
            tool_choice: request.tool_choice.clone(),
            site_url: self.site_url.clone(),
            site_name: self.site_name.clone(),
            models: self.fallback_models.clone(),
        };

        let response = self.client
            .post("https://openrouter.ai/api/v1/chat/completions")
            .bearer_auth(&self.api_key)
            .header("HTTP-Referer", self.site_url.as_deref().unwrap_or(""))
            .json(&body)
            .send()
            .await
            .map_err(|e: reqwest::Error| LlmError::HttpFailed { reason: e.to_string() })?;

        if !response.status().is_success() {
            let status = response.status().as_u16();
            let body = response.text().await.unwrap_or_else(|_| String::new());
            return Err(LlmError::ApiRejected { status, body });
        }

        let parsed: OpenRouterResponse = response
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
