use llm_core::{CompletionRequest, Message, StreamingProvider, ToolCallFunction, ToolCallRef};
use serde_json::Value;
use futures_util::StreamExt;
use crate::reactive::tool::{ToolCall, ToolExecutor, ToolRegistry, ToolResult};
use crate::reactive::event::AgentEvent;
use crate::error::GraphError;

#[derive(Default)]
struct PartialToolCall {
    id: String,
    name: String,
    arguments_raw: String,
}

impl PartialToolCall {
    fn finish(self) -> Option<ToolCall> {
        if self.name.is_empty() { return None; }
        let arguments = serde_json::from_str(&self.arguments_raw)
            .unwrap_or(Value::Object(Default::default()));
        Some(ToolCall { id: self.id, name: self.name, arguments })
    }

    fn to_ref(&self) -> ToolCallRef {
        ToolCallRef {
            id: self.id.clone(),
            r#type: "function".to_string(),
            function: ToolCallFunction {
                name: self.name.clone(),
                arguments: self.arguments_raw.clone(),
            },
        }
    }
}

pub enum TurnResult {
    Done(String),
    ToolCalls(Vec<ToolCall>, Vec<ToolCallRef>),
}

pub struct StreamExecutor;

impl StreamExecutor {
    pub async fn run(
        provider: &dyn StreamingProvider,
        messages: Vec<Message>,
        model: &str,
        temperature: Option<f32>,
        max_tokens: Option<u32>,
        tools: Option<Value>,
        events: &tokio::sync::mpsc::Sender<Result<AgentEvent, GraphError>>,
    ) -> Result<TurnResult, GraphError> {
        let request = CompletionRequest {
            messages,
            model: model.to_string(),
            max_tokens,
            temperature,
            tools: tools.clone(),
            tool_choice: tools.map(|_| "auto".to_string()),
        };

        let mut stream = provider.complete_stream(request).await
            .map_err(GraphError::ProviderError)?;

        let mut content_buffer = String::new();
        let mut partial_calls: std::collections::BTreeMap<usize, PartialToolCall> = Default::default();

        while let Some(result) = stream.next().await {
            let token = result.map_err(GraphError::ProviderError)?;

            if token.done { break; }

            for tc in token.tool_calls {
                let partial = partial_calls.entry(tc.index).or_default();
                if let Some(id) = tc.id     { partial.id = id; }
                if let Some(name) = tc.name { partial.name = name; }
                partial.arguments_raw.push_str(&tc.arguments_fragment);
            }

            if !token.content.is_empty() {
                content_buffer.push_str(&token.content);
                let _ = events.send(Ok(AgentEvent::Token(token.content))).await;
            }
        }

        let mut tool_calls = vec![];
        let mut tool_refs = vec![];
        for (_, partial) in partial_calls {
            tool_refs.push(partial.to_ref());
            if let Some(tc) = partial.finish() {
                tool_calls.push(tc);
            }
        }

        if !tool_calls.is_empty() {
            Ok(TurnResult::ToolCalls(tool_calls, tool_refs))
        } else {
            Ok(TurnResult::Done(content_buffer))
        }
    }

    pub async fn execute_tools(
        tool_calls: Vec<ToolCall>,
        registry: &ToolRegistry,
        executor: &dyn ToolExecutor,
        events: &tokio::sync::mpsc::Sender<Result<AgentEvent, GraphError>>,
    ) -> Vec<(String, ToolResult)> {
        let mut results = vec![];
        for call in tool_calls {
            let args_str = serde_json::to_string(&call.arguments).unwrap_or_default();
            let _ = events.send(Ok(AgentEvent::ToolStart {
                name: call.name.clone(),
                arguments: args_str,
            })).await;

            let result = executor.execute(call.clone(), registry).await;

            let _ = events.send(Ok(AgentEvent::ToolEnd(result.clone()))).await;
            results.push((call.id, result));
        }
        results
    }
}
