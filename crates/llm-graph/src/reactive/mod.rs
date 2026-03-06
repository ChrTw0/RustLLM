pub mod context;
pub mod event;
pub mod executor;
pub mod session;
pub mod tool;

use std::sync::Arc;
use async_trait::async_trait;
use tokio::sync::{mpsc, Mutex};
use tokio_stream::wrappers::ReceiverStream;
use llm_core::{EventStream, Message, Runnable, Streamable, StreamingProvider};
use crate::context::ContextAssembler;
use crate::memory::Memory;
use context::DefaultContextAssembler;
use event::AgentEvent;
use executor::{StreamExecutor, TurnResult};
use session::Session;
use tool::{DirectExecutor, ToolExecutor, ToolRegistry};
use crate::error::GraphError;

#[derive(Debug)]
pub struct AgentResponse {
    pub content: String,
    pub turns: usize,
}

pub struct Agent {
    provider: Arc<dyn StreamingProvider>,
    assembler: Arc<dyn ContextAssembler>,
    memory: Option<Arc<dyn Memory>>,
    registry: Arc<ToolRegistry>,
    tool_executor: Arc<dyn ToolExecutor>,
    pub session: Arc<Mutex<Session>>,
    system_prompt: String,
    model: String,
    temperature: Option<f32>,
    max_tokens: Option<u32>,
    max_turns: usize,
    memory_top_k: usize,
}

impl Agent {
    pub fn new(
        provider: Box<dyn StreamingProvider>,
        system_prompt: impl Into<String>,
        model: impl Into<String>,
    ) -> Self {
        Self {
            provider: Arc::from(provider),
            assembler: Arc::new(DefaultContextAssembler),
            memory: None,
            registry: Arc::new(ToolRegistry::new()),
            tool_executor: Arc::new(DirectExecutor),
            session: Arc::new(Mutex::new(Session::new())),
            system_prompt: system_prompt.into(),
            model: model.into(),
            temperature: None,
            max_tokens: None,
            max_turns: 10,
            memory_top_k: 3,
        }
    }

    pub fn with_tool(mut self, tool: Box<dyn tool::Tool>) -> Self {
        Arc::get_mut(&mut self.registry)
            .expect("cannot add tool after sharing registry")
            .push(tool);
        self
    }

    pub fn with_memory(mut self, memory: Box<dyn Memory>) -> Self {
        self.memory = Some(Arc::from(memory));
        self
    }

    pub fn with_context_assembler(mut self, assembler: Box<dyn ContextAssembler>) -> Self {
        self.assembler = Arc::from(assembler);
        self
    }

    pub fn with_tool_executor(mut self, executor: Box<dyn ToolExecutor>) -> Self {
        self.tool_executor = Arc::from(executor);
        self
    }

    pub fn with_temperature(mut self, temperature: f32) -> Self {
        self.temperature = Some(temperature);
        self
    }

    pub fn with_max_tokens(mut self, max: u32) -> Self {
        self.max_tokens = Some(max);
        self
    }

    pub fn with_max_turns(mut self, max: usize) -> Self {
        self.max_turns = max;
        self
    }

    pub fn with_memory_top_k(mut self, top_k: usize) -> Self {
        self.memory_top_k = top_k;
        self
    }

    async fn run_loop(
        &mut self,
        user_message: &str,
        tx: &mpsc::Sender<Result<AgentEvent, GraphError>>,
    ) -> Result<(), GraphError> {
        let mut turns = 0;

        // Buscar contexto relevante en memoria si está configurada
        let memory_context: Vec<String> = if let Some(mem) = &self.memory {
            mem.search(user_message, self.memory_top_k).await.map_err(GraphError::MemoryError)?
        } else {
            vec![]
        };

        let (system_prompt, history) = {
            let session = self.session.lock().await;
            (session.build_system_prompt(&self.system_prompt), session.messages.clone())
        };
        let mut messages = self.assembler.assemble(user_message, &history, &system_prompt, &memory_context);

        loop {
            let tools = if self.registry.is_empty() {
                None
            } else {
                Some(self.registry.to_json())
            };

            let turn_result = StreamExecutor::run(
                self.provider.as_ref(),
                messages.clone(),
                &self.model,
                self.temperature,
                self.max_tokens,
                tools,
                tx,
            ).await?;

            turns += 1;

            match turn_result {
                TurnResult::Done(content) => {
                    {
                        let mut session = self.session.lock().await;
                        session.push(Message::user(user_message));
                        session.push(Message::assistant(&content));
                    }

                    // Persistir en memoria si está configurada — el usuario decide qué guardar
                    if let Some(mem) = &self.memory {
                        mem.store(&content).await.map_err(GraphError::MemoryError)?;
                    }

                    let _ = tx.send(Ok(AgentEvent::Done {
                        content: content.clone(),
                        turns,
                    })).await;
                    return Ok(());
                }

                TurnResult::ToolCalls(calls, refs) => {
                    if turns >= self.max_turns {
                        return Err(GraphError::MaxTurnsReached { limit: self.max_turns });
                    }

                    messages.push(Message::assistant_tool_calls(refs));

                    let results = StreamExecutor::execute_tools(calls, &self.registry, self.tool_executor.as_ref(), tx).await;
                    for (tool_call_id, result) in results {
                        messages.push(Message::tool_result(tool_call_id, result.output));
                    }
                }
            }
        }
    }
}

#[async_trait]
impl Runnable for Agent {
    type Output = AgentResponse;
    type Error = GraphError;

    async fn run(&mut self, input: &str) -> Result<AgentResponse, GraphError> {
        let (tx, mut rx) = mpsc::channel(128);

        self.run_loop(input, &tx).await?;
        drop(tx);

        let mut content = String::new();
        let mut turns = 0;

        while let Some(event) = rx.recv().await {
            if let Ok(AgentEvent::Done { content: c, turns: t }) = event {
                content = c;
                turns = t;
            }
        }

        Ok(AgentResponse { content, turns })
    }
}

/// Streamable: emite AgentEvent en tiempo real.
impl Streamable for Agent {
    type Event = AgentEvent;
    type Error = GraphError;

    fn stream(&mut self, input: &str) -> EventStream<AgentEvent, GraphError> {
        let (tx, rx) = mpsc::channel(128);

        let provider = Arc::clone(&self.provider);
        let registry = Arc::clone(&self.registry);
        let tool_executor = Arc::clone(&self.tool_executor);
        let assembler = Arc::clone(&self.assembler);
        let memory = self.memory.clone();
        let session = Arc::clone(&self.session);
        let system_prompt = self.system_prompt.clone();
        let model = self.model.clone();
        let temperature = self.temperature;
        let max_tokens = self.max_tokens;
        let max_turns = self.max_turns;
        let memory_top_k = self.memory_top_k;
        let user_message = input.to_string();

        tokio::spawn(async move {
            let mut turns = 0;

            let memory_context: Vec<String> = match memory.as_ref() {
                Some(mem) => match mem.search(&user_message, memory_top_k).await {
                    Ok(ctx) => ctx,
                    Err(e) => { let _ = tx.send(Err(GraphError::MemoryError(e))).await; return; }
                },
                None => vec![],
            };

            let (resolved_prompt, history) = {
                let s = session.lock().await;
                (s.build_system_prompt(&system_prompt), s.messages.clone())
            };
            let mut messages = assembler.assemble(&user_message, &history, &resolved_prompt, &memory_context);

            loop {
                let tools = if registry.is_empty() { None } else { Some(registry.to_json()) };

                let turn_result = match StreamExecutor::run(
                    provider.as_ref(),
                    messages.clone(),
                    &model,
                    temperature,
                    max_tokens,
                    tools,
                    &tx,
                ).await {
                    Ok(r) => r,
                    Err(e) => { let _ = tx.send(Err(e)).await; return; }
                };

                turns += 1;

                match turn_result {
                    TurnResult::Done(content) => {
                        {
                            let mut s = session.lock().await;
                            s.push(Message::user(&user_message));
                            s.push(Message::assistant(&content));
                        }

                        if let Some(mem) = &memory {
                            if let Err(e) = mem.store(&content).await {
                                let _ = tx.send(Err(GraphError::MemoryError(e))).await;
                                return;
                            }
                        }

                        let _ = tx.send(Ok(AgentEvent::Done { content, turns })).await;
                        return;
                    }
                    TurnResult::ToolCalls(calls, refs) => {
                        if turns >= max_turns {
                            let _ = tx.send(Err(GraphError::MaxTurnsReached { limit: max_turns })).await;
                            return;
                        }

                        messages.push(Message::assistant_tool_calls(refs));

                        let results = StreamExecutor::execute_tools(calls, &registry, tool_executor.as_ref(), &tx).await;
                        for (tool_call_id, result) in results {
                            messages.push(Message::tool_result(tool_call_id, result.output));
                        }
                    }
                }
            }
        });

        Box::pin(ReceiverStream::new(rx))
    }
}
