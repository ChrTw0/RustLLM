/// Ejemplo: pipeline declarativo con LLM local
///
/// Demuestra:
/// - Graph<S> con estado enriquecido
/// - Node que llama al LLM local
/// - Edge::conditional que decide el flujo según el estado
/// - Guard que loguea transiciones y detiene si hay demasiados turns
/// - StateMerge custom que acumula el log
/// - Checkpointer en memoria

use std::collections::HashMap;
use std::sync::Mutex;
use async_trait::async_trait;
use llm_core::{CompletionRequest, LlmProvider, Message};
use llm_graph::{
    Graph,
    declarative::node::Node,
    declarative::edge::Edge,
    declarative::guard::{Guard, GuardDecision},
    declarative::state::StateMerge,
    declarative::checkpoint::Checkpointer,
    error::GraphError,
};
use llm_providers::LocalProvider;

// ── Estado ────────────────────────────────────────────────────────────────────

#[derive(Clone, Debug)]
struct PipelineState {
    input:     String,
    output:    String,
    turns:     usize,
    guard_log: Vec<String>,
}

impl PipelineState {
    fn new(input: impl Into<String>) -> Self {
        Self {
            input:     input.into(),
            output:    String::new(),
            turns:     0,
            guard_log: vec![],
        }
    }
}

// ── StateMerge custom: acumula guard_log, reemplaza el resto ──────────────────

struct AccumulateLogs;

impl StateMerge<PipelineState> for AccumulateLogs {
    fn merge(&self, current: PipelineState, mut update: PipelineState) -> PipelineState {
        // Preservar el log acumulado de transiciones anteriores
        let mut combined = current.guard_log;
        combined.extend(update.guard_log);
        update.guard_log = combined;
        update
    }
}

// ── Nodos ─────────────────────────────────────────────────────────────────────

struct ExpandNode {
    provider: LocalProvider,
    model:    String,
}

#[async_trait]
impl Node<PipelineState> for ExpandNode {
    fn name(&self) -> &str { "expand" }

    async fn run(&self, mut state: PipelineState) -> Result<PipelineState, GraphError> {
        println!("[expand] Expanding: {}", state.input);

        let response = self.provider.complete(CompletionRequest {
            messages: vec![
                Message::system("You are an expert. Expand the given topic into 2-3 key points. Be concise."),
                Message::user(&state.input),
            ],
            model:       self.model.clone(),
            max_tokens:  Some(256),
            temperature: Some(0.7),
            tools:       None,
            tool_choice: None,
        }).await.map_err(|e| GraphError::NodeFailed {
            name:   "expand".to_string(),
            reason: e.to_string(),
        })?;

        state.output = response.content;
        state.turns += 1;
        Ok(state)
    }
}

struct SummarizeNode {
    provider: LocalProvider,
    model:    String,
}

#[async_trait]
impl Node<PipelineState> for SummarizeNode {
    fn name(&self) -> &str { "summarize" }

    async fn run(&self, mut state: PipelineState) -> Result<PipelineState, GraphError> {
        println!("[summarize] Summarizing output...");

        let response = self.provider.complete(CompletionRequest {
            messages: vec![
                Message::system("Summarize the following in one sentence."),
                Message::user(&state.output),
            ],
            model:       self.model.clone(),
            max_tokens:  Some(128),
            temperature: Some(0.3),
            tools:       None,
            tool_choice: None,
        }).await.map_err(|e| GraphError::NodeFailed {
            name:   "summarize".to_string(),
            reason: e.to_string(),
        })?;

        state.output = response.content;
        state.turns += 1;
        Ok(state)
    }
}

// Nodo de revisión — solo si el output es muy corto
struct ReviewNode {
    provider: LocalProvider,
    model:    String,
}

#[async_trait]
impl Node<PipelineState> for ReviewNode {
    fn name(&self) -> &str { "review" }

    async fn run(&self, mut state: PipelineState) -> Result<PipelineState, GraphError> {
        println!("[review] Output too short, requesting elaboration...");

        let response = self.provider.complete(CompletionRequest {
            messages: vec![
                Message::system("The following response is too brief. Please elaborate with more detail."),
                Message::user(&state.output),
            ],
            model:       self.model.clone(),
            max_tokens:  Some(256),
            temperature: Some(0.5),
            tools:       None,
            tool_choice: None,
        }).await.map_err(|e| GraphError::NodeFailed {
            name:   "review".to_string(),
            reason: e.to_string(),
        })?;

        state.output = response.content;
        state.turns += 1;
        Ok(state)
    }
}

// ── Guard: loguea transiciones, detiene si turns > 5 ─────────────────────────

struct TransitionGuard {
    max_turns: usize,
}

#[async_trait]
impl Guard<PipelineState> for TransitionGuard {
    async fn check(&self, from: &str, to: &str, mut state: PipelineState) -> GuardDecision<PipelineState> {
        let entry = format!("[guard] {} → {} (turn {})", from, to, state.turns);
        println!("{entry}");
        state.guard_log.push(entry);

        if state.turns >= self.max_turns {
            GuardDecision::Halt(format!("max turns ({}) reached", self.max_turns))
        } else {
            GuardDecision::Modify(state)
        }
    }
}

// ── Checkpointer en memoria ───────────────────────────────────────────────────

struct InMemoryCheckpointer {
    store: Mutex<HashMap<String, (String, PipelineState)>>,
}

impl InMemoryCheckpointer {
    fn new() -> Self {
        Self { store: Mutex::new(HashMap::new()) }
    }
}

#[async_trait]
impl Checkpointer<PipelineState> for InMemoryCheckpointer {
    async fn save(&self, run_id: &str, node: &str, state: &PipelineState) -> Result<(), GraphError> {
        self.store.lock().unwrap()
            .insert(run_id.to_string(), (node.to_string(), state.clone()));
        println!("[checkpoint] saved at node '{node}' for run '{run_id}'");
        Ok(())
    }

    async fn load(&self, run_id: &str) -> Result<Option<(String, PipelineState)>, GraphError> {
        Ok(self.store.lock().unwrap().get(run_id).cloned())
    }
}

// ── Main ──────────────────────────────────────────────────────────────────────

#[tokio::main]
async fn main() {
    let model    = "qwen3";
    let base_url = "http://localhost:8080";

    let graph = Graph::new(Box::new(AccumulateLogs))
        .with_node(Box::new(ExpandNode {
            provider: LocalProvider::new(base_url, model),
            model:    model.to_string(),
        }))
        .with_node(Box::new(SummarizeNode {
            provider: LocalProvider::new(base_url, model),
            model:    model.to_string(),
        }))
        .with_node(Box::new(ReviewNode {
            provider: LocalProvider::new(base_url, model),
            model:    model.to_string(),
        }))
        // expand → conditional: si el output es corto va a review, si no a summarize
        .with_edge(Edge::conditional("expand", |state: &PipelineState| {
            if state.output.len() < 100 {
                "review".to_string()
            } else {
                "summarize".to_string()
            }
        }))
        .with_edge(Edge::direct("review", "summarize"))
        .with_guard(Box::new(TransitionGuard { max_turns: 5 }))
        .with_checkpointer(Box::new(InMemoryCheckpointer::new()))
        .with_entry("expand")
        .with_end("summarize");

    let initial = PipelineState::new("What is the difference between RAG and fine-tuning in LLMs?");

    println!("=== Declarative Pipeline ===\n");
    println!("Input: {}\n", initial.input);

    match graph.run(initial).await {
        Ok(final_state) => {
            println!("\n=== Result ===");
            println!("Output:  {}", final_state.output);
            println!("Turns:   {}", final_state.turns);
            println!("\n=== Guard Log ===");
            for entry in &final_state.guard_log {
                println!("{entry}");
            }
        }
        Err(e) => eprintln!("Pipeline error: {e}"),
    }
}
