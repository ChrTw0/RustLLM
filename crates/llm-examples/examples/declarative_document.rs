/// Ejemplo: pipeline de análisis de documento con grafo declarativo
///
/// Demuestra:
/// - Node con ejecución paralela interna (tokio::join!) — parallel_summarize
/// - Nodos de decisión — select_best, evaluate
/// - Edge::conditional con múltiples ramas (high/low/approved)
/// - StateMerge custom — campos que acumulan vs campos que reemplazan
/// - Guard que detecta loops y detiene el grafo
/// - Checkpointer en memoria por run_id
/// - Por qué StateMerge supera a ReplaceState o append simple

use std::collections::HashMap;
use std::io::Write;
use std::sync::{Arc, Mutex};
use async_trait::async_trait;
use futures_util::StreamExt;
use tokio::sync::mpsc::Sender;
use llm_core::{CompletionRequest, LlmProvider, Message, StreamingProvider};
use llm_graph::{
    Graph, GraphEvent,
    declarative::node::Node,
    declarative::edge::Edge,
    declarative::guard::{Guard, GuardDecision},
    declarative::state::StateMerge,
    declarative::checkpoint::Checkpointer,
    error::GraphError,
};
use llm_providers::LocalProvider;

// ── Estado ────────────────────────────────────────────────────────────────────

#[derive(Clone, Debug, PartialEq)]
enum Severity { High, Low, Approved }

#[derive(Clone, Debug)]
struct DocumentState {
    // Input
    document:          String,
    // Acumulan — StateMerge los preserva entre nodos
    chunks:            Vec<String>,
    all_summaries:     Vec<String>,   // TODAS las versiones generadas
    guard_log:         Vec<String>,
    iterations:        usize,
    // Reemplazan — cada nodo sobreescribe
    summary_technical: String,
    summary_simple:    String,
    selected_summary:  String,
    critique:          String,
    severity:          Severity,
    final_output:      String,
}

impl DocumentState {
    fn new(document: impl Into<String>) -> Self {
        Self {
            document:          document.into(),
            chunks:            vec![],
            all_summaries:     vec![],
            guard_log:         vec![],
            iterations:        0,
            summary_technical: String::new(),
            summary_simple:    String::new(),
            selected_summary:  String::new(),
            critique:          String::new(),
            severity:          Severity::High,
            final_output:      String::new(),
        }
    }
}

// ── StateMerge custom ─────────────────────────────────────────────────────────
//
// Aquí se ve el valor vs ReplaceState o append simple:
//
// Con ReplaceState:
//   - parallel_summarize devuelve estado con summary_technical + summary_simple
//   - pero pierde chunks y guard_log del nodo anterior
//
// Con append simple:
//   - selected_summary sería "Technical...Simple..." concatenados — incorrecto
//   - iterations se concatenaría como texto
//
// Con AccumulateAndReplace:
//   - chunks, all_summaries, guard_log se preservan/acumulan
//   - selected_summary, critique, final_output se reemplazan
//   - iterations suma correctamente

struct AccumulateAndReplace;

impl StateMerge<DocumentState> for AccumulateAndReplace {
    fn merge(&self, current: DocumentState, update: DocumentState) -> DocumentState {
        let mut combined_chunks = current.chunks;
        for chunk in &update.chunks {
            if !combined_chunks.contains(chunk) {
                combined_chunks.push(chunk.clone());
            }
        }

        let mut combined_summaries = current.all_summaries;
        combined_summaries.extend(update.all_summaries);

        // guard_log lo escriben los guards directamente sobre state — no pasa por merge.
        // update.guard_log es siempre una copia del estado anterior, sumarlos duplicaría entradas.

        DocumentState {
            document:          update.document,
            chunks:            combined_chunks,          // acumula sin duplicados
            all_summaries:     combined_summaries,       // acumula solo deltas (nodos resetean si no producen)
            guard_log:         current.guard_log,        // guards escriben directo, merge solo preserva
            iterations:        update.iterations,  // el nodo ya parte del estado actual, reemplazar
            summary_technical: update.summary_technical, // reemplaza
            summary_simple:    update.summary_simple,    // reemplaza
            selected_summary:  update.selected_summary,  // reemplaza
            critique:          update.critique,          // reemplaza
            severity:          update.severity,          // reemplaza
            final_output:      update.final_output,      // reemplaza
        }
    }
}

// ── Helpers ───────────────────────────────────────────────────────────────────

async fn llm_complete(provider: &LocalProvider, system: &str, user: &str) -> Result<String, GraphError> {
    provider.complete(CompletionRequest {
        messages: vec![
            Message::system(system),
            Message::user(user),
        ],
        model:       "qwen3".to_string(),
        max_tokens:  Some(512),
        temperature: Some(0.3),
        tools:       None,
        tool_choice: None,
    }).await
    .map(|r| r.content)
    .map_err(|e| GraphError::NodeFailed { name: "llm".to_string(), reason: e.to_string() })
}

// ── Nodo 1: ChunkNode ─────────────────────────────────────────────────────────

struct ChunkNode;

#[async_trait]
impl Node<DocumentState> for ChunkNode {
    fn name(&self) -> &str { "chunk" }

    async fn run(&self, mut state: DocumentState) -> Result<DocumentState, GraphError> {
        println!("[chunk] splitting document into sections...");

        // División simple por párrafos no vacíos
        let chunks: Vec<String> = state.document
            .split("\n\n")
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();

        println!("[chunk] {} chunks produced", chunks.len());
        state.chunks = chunks;
        Ok(state)
    }
}

// ── Nodo 2: ParallelSummarizeNode ─────────────────────────────────────────────
// Aquí está el nodo paralelo — tokio::join! ejecuta ambas llamadas al LLM
// simultáneamente. Sin StateMerge correcto, perderíamos chunks del nodo anterior.

struct ParallelSummarizeNode {
    provider: LocalProvider,
}

#[async_trait]
impl Node<DocumentState> for ParallelSummarizeNode {
    fn name(&self) -> &str { "parallel_summarize" }

    async fn run(&self, mut state: DocumentState) -> Result<DocumentState, GraphError> {
        println!("[parallel_summarize] running technical + simple summaries in parallel...");

        let context = state.chunks.join("\n\n");

        // Ambas llamadas al LLM en paralelo — tokio::join! espera a las dos
        let (technical_result, simple_result) = tokio::join!(
            llm_complete(
                &self.provider,
                "You are a technical writer. Summarize the following for an expert audience. \
                 Use precise technical language. Be concise (3-5 sentences).",
                &context,
            ),
            llm_complete(
                &self.provider,
                "You are a science communicator. Summarize the following for a general audience. \
                 Use simple, clear language. Avoid jargon. Be concise (3-5 sentences).",
                &context,
            )
        );

        state.summary_technical = technical_result?;
        state.summary_simple    = simple_result?;

        // Registrar ambas versiones en all_summaries — StateMerge las acumulará
        state.all_summaries = vec![
            format!("[technical] {}", state.summary_technical),
            format!("[simple]    {}", state.summary_simple),
        ];

        println!("[parallel_summarize] both summaries ready");
        Ok(state)
    }
}

// ── Nodo 3: SelectBestNode ────────────────────────────────────────────────────
// Nodo de decisión: compara ambos summaries y elige el más adecuado

struct SelectBestNode {
    provider: LocalProvider,
}

#[async_trait]
impl Node<DocumentState> for SelectBestNode {
    fn name(&self) -> &str { "select_best" }

    async fn run(&self, mut state: DocumentState) -> Result<DocumentState, GraphError> {
        println!("[select_best] comparing summaries to choose the best approach...");

        let prompt = format!(
            "You have two summaries of the same document:\n\n\
             TECHNICAL:\n{}\n\n\
             SIMPLE:\n{}\n\n\
             Choose the better one as a base and improve it slightly. \
             Return ONLY the improved summary, no explanations.",
            state.summary_technical, state.summary_simple
        );

        let selected = llm_complete(
            &self.provider,
            "You are an editor selecting and improving the best summary.",
            &prompt,
        ).await?;

        state.selected_summary = selected.clone();
        // Registrar la versión seleccionada — StateMerge acumulará con las anteriores
        state.all_summaries = vec![format!("[selected] {}", selected)];
        state.iterations += 1;
        Ok(state)
    }
}

// ── Nodo 4: CritiqueNode ──────────────────────────────────────────────────────

struct CritiqueNode {
    provider:  LocalProvider,
    event_tx:  Mutex<Option<Arc<Sender<Result<GraphEvent<DocumentState>, GraphError>>>>>,
}

impl CritiqueNode {
    fn new(provider: LocalProvider) -> Self {
        Self { provider, event_tx: Mutex::new(None) }
    }
}

#[async_trait]
impl Node<DocumentState> for CritiqueNode {
    fn name(&self) -> &str { "critique" }

    fn set_event_sender(&self, tx: Arc<Sender<Result<GraphEvent<DocumentState>, GraphError>>>) {
        *self.event_tx.lock().unwrap() = Some(tx);
    }

    async fn run(&self, mut state: DocumentState) -> Result<DocumentState, GraphError> {
        println!("[critique] streaming analysis...");

        let prompt = format!(
            "Analyze this summary critically:\n\n{}\n\n\
             List specific issues: missing key points, inaccuracies, clarity problems. \
             End with either 'SEVERITY: HIGH' or 'SEVERITY: LOW' or 'SEVERITY: APPROVED'.",
            state.selected_summary
        );

        let request = CompletionRequest {
            messages: vec![
                Message::system("You are a critical editor. Be specific and honest about weaknesses."),
                Message::user(&prompt),
            ],
            model:       "qwen3".to_string(),
            max_tokens:  Some(512),
            temperature: Some(0.3),
            tools:       None,
            tool_choice: None,
        };

        let mut stream = self.provider.complete_stream(request).await
            .map_err(|e| GraphError::NodeFailed { name: "critique".to_string(), reason: e.to_string() })?;

        let tx = self.event_tx.lock().unwrap().clone();
        let mut full_content = String::new();

        while let Some(result) = stream.next().await {
            let token = result.map_err(|e| GraphError::NodeFailed {
                name: "critique".to_string(), reason: e.to_string(),
            })?;

            if token.done { break; }

            if !token.content.is_empty() {
                full_content.push_str(&token.content);
                // Emitir token al stream del grafo si está en modo stream_run
                if let Some(ref t) = tx {
                    let _ = t.send(Ok(GraphEvent::<DocumentState>::Token {
                        node:  "critique".to_string(),
                        token: token.content,
                    })).await;
                } else {
                    // En modo run() normal — print directo
                    print!("{}", &full_content[full_content.len() - full_content.len()..]);
                    std::io::stdout().flush().ok();
                }
            }
        }

        state.critique     = full_content;
        state.all_summaries = vec![];   // critique no produce summaries — delta vacío para el merge
        println!("\n[critique] done");
        Ok(state)
    }
}

// ── Nodo 5: EvaluateNode ──────────────────────────────────────────────────────
// Nodo de decisión: lee la crítica y determina la severidad

struct EvaluateNode;

#[async_trait]
impl Node<DocumentState> for EvaluateNode {
    fn name(&self) -> &str { "evaluate" }

    async fn run(&self, mut state: DocumentState) -> Result<DocumentState, GraphError> {
        let critique_upper = state.critique.to_uppercase();

        state.all_summaries = vec![];   // evaluate no produce summaries — delta vacío para el merge
        state.severity = if critique_upper.contains("SEVERITY: APPROVED") {
            println!("[evaluate] → APPROVED");
            Severity::Approved
        } else if critique_upper.contains("SEVERITY: HIGH") {
            println!("[evaluate] → HIGH severity — needs deep refinement");
            Severity::High
        } else {
            println!("[evaluate] → LOW severity — needs light refinement");
            Severity::Low
        };

        Ok(state)
    }
}

// ── Nodo 6: DeepRefineNode ────────────────────────────────────────────────────

struct DeepRefineNode {
    provider: LocalProvider,
}

#[async_trait]
impl Node<DocumentState> for DeepRefineNode {
    fn name(&self) -> &str { "deep_refine" }

    async fn run(&self, mut state: DocumentState) -> Result<DocumentState, GraphError> {
        println!("[deep_refine] rewriting summary from scratch based on critique...");

        let prompt = format!(
            "Original summary:\n{}\n\nCritique:\n{}\n\n\
             The critique found major issues. Rewrite the summary completely, \
             addressing all issues mentioned. Return ONLY the new summary.",
            state.selected_summary, state.critique
        );

        let refined = llm_complete(
            &self.provider,
            "You are an expert writer doing a complete rewrite.",
            &prompt,
        ).await?;

        state.selected_summary = refined.clone();
        state.all_summaries    = vec![format!("[deep_refined] {}", refined)];
        state.iterations      += 1;
        Ok(state)
    }
}

// ── Nodo 7: LightRefineNode ───────────────────────────────────────────────────

struct LightRefineNode {
    provider: LocalProvider,
}

#[async_trait]
impl Node<DocumentState> for LightRefineNode {
    fn name(&self) -> &str { "light_refine" }

    async fn run(&self, mut state: DocumentState) -> Result<DocumentState, GraphError> {
        println!("[light_refine] applying minor tweaks based on critique...");

        let prompt = format!(
            "Summary:\n{}\n\nMinor issues found:\n{}\n\n\
             Make only small improvements to address these minor issues. \
             Return ONLY the improved summary.",
            state.selected_summary, state.critique
        );

        let refined = llm_complete(
            &self.provider,
            "You are an editor making minor polish edits.",
            &prompt,
        ).await?;

        state.selected_summary = refined.clone();
        state.all_summaries    = vec![format!("[light_refined] {}", refined)];
        state.iterations      += 1;
        Ok(state)
    }
}

// ── Nodo 8: PublishNode ───────────────────────────────────────────────────────

struct PublishNode;

#[async_trait]
impl Node<DocumentState> for PublishNode {
    fn name(&self) -> &str { "publish" }

    async fn run(&self, mut state: DocumentState) -> Result<DocumentState, GraphError> {
        println!("[publish] formatting final output...");
        state.all_summaries = vec![];   // publish no produce summaries — delta vacío para el merge
        state.final_output = format!(
            "# Document Summary\n\n{}\n\n---\nIterations: {} | Versions generated: {}",
            state.selected_summary,
            state.iterations,
            state.all_summaries.len(),
        );
        Ok(state)
    }
}

// ── Guard ─────────────────────────────────────────────────────────────────────

struct IterationGuard {
    max_iterations: usize,
}

#[async_trait]
impl Guard<DocumentState> for IterationGuard {
    async fn check(&self, from: &str, to: &str, mut state: DocumentState) -> GuardDecision<DocumentState> {
        let entry = format!("[guard] {} → {} (iteration {})", from, to, state.iterations);
        println!("{entry}");
        state.guard_log.push(entry);

        if state.iterations >= self.max_iterations {
            GuardDecision::Halt(format!(
                "max iterations ({}) reached — forcing publish with current summary",
                self.max_iterations
            ))
        } else {
            GuardDecision::Modify(state)
        }
    }
}

// ── Checkpointer ──────────────────────────────────────────────────────────────

struct InMemoryCheckpointer {
    store: Mutex<HashMap<String, (String, DocumentState)>>,
}

impl InMemoryCheckpointer {
    fn new() -> Self {
        Self { store: Mutex::new(HashMap::new()) }
    }
}

#[async_trait]
impl Checkpointer<DocumentState> for InMemoryCheckpointer {
    async fn save(&self, run_id: &str, node: &str, state: &DocumentState) -> Result<(), GraphError> {
        self.store.lock().unwrap()
            .insert(run_id.to_string(), (node.to_string(), state.clone()));
        println!("[checkpoint] saved at '{node}' — summaries so far: {}", state.all_summaries.len());
        Ok(())
    }

    async fn load(&self, run_id: &str) -> Result<Option<(String, DocumentState)>, GraphError> {
        Ok(self.store.lock().unwrap().get(run_id).cloned())
    }
}

// ── Main ──────────────────────────────────────────────────────────────────────

#[tokio::main]
async fn main() {
    let model    = "qwen3";
    let base_url = "http://localhost:8080";

    let document = "\
Rust is a systems programming language focused on safety, speed, and concurrency. \
It achieves memory safety without a garbage collector through its ownership system.

The ownership model ensures that each value has a single owner at any time. \
When the owner goes out of scope, the value is dropped automatically. \
This eliminates entire classes of bugs like use-after-free and double-free.

Borrowing allows references to values without taking ownership. \
Rust enforces that either one mutable reference or multiple immutable references \
exist at any time, preventing data races at compile time.

Lifetimes are annotations that help the compiler verify that references are valid \
for as long as they are used. They make the ownership system explicit when needed.

Async/await in Rust is built on a zero-cost abstraction model. \
The Tokio runtime provides an executor for async tasks with work-stealing scheduling.";

    let graph = Graph::new(Box::new(AccumulateAndReplace))
        .with_node(Box::new(ChunkNode))
        .with_node(Box::new(ParallelSummarizeNode {
            provider: LocalProvider::new(base_url, model),
        }))
        .with_node(Box::new(SelectBestNode {
            provider: LocalProvider::new(base_url, model),
        }))
        .with_node(Box::new(CritiqueNode::new(LocalProvider::new(base_url, model))))
        .with_node(Box::new(EvaluateNode))
        .with_node(Box::new(DeepRefineNode {
            provider: LocalProvider::new(base_url, model),
        }))
        .with_node(Box::new(LightRefineNode {
            provider: LocalProvider::new(base_url, model),
        }))
        .with_node(Box::new(PublishNode))
        // chunk → parallel_summarize → select_best → critique → evaluate
        .with_edge(Edge::direct("chunk", "parallel_summarize"))
        .with_edge(Edge::direct("parallel_summarize", "select_best"))
        .with_edge(Edge::direct("select_best", "critique"))
        .with_edge(Edge::direct("critique", "evaluate"))
        // evaluate → conditional: 3 ramas según severidad
        .with_edge(Edge::conditional("evaluate", |s: &DocumentState| {
            match s.severity {
                Severity::High     => "deep_refine".to_string(),
                Severity::Low      => "light_refine".to_string(),
                Severity::Approved => "publish".to_string(),
            }
        }))
        // refinement loops back to critique
        .with_edge(Edge::direct("deep_refine", "critique"))
        .with_edge(Edge::direct("light_refine", "publish"))
        .with_guard(Box::new(IterationGuard { max_iterations: 6 }))
        .with_checkpointer(Box::new(InMemoryCheckpointer::new()))
        .with_entry("chunk")
        .with_end("publish");

    println!("=== Declarative Document Pipeline (streaming) ===\n");

    let mut stream = graph.stream_run(DocumentState::new(document));
    let mut final_state: Option<DocumentState> = None;

    while let Some(event) = stream.next().await {
        match event {
            Ok(GraphEvent::NodeStarted { name }) => {
                println!("\n▶ [{name}] started");
            }
            Ok(GraphEvent::Token { node, token }) => {
                let _ = node;
                print!("{token}");
                std::io::stdout().flush().ok();
            }
            Ok(GraphEvent::NodeDone { name }) => {
                println!("\n✓ [{name}] done");
            }
            Ok(GraphEvent::GuardFired { from, to }) => {
                println!("  → guard: {from} → {to}");
            }
            Ok(GraphEvent::CheckpointSaved { node }) => {
                println!("  ✦ checkpoint saved at '{node}'");
            }
            Ok(GraphEvent::Done { state }) => {
                println!("\n=== Pipeline complete ===");
                final_state = Some(state);
                break;
            }
            Err(GraphError::HaltedByGuard { node, reason }) => {
                eprintln!("\n[halted at '{node}'] {reason}");
                break;
            }
            Err(e) => {
                eprintln!("\nPipeline error: {e}");
                break;
            }
        }
    }

    if let Some(state) = final_state {
        println!("\n{}", state.final_output);

        println!("\n=== StateMerge en acción ===");
        println!("Chunks preservados:              {}", state.chunks.len());
        println!("Versiones generadas (all_summaries): {}", state.all_summaries.len());
        for (i, s) in state.all_summaries.iter().enumerate() {
            println!("  [{}] {}", i + 1, &s[..s.len().min(80)]);
        }
        println!("\n=== Guard Log ===");
        for entry in &state.guard_log {
            println!("{entry}");
        }
    }
}
