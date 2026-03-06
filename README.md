# RustLLM

A modular SDK for building LLM applications in Rust. Conceptually equivalent to LangGraph or LlamaIndex — designed from scratch with strict SOLID principles and idiomatic Rust.

---

## Philosophy

Most LLM SDKs are ports from Python or JavaScript. This one is not.

RustLLM is built around three ideas:

**1. Traits as contracts, not classes.**
Every capability is a trait. Providers, memory, tools, nodes, guards — all are traits the user implements or substitutes. The SDK never locks you into a concrete type.

**2. Two orchestration paradigms, one SDK.**
Some problems need a dynamic loop that reacts to tool calls mid-stream. Others need a static pipeline with explicit control flow. RustLLM provides both without forcing you to choose a single model.

**3. Composable primitives over opinionated frameworks.**
The SDK gives you the building blocks. You decide how to assemble them. The prebuilt facades (`RagEngine`, `Agent`) are conveniences — not the only way.

---

## Workspace Structure

```
crates/
├── llm-core/        # Pure LLM contracts: providers, messages, errors
├── llm-providers/   # HTTP implementations: LocalProvider, OpenAI, Anthropic
├── llm-graph/       # Orchestration: reactive/ and declarative/
├── llm-rag/         # RAG tools: chunking, embedding, vector store, retrieval
├── llm-runtime/     # Simple entry point: invoke() and stream()
└── llm-examples/    # Runnable end-to-end examples
```

**Dependency rule:** no internal crate depends on another internal crate except `llm-core`.

```
llm-core
    ↑
    ├── llm-providers
    ├── llm-graph
    ├── llm-rag
    └── llm-runtime
                ↑
            llm-examples
```

---

## The Two Paradigms

### Reactive — dynamic loop

The agent intercepts the stream token by token. It detects tool calls as they arrive and reacts without waiting for the LLM to finish. Inspired by OpenClaw.

```rust
use llm_graph::Agent;

let agent = Agent::new(provider, "You are a helpful assistant.", "qwen3")
    .with_tool(Box::new(CalculatorTool))
    .with_memory(Box::new(my_memory))
    .with_max_turns(5);

let mut stream = agent.stream("What is 42 * 7?").await;
while let Some(event) = stream.next().await {
    match event? {
        AgentEvent::Token { content, .. }    => print!("{content}"),
        AgentEvent::ToolStart { name, .. }   => println!("\n[tool] {name}"),
        AgentEvent::Done { content, turns }  => println!("\nDone in {turns} turn(s)"),
    }
}
```

### Declarative — static graph

The flow is defined before execution as a graph of nodes and edges. State flows through nodes, edges route between them, guards intercept transitions. Inspired by LangGraph.

```rust
use llm_graph::{Graph, declarative::{node::Node, edge::Edge}};

let graph = Graph::new(Box::new(ReplaceState))
    .with_node(Box::new(ExtractNode { provider }))
    .with_node(Box::new(SummarizeNode { provider }))
    .with_node(Box::new(ReviewNode { provider }))
    .with_edge(Edge::conditional("extract", |s: &MyState| {
        if s.needs_summary { "summarize".into() } else { "review".into() }
    }))
    .with_edge(Edge::direct("summarize", "review"))
    .with_guard(Box::new(IterationGuard { max: 5 }))
    .with_entry("extract")
    .with_end("review");

// blocking — returns final state
let state = graph.run(MyState::new(input)).await?;

// streaming — emits events + final state in Done
let mut stream = graph.stream_run(MyState::new(input));
while let Some(event) = stream.next().await {
    match event? {
        GraphEvent::Token { token, .. }  => print!("{token}"),
        GraphEvent::Done { state }       => { /* final state, no re-run needed */ break; }
        _ => {}
    }
}
```

---

## Core Traits

### `llm-core`

```rust
// Completion
pub trait LlmProvider: Send + Sync {
    async fn complete(&self, req: CompletionRequest) -> Result<CompletionResponse, LlmError>;
}

// Streaming — opt-in
pub trait StreamingProvider: Send + Sync {
    async fn complete_stream(&self, req: CompletionRequest) -> Result<TokenStream, LlmError>;
}

// Embeddings — opt-in
pub trait EmbeddingProvider: Send + Sync {
    async fn embed(&self, texts: Vec<String>) -> Result<Vec<Vec<f32>>, LlmError>;
}
```

### `llm-graph`

```rust
// Reactive
pub trait Tool: Send + Sync {
    fn name(&self) -> &str;
    fn description(&self) -> &str;
    fn parameters(&self) -> serde_json::Value;
    async fn call(&self, args: serde_json::Value) -> Result<ToolResult, GraphError>;
}

pub trait Memory: Send + Sync {
    async fn search(&self, query: &str, top_k: usize) -> Result<Vec<String>, MemoryError>;
    async fn store(&self, content: &str) -> Result<(), MemoryError>;
}

// Declarative
pub trait Node<S>: Send + Sync where S: Clone + Send + 'static {
    fn name(&self) -> &str;
    async fn run(&self, state: S) -> Result<S, GraphError>;
    // opt-in: implement to emit Token events during stream_run
    fn set_event_sender(&self, _tx: Arc<Sender<Result<GraphEvent<S>, GraphError>>>) {}
}

pub trait StateMerge<S>: Send + Sync {
    fn merge(&self, current: S, update: S) -> S;
}

pub trait Guard<S>: Send + Sync where S: Clone + Send + 'static {
    async fn check(&self, from: &str, to: &str, state: S) -> GuardDecision<S>;
}
```

---

## Providers

```rust
use llm_providers::LocalProvider;

// llama.cpp / Ollama / LM Studio — any OpenAI-compatible endpoint
let provider = LocalProvider::new("http://localhost:8080", "qwen3");

// With model-specific parameters (e.g. thinking mode)
let provider = LocalProvider::new(base_url, model)
    .with_extra_body(serde_json::json!({ "enable_thinking": false })
        .as_object().unwrap().clone());
```

OpenAI and Anthropic providers follow the same interface — swap without changing orchestration code.

---

## StateMerge

`StateMerge` controls how the graph merges the state returned by a node with the state before the node ran. This is where you define accumulation vs replacement semantics.

```rust
struct AccumulateAndReplace;

impl StateMerge<DocumentState> for AccumulateAndReplace {
    fn merge(&self, current: DocumentState, update: DocumentState) -> DocumentState {
        // Accumulate — extend without duplicates
        let mut chunks = current.chunks;
        for chunk in &update.chunks {
            if !chunks.contains(chunk) { chunks.push(chunk.clone()); }
        }

        // Accumulate — extend always (node returns only its delta)
        let mut summaries = current.all_summaries;
        summaries.extend(update.all_summaries);

        DocumentState {
            chunks,
            all_summaries: summaries,
            // Replace — node already has the running total
            selected_summary: update.selected_summary,
            critique:         update.critique,
            severity:         update.severity,
            // Guards write directly to state — use current, not update
            guard_log:        current.guard_log,
            iterations:       update.iterations,
            ..update
        }
    }
}
```

**Key rule for accumulation fields:** nodes must return only their **delta** (new items), not the full accumulated list. If a node produces nothing for that field, set it to `vec![]`. Otherwise the merge doubles existing entries.

---

## RAG

```rust
use llm_rag::RagEngine;

// Prebuilt facade — index and query in two calls
let engine = RagEngine::new(chunker, indexer, llm_provider, "qwen3");
engine.index_doc("doc-1", content).await?;
let answer = engine.query_doc("What is ownership in Rust?", 5).await?;

// Primitives — compose with declarative/ for custom pipelines
use llm_rag::{Chunker, Retriever, VectorStore};
```

`RagEngine` does not implement `Memory`. They are separate concerns — one is a RAG facade, the other is an orchestration contract. You bridge them in your own code.

---

## Examples

All examples run against a local OpenAI-compatible endpoint (llama.cpp, Ollama, LM Studio):

| Example | Demonstrates |
|---|---|
| `llama_chat.rs` | Basic completion with `LocalProvider` |
| `llama_stream.rs` | Streaming tokens with `StreamingProvider` |
| `agent_tool.rs` | Reactive agent with tool calls |
| `reactive_memory.rs` | Reactive agent with memory + streaming |
| `declarative_pipeline.rs` | Simple declarative graph with conditional edges |
| `declarative_document.rs` | Full declarative pipeline: parallel nodes, streaming, StateMerge, guards, checkpointer |
| `rag_local.rs` | RAG pipeline with local embeddings |

```bash
cargo run --example llama_chat
cargo run --example declarative_document
cargo run --example reactive_memory
```

---

## Error Design

Each crate owns its errors. Lower-level errors propagate upward via `#[from]`.

```
llm-core   → LlmError
llm-graph  → MemoryError, GraphError  (wraps LlmError)
llm-rag    → RagError                 (wraps LlmError)
```

No `anyhow` inside the SDK — every error variant is named and carries context. `anyhow` is available for consumers who prefer it.

---

## SOLID Applied

| Principle | Example |
|---|---|
| **SRP** | `StreamExecutor` handles one turn. `Session` holds history. `ContextAssembler` builds messages. None know about each other. |
| **OCP** | New provider: implement `LlmProvider`. New node: implement `Node<S>`. Nothing existing changes. |
| **LSP** | `LocalProvider` and `OpenAiProvider` are interchangeable — `Agent` never sees the concrete type. |
| **ISP** | `StreamingProvider`, `EmbeddingProvider`, `LogprobProvider` are separate traits. Implement only what you need. |
| **DIP** | `Agent` depends on `Arc<dyn StreamingProvider>`, not `LocalProvider`. `Graph` depends on `Box<dyn Node<S>>`, not concrete nodes. |

---

## Requirements

- Rust 1.75+ (async traits in traits)
- A running LLM endpoint for the examples (llama.cpp, Ollama, LM Studio)

---

## Status

The SDK is functional and tested end-to-end with local models. Production-readiness items:

- `AnthropicProvider` — implements `LlmProvider` only, not `StreamingProvider` yet
- No automated tests — verified via examples
- `tracing` instrumentation — declared, not yet wired up
