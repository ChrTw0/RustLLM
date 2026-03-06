# RustLLM — Arquitectura y Filosofía

> Documento vivo. Refleja el estado actual del proyecto y las decisiones de diseño tomadas.

---

## 1. Propósito

Este proyecto es un SDK modular para construir aplicaciones LLM en Rust, equivalente en concepto a LangGraph, LlamaIndex, u OpenClaw — pero diseñado desde cero con los principios de Rust y SOLID estrictos.

**Objetivos concretos:**

- Proveer abstracciones reutilizables para LLM providers, agentes con tools, y pipelines RAG
- Ser agnóstico al proveedor: OpenAI, Anthropic, OpenRouter, y modelos locales (llama.cpp, Ollama, LM Studio) son intercambiables
- Exponer bloques componibles que cualquier proyecto puede ensamblar — el SDK no es ningún producto en particular, es la base
- Aprender Rust idiomático: traits como contratos, errores precisos por dominio, ownership sin fricciones

**Lo que NO es:**

- No es un wrapper de Python/JS portado a Rust
- No intenta ser compatible con APIs externas en su estructura interna
- No sacrifica precisión de errores por conveniencia

---

## 2. Filosofía de los dos paradigmas de orquestación

El crate `llm-graph` soporta dos formas de construir agentes, con nombres que describen el mecanismo de ejecución:

| Módulo | Paradigma | Descripción |
|---|---|---|
| `reactive/` | **Reactivo** | El agente intercepta el stream en tiempo real. Detecta tool calls mientras fluyen los tokens y reacciona sin esperar a que el LLM termine. Inspirado en OpenClaw. |
| `declarative/` | **Declarativo** | El flujo se define antes de ejecutarse como un grafo de nodos y edges. Inspirado en LangGraph. |

```rust
use llm_graph::reactive::Agent;    // loop dinámico, intercepta mid-stream
use llm_graph::declarative::Graph; // flujo estático, nodos predefinidos
```

La elección de nombres es intencional: `reactive` y `declarative` describen **cómo funciona**, no conceptos abstractos del dominio LLM como "agente" o "grafo" que ya tienen significado previo cargado en otras librerías.

---

## 3. Filosofía del RAG

`llm-rag` no es un "módulo RAG monolítico" — es una caja de herramientas con dos niveles:

**Primitivas** — bloques independientes que el usuario ensambla:
- `Chunker` — divide documentos en fragmentos indexables
- `EmbeddingProvider` — texto → vector
- `VectorStore` — almacena y busca por similitud coseno
- `Retriever` — dado un query, recupera los `SearchResult` más relevantes
- `Reranker` — reordena resultados por logprobs

**Prebuilt** — facade conveniente para el caso común:
- `RagEngine` — encapsula todo el pipeline en `index_doc()` y `query_doc()`

El usuario tiene dos caminos:

```rust
// Camino simple — RagEngine hace todo
let engine = RagEngine::new(chunker, indexer, llm, "qwen3");
engine.index_doc("doc-1", content).await?;
engine.query_doc("pregunta", 5).await?;

// Camino flexible — primitivas con declarative/
Graph::new(Box::new(ReplaceState))
    .with_node(Box::new(RetrieveNode::new(Retriever::new(...))))
    .with_node(Box::new(SynthesizeNode::new(llm)))
    .with_edge(Edge::direct("retrieve", "synthesize"))
    ...
```

`RagEngine` **no implementa `Memory`** — ese contrato es de orquestación. El usuario implementa `Memory` usando las herramientas de `llm-rag` si lo necesita. Similar a cómo LangGraph provee herramientas prebuilt pero el usuario decide cómo conectarlas.

---

## 4. Estructura del Workspace

```
RustLLM/
├── Cargo.toml               ← workspace raíz, dependencias compartidas
└── crates/
    ├── llm-core/            ← contratos LLM puros (traits, tipos, errores)
    ├── llm-providers/       ← implementaciones HTTP de proveedores LLM
    ├── llm-graph/           ← orquestación: reactive/ y declarative/
    ├── llm-rag/             ← herramientas RAG (chunking → embedding → búsqueda)
    ├── llm-runtime/         ← wrapper de entrada simple (invoke/stream)
    └── llm-examples/        ← ejemplos ejecutables
```

### Grafo de dependencias

```
llm-core
    ↑           (todos dependen de core, nadie más)
    ├── llm-providers
    ├── llm-graph
    ├── llm-rag
    └── llm-runtime
                ↑
            llm-examples  (consume todo)
```

**Regla invariante:** ningún crate interno puede depender de otro crate interno excepto `llm-core`.

### Responsabilidad por crate

| Crate | Responsabilidad |
|---|---|
| `llm-core` | Contratos LLM puros: providers, mensajes, errores, Runnable/Streamable |
| `llm-providers` | Implementaciones HTTP: Anthropic, OpenAI, OpenRouter, LocalProvider |
| `llm-graph` | Orquestación: Memory, ContextAssembler, reactive/, declarative/ |
| `llm-rag` | Herramientas RAG: Chunker, Embedder, VectorStore, Retriever, RagEngine |
| `llm-runtime` | Punto de entrada simple: `invoke()` y `stream()` sin lógica extra |
| `llm-examples` | Ejemplos end-to-end ejecutables |

### Por qué `Memory` y `ContextAssembler` viven en `llm-graph` y no en `llm-core`

`llm-core` contiene solo lo necesario para **hablar con un LLM** — tipos de mensajes, requests, providers. `Memory` y `ContextAssembler` son conceptos de **orquestación** — cómo el agente recuerda y cómo prepara el contexto. Si el usuario construye su propio orquestador con `declarative/`, podría no necesitar ni `Memory` ni `ContextAssembler` tal como están definidos.

### Por qué `Indexable` y `Queryable` viven en `llm-rag` y no en `llm-core`

Son traits de RAG — indexar documentos y consultar sobre ellos no es un concepto del dominio LLM puro. `llm-runtime` expone solo `Runnable` y `Streamable`, que sí son genéricos.

### Estructura interna de `llm-graph/src/`

```
context.rs      ← trait ContextAssembler
memory.rs       ← trait Memory
error.rs        ← MemoryError + GraphError

reactive/
├── mod.rs          ← Agent: orquestación del loop, builders, impl Runnable/Streamable
├── context.rs      ← DefaultContextAssembler: construye Vec<Message> para el LLM
├── executor.rs     ← StreamExecutor: procesa un turno del stream, detecta tool calls
├── session.rs      ← Session: historial de mensajes + skills inyectadas
├── event.rs        ← AgentEvent: Token | ToolStart | ToolEnd | Done
└── tool.rs         ← Tool trait, ToolRegistry, ToolExecutor trait, DirectExecutor

declarative/
├── mod.rs          ← Graph<S>: registra nodos/edges/guards, ejecuta el flujo
├── node.rs         ← trait Node<S>: unidad de trabajo
├── edge.rs         ← Edge<S>: Direct y Conditional con resolver
├── state.rs        ← trait StateMerge<S> + ReplaceState por defecto
├── guard.rs        ← trait Guard<S> + GuardDecision (Continue/Modify/Halt)
└── checkpoint.rs   ← trait Checkpointer<S>: persiste/recupera estado por run_id
```

---

## 5. SOLID en Rust — Aplicado concretamente

### S — Single Responsibility Principle

Cada módulo hace exactamente una cosa. `StreamExecutor` no sabe de sesión. `Session` no sabe de HTTP. `ContextAssembler` no sabe de tools. `Graph` no sabe qué hace cada `Node`.

---

### O — Open/Closed Principle

```rust
// Nuevo proveedor — nada existente se toca
pub struct GeminiProvider { ... }
impl LlmProvider for GeminiProvider { ... }

// Formato de prompt custom
pub struct XmlContextAssembler;
impl ContextAssembler for XmlContextAssembler {
    fn assemble(&self, user_message: &str, history: &[Message], system_prompt: &str, memory_context: &[String]) -> Vec<Message> {
        let xml = memory_context.iter().map(|c| format!("<context>{c}</context>")).collect::<Vec<_>>().join("\n");
        // ...
    }
}

// Ejecución sandboxeada de tools
pub struct WasmSandboxExecutor;
impl ToolExecutor for WasmSandboxExecutor { ... }
```

---

### L — Liskov Substitution Principle

```rust
// LocalProvider y OpenAiProvider son intercambiables — Agent no cambia
let agent = Agent::new(Box::new(LocalProvider::new("http://localhost:8080", "qwen3")), ...);
let agent = Agent::new(Box::new(OpenAiProvider::new(api_key, "gpt-4o")), ...);
```

---

### I — Interface Segregation Principle

```rust
pub trait LlmProvider: Send + Sync { ... }       // solo completion
pub trait StreamingProvider: Send + Sync { ... } // opt-in: streaming
pub trait LogprobProvider: Send + Sync { ... }   // opt-in: logprobs
pub trait ContextAssembler: Send + Sync { ... }  // opt-in: formato de prompt
pub trait ToolExecutor: Send + Sync { ... }      // opt-in: ejecución de tools
pub trait Memory: Send + Sync { ... }            // opt-in: memoria contextual
```

`AnthropicProvider` implementa solo `LlmProvider`. `LocalProvider` implementa `LlmProvider + StreamingProvider`. El `Reranker` solo acepta `Box<dyn LogprobProvider>`.

---

### D — Dependency Inversion Principle

```rust
pub struct Agent {
    provider:      Arc<dyn StreamingProvider>,  // no LocalProvider
    assembler:     Arc<dyn ContextAssembler>,   // no DefaultContextAssembler
    memory:        Option<Arc<dyn Memory>>,     // no RagEngine directamente
    tool_executor: Arc<dyn ToolExecutor>,       // no DirectExecutor
    session:       Arc<Mutex<Session>>,
}
```

---

## 6. Errores por Dominio

**Patrón:** cada crate tiene su `error.rs`. Los errores de bajo nivel se propagan a los de alto nivel via `#[from]`.

```
llm-core/src/error.rs   → LlmError
llm-graph/src/error.rs  → MemoryError, GraphError  (envuelve LlmError, MemoryError)
llm-rag/src/error.rs    → RagError                 (envuelve LlmError)
```

```rust
// llm-core
pub enum LlmError {
    HttpFailed { reason: String },
    ApiRejected { status: u16, body: String },
    ResponseMalformed { reason: String },
    InvalidConfig { field: String, reason: String },
}

// llm-graph
pub enum MemoryError {
    SearchFailed { reason: String },
    StoreFailed { reason: String },
}

pub enum GraphError {
    MaxTurnsReached { limit: usize },
    ToolNotFound { name: String },
    ToolExecutionFailed { name: String, reason: String },
    StreamInterrupted { reason: String },
    ProviderError(#[from] LlmError),
    MemoryError(#[from] MemoryError),
    // declarative:
    NodeNotFound, NodeFailed, InvalidEdge, NoEntryNode,
    HaltedByGuard, CheckpointFailed, CycleDetected,
}

// llm-rag
pub enum RagError {
    EmbeddingFailed { model: String, reason: String },
    StoreInsertFailed { document_id: String, reason: String },
    ChunkerNoOutput { document_id: String },
    NoResultsFound { query: String },
    RerankerFailed { reason: String },
    IndexFailed { document_id: String, reason: String },
    QueryFailed { reason: String },
    ProviderError(#[from] LlmError),
}
```

---

## 7. Contratos de Traits

### `llm-core` — dominio LLM puro

```
LlmProvider       → completion bloqueante
StreamingProvider → completion SSE chunk a chunk
EmbeddingProvider → texto → Vec<f32>
LogprobProvider   → logprobs por token (reranking)
Runnable          → run(&mut self, input) → Output
Streamable        → stream(&mut self, input) → EventStream
```

### `llm-graph` — orquestación

```
ContextAssembler  → (user, history, system, memory_ctx) → Vec<Message>
Memory            → search(query, top_k) → Vec<String>  |  store(content)
ToolExecutor      → execute(call, registry) → ToolResult

Node<S>           → run(state) → estado modificado
Edge<S>           → Direct(from→to) | Conditional(from→fn(state)→to)
StateMerge<S>     → merge(current, update) → estado mergeado
Guard<S>          → check(from, to, state) → Continue | Modify(S) | Halt
Checkpointer<S>   → save(run_id, node, state)  |  load(run_id) → (node, state)
```

### `llm-rag` — herramientas RAG

```
Chunker           → chunk(id, content) → Vec<Chunk>
Indexable         → index(&mut self, id, content)
Queryable         → query(&self, input, top_k) → String
```

---

## 8. Patrones Usados

### Builder Pattern — sin valores hardcodeados

```rust
let agent = Agent::new(provider, "system prompt", "qwen3")
    .with_tool(Box::new(CalculatorTool))
    .with_temperature(0.7)
    .with_max_tokens(2048)
    .with_max_turns(5)
    .with_memory(Box::new(my_memory))
    .with_memory_top_k(5)
    .with_context_assembler(Box::new(MyAssembler))
    .with_tool_executor(Box::new(SandboxExecutor));
```

### Interior Mutability — `Arc<Mutex<Session>>`

`Session` es compartida entre `stream()` y el `Agent`. El spawn actualiza la sesión real sin necesitar `&mut self`:

```rust
// stream() comparte el Arc — no clona Session
let session = Arc::clone(&self.session);
tokio::spawn(async move {
    // al terminar el turno:
    let mut s = session.lock().await;
    s.push(Message::user(&user_message));
    s.push(Message::assistant(&content));
});
```

### `Memory::store` con `&self`

`Memory::store` recibe `&self` en vez de `&mut self` — compatible con `Arc<dyn Memory>`. Las implementaciones que necesitan mutar internamente usan `Mutex`:

```rust
struct SimpleMemory { entries: Mutex<Vec<String>> }

impl Memory for SimpleMemory {
    async fn store(&self, content: &str) -> Result<(), MemoryError> {
        self.entries.lock().unwrap().push(content.to_string());
        Ok(())
    }
}
```

### `extra_body` en `LocalProvider`

Campos extra mezclados en el body del request — para parámetros específicos del modelo sin modificar el SDK:

```rust
let extra = serde_json::json!({ "enable_thinking": false });
let provider = LocalProvider::new(base_url, model)
    .with_extra_body(extra.as_object().unwrap().clone());
```

### Connection pooling deshabilitado en SSE

`LocalProvider` deshabilita el connection pool para evitar reutilizar conexiones SSE con bytes sin consumir:

```rust
Client::builder()
    .pool_max_idle_per_host(0)  // SSE streams no deben reutilizar conexiones
    .timeout(Duration::from_secs(300))
    .build()
```

---

## 9. Flujo del Agente Reactivo — Paso a Paso

```
rt.stream("pregunta")
    │
    ▼
Agent::stream()
    │   1. Memory::search(query, top_k) → Vec<String>
    │   2. session.lock() → historial + system prompt
    │   3. ContextAssembler::assemble() → Vec<Message>
    ▼
StreamExecutor::run()
    │   4. StreamingProvider::complete_stream() → TokenStream SSE
    │   5. Consume token a token → emite AgentEvent::Token
    │   6. Detecta tool_calls fragmentados en BTreeMap
    ▼
TurnResult::Done(content)
    │   7. session.lock() → push(user + assistant)
    │   8. Memory::store(content)
    │   9. AgentEvent::Done { content, turns }
    ▼
TurnResult::ToolCalls(calls)
    │   10. ToolExecutor::execute() → ToolResult
    │   11. AgentEvent::ToolStart / ToolEnd
    │   12. messages += [assistant_tool_calls, tool_result]
    └── → vuelve a StreamExecutor::run()
```

---

## 10. Flujo Declarativo — Paso a Paso

El grafo tiene dos modos de ejecución sobre el mismo `Graph<S>`:

| Método | Output | Streaming interno |
|---|---|---|
| `graph.run(state)` | `Result<S, GraphError>` | No — nodos usan `LlmProvider::complete` |
| `graph.stream_run(state)` | `EventStream<GraphEvent<S>, GraphError>` | Sí — nodos pueden emitir `Token` events |

### `graph.run()`

```
Graph::run(initial_state)
    │
    ▼
entry node (with_entry)
    │
    ▼
loop:
    │   1. Node::run(state) → nuevo estado
    │   2. StateMerge::merge(current, new) → estado mergeado
    │   3. Edge::resolve(state) → nombre del siguiente nodo
    │   4. Guard::check(from, to, state) para cada guard
    │       ├── Continue     → sigue sin cambios
    │       ├── Modify(s)    → estado modificado antes de continuar
    │       └── Halt(reason) → GraphError::HaltedByGuard
    │   5. Checkpointer::save(run_id, next_node, state)
    ▼
nodo "end" (with_end) → Ok(estado final)
```

### `graph.stream_run()`

```
Graph::stream_run(initial_state)  →  EventStream<GraphEvent<S>, GraphError>
    │
    ▼  (tokio::spawn)
loop:
    │   1. node.set_event_sender(tx)   ← opt-in: nodo guarda tx para emitir Token
    │   2. Node::run(state)            ← nodo puede enviar Token events via tx
    │   3. StateMerge::merge(...)
    │   4. Edge::resolve(state)
    │   5. Guard::check(...)
    │   6. Checkpointer::save(...)
    ▼
GraphEvent::Done { state: S }     ← estado final llega en el stream, sin re-run
```

**Eventos emitidos por `stream_run`:**

```rust
pub enum GraphEvent<S> {
    NodeStarted { name: String },           // antes de Node::run
    Token { node: String, token: String },  // emitido por nodos opt-in
    NodeDone { name: String },              // después de Node::run
    GuardFired { from: String, to: String },
    CheckpointSaved { node: String },
    Done { state: S },                      // estado final — una sola copia
}
```

### Streaming opt-in en nodos

Los nodos que quieren emitir tokens implementan `set_event_sender`. El resto lo ignora (default no-op — ISP respetado):

```rust
struct CritiqueNode {
    provider: LocalProvider,
    event_tx: Mutex<Option<Arc<Sender<Result<GraphEvent<MyState>, GraphError>>>>>,
}

impl Node<MyState> for CritiqueNode {
    fn set_event_sender(&self, tx: Arc<Sender<Result<GraphEvent<MyState>, GraphError>>>) {
        *self.event_tx.lock().unwrap() = Some(tx);
    }

    async fn run(&self, mut state: MyState) -> Result<MyState, GraphError> {
        let mut stream = self.provider.complete_stream(request).await?;
        let tx = self.event_tx.lock().unwrap().clone();
        while let Some(chunk) = stream.next().await {
            let token = chunk?;
            if let Some(ref t) = tx {
                let _ = t.send(Ok(GraphEvent::Token { node: "critique".into(), token: token.content })).await;
            }
        }
        Ok(state)
    }
}
```

### StateMerge — reglas de acumulación

`StateMerge::merge(current, update)` recibe:
- `current` — estado antes de que corriera el nodo
- `update` — estado devuelto por el nodo

**Regla crítica para campos acumulativos**: el nodo debe devolver solo el **delta** (nuevos ítems), no la lista completa. Si el nodo no produce nada para ese campo, debe dejarlo en `vec![]`. De lo contrario el merge duplica.

```rust
// ✅ Correcto — nodo devuelve solo su delta
state.all_summaries = vec![format!("[technical] {}", result)];

// ✅ Correcto — nodo no produce summaries, delta vacío
state.all_summaries = vec![];

// ❌ Incorrecto — devuelve el acumulado completo → merge lo duplica
// (no hacer nada y dejar state.all_summaries con todo lo que tenía)
```

Los campos que los **guards modifican directamente** (como `guard_log`) deben usar semántica `replace` en el merge, ya que los guards escriben sobre el estado mergeado y los nodos los pasan tal cual:

```rust
// en AccumulateAndReplace:
guard_log: current.guard_log,  // guards escriben directo, update es copia obsoleta
```

**Ejemplo real (declarative_document.rs):**

```rust
let graph = Graph::new(Box::new(AccumulateAndReplace))
    .with_node(Box::new(ChunkNode))
    .with_node(Box::new(ParallelSummarizeNode { provider }))  // tokio::join! interno
    .with_node(Box::new(CritiqueNode::new(provider)))         // streaming opt-in
    .with_node(Box::new(EvaluateNode))
    .with_edge(Edge::conditional("evaluate", |s: &DocumentState| {
        match s.severity {
            Severity::High     => "deep_refine".into(),
            Severity::Low      => "light_refine".into(),
            Severity::Approved => "publish".into(),
        }
    }))
    .with_guard(Box::new(IterationGuard { max_iterations: 6 }))
    .with_entry("chunk")
    .with_end("publish");

// stream_run — estado final en Done { state }, sin re-run
let mut stream = graph.stream_run(DocumentState::new(document));
while let Some(event) = stream.next().await {
    match event {
        Ok(GraphEvent::Token { token, .. }) => print!("{token}"),
        Ok(GraphEvent::Done { state })      => { /* estado final disponible */ break; }
        Err(GraphError::HaltedByGuard { .. }) => break,
        _ => {}
    }
}
```

---

## 11. Flujo RAG — Paso a Paso

### Indexación

```
RagEngine::index_doc(id, content)
    ├── Chunker::chunk()           → Vec<Chunk>
    └── Indexer::index()
            ├── EmbeddingProvider::embed() → Vec<Vec<f32>>
            └── VectorStore::insert(Document { id, content, vector })
```

### Consulta

```
RagEngine::query_doc(question, top_k)
    ├── Retriever::retrieve()
    │       ├── EmbeddingProvider::embed(question) → Vec<f32>
    │       └── VectorStore::search(vector, top_k) → Vec<SearchResult>
    └── LlmProvider::complete(system + context + question) → String
```

---

## 12. API de Consumo — Runtime

```rust
// Agente
let mut rt = Runtime::new(agent);
let stream = rt.inner_mut().stream("pregunta");  // streaming directo
let response = rt.invoke("pregunta").await?;     // blocking

// Runtime expone solo lo que R implementa:
// R: Runnable   → rt.invoke()
// R: Streamable → rt.stream() via rt.inner_mut()
```

**Nota:** `Indexable` y `Queryable` ya no pasan por `Runtime` — `RagEngine` se usa directamente ya que pertenecen al dominio `llm-rag`.

---

## 13. Limitaciones Conocidas

| Limitación | Descripción | Prioridad |
|---|---|---|
| `AnthropicProvider` sin streaming | Solo implementa `LlmProvider`. El agente reactivo requiere `StreamingProvider`. | Media |
| `InMemoryStore` sin límite | El vector store crece indefinidamente. Sin eviction ni paginación. | Baja |
| `Retriever<'a>` con lifetime | Usa referencias explícitas — puede dificultar uso en contextos async complejos. | Baja |
| `tracing` sin usar | Declarado en workspace deps pero ningún crate lo utiliza todavía. | Baja |

---

## 14. Dependencias del Workspace

```toml
tokio        = "1"          # runtime async
serde        = "1"          # serialización
serde_json   = "1"          # JSON
reqwest      = "0.12"       # HTTP cliente (SSE + rustls-tls, pool deshabilitado)
thiserror    = "2"          # errores ergonómicos por dominio
anyhow       = "1"          # para consumidores que no necesitan tipos exactos
async-trait  = "0.1"        # traits async (hasta soporte nativo en Rust)
tracing      = "0.1"        # observabilidad (pendiente de uso)
futures-util = "0.3"        # StreamExt, flat_map, etc.
tokio-stream = "0.1"        # ReceiverStream: mpsc::Receiver → Stream
```

---

*Documento actualizado durante el desarrollo activo del proyecto.*
