/// Ejemplo: agent reactivo con memoria conversacional
///
/// Demuestra:
/// - Agent con ReAct loop
/// - Memory::store llamado al terminar cada turno
/// - Memory::search enriquece el contexto antes de responder
/// - Session actualizada correctamente entre turnos (Arc<Mutex<Session>>)
/// - Conversación multi-turno donde el agente recuerda lo anterior

use std::io::Write;
use std::sync::Mutex;
use async_trait::async_trait;
use futures_util::StreamExt;
use llm_core::Streamable;
use llm_graph::{Agent, AgentEvent, Memory, MemoryError};
use llm_providers::LocalProvider;
use llm_runtime::Runtime;

// ── Implementación simple de Memory ──────────────────────────────────────────
// El usuario decide cómo implementar Memory.
// Aquí usamos un Vec<String> en memoria con búsqueda por substring.

struct SimpleMemory {
    entries: Mutex<Vec<String>>,
}

impl SimpleMemory {
    fn new() -> Self {
        Self { entries: Mutex::new(vec![]) }
    }
}

#[async_trait]
impl Memory for SimpleMemory {
    async fn search(&self, query: &str, top_k: usize) -> Result<Vec<String>, MemoryError> {
        let entries = self.entries.lock().unwrap();
        let query_lower = query.to_lowercase();

        let results: Vec<String> = entries.iter()
            .filter(|e| e.to_lowercase().contains(&query_lower))
            .take(top_k)
            .cloned()
            .collect();

        Ok(results)
    }

    async fn store(&self, content: &str) -> Result<(), MemoryError> {
        self.entries.lock().unwrap().push(content.to_string());
        println!("[memory] stored {} chars", content.len());
        Ok(())
    }
}

// ── Main ──────────────────────────────────────────────────────────────────────

#[tokio::main]
async fn main() {
    let model    = "qwen3";
    let base_url = "http://localhost:8080";

    let provider = LocalProvider::new(base_url, model);

    let agent = Agent::new(
        Box::new(provider),
        "You are a helpful assistant with memory. \
         When relevant context is provided, use it to give better answers.",
        model,
    )
    .with_memory(Box::new(SimpleMemory::new()))
    .with_memory_top_k(3)
    .with_max_turns(5);

    let mut rt = Runtime::new(agent);

    let turns = vec![
        "My name is Carlos and I am learning Rust.",
        "What are the key differences between Box and Arc in Rust?",
        "Do you remember my name?",
        "Based on what I told you, what am I studying?",
    ];

    println!("=== Reactive Agent with Memory ===\n");

    for message in turns {
        println!("User: {message}");
        print!("Agent: ");
        std::io::stdout().flush().unwrap();

        let mut stream = rt.inner_mut().stream(message);
        let mut turns = 0;

        while let Some(event) = stream.next().await {
            match event {
                Ok(AgentEvent::Token(token)) => {
                    print!("{token}");
                    std::io::stdout().flush().unwrap();
                }
                Ok(AgentEvent::Done { turns: t, .. }) => {
                    turns = t;
                }
                Ok(AgentEvent::ToolStart { name, .. }) => {
                    eprintln!("\n[tool] calling: {name}");
                }
                Ok(AgentEvent::ToolEnd(result)) => {
                    eprintln!("[tool] result: {}", result.output);
                }
                Err(e) => {
                    eprintln!("\n[error] {e}");
                    break;
                }
            }
        }

        println!("\n--- turns: {turns} ---\n");
    }
}
