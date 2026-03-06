use llm_core::{CompletionRequest, LlmProvider, Message};
use llm_providers::LocalProvider;

#[tokio::main]
async fn main() {
    // Apunta a tu llama-server local
    // Arrancalo con: llama-server -m modelo.gguf --port 8080
    let provider = LocalProvider::new("http://localhost:8080", "llama");

    let request = CompletionRequest {
        messages: vec![
            Message::system("You are a helpful assistant. Answer concisely."),
            Message::user("What is the difference between a vector and an embedding?"),
        ],
        model: "llama".to_string(),
        max_tokens: Some(512),
        temperature: Some(0.7),
        tools: None,
        tool_choice: None,
    };

    println!("Sending request to llama-server...\n");

    match provider.complete(request).await {
        Ok(response) => {
            println!("Response:\n{}", response.content);
            println!("\n--- Stats ---");
            println!("Model:         {}", response.model);
            println!("Input tokens:  {}", response.input_tokens);
            println!("Output tokens: {}", response.output_tokens);
        }
        Err(e) => {
            eprintln!("Error: {e}");
        }
    }
}
