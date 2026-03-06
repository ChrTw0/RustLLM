use std::io::Write;
use futures_util::StreamExt;
use llm_core::{CompletionRequest, Message, StreamingProvider};
use llm_providers::LocalProvider;

#[tokio::main]
async fn main() {
    let provider = LocalProvider::new("http://localhost:8080", "qwen3");

    let request = CompletionRequest {
        messages: vec![
            Message::system("You are a helpful assistant. Answer concisely."),
            Message::user("Explain what ownership means in Rust in simple terms."),
        ],
        model: "qwen3".to_string(),
        max_tokens: Some(512),
        temperature: Some(0.7),
        tools: None,
        tool_choice: None,
    };

    println!("Streaming response:\n");

    let mut stream = provider.complete_stream(request).await.unwrap();

    while let Some(result) = stream.next().await {
        match result {
            Ok(token) => {
                if token.done {
                    break;
                }
                print!("{}", token.content);
                std::io::stdout().flush().unwrap();
            }
            Err(e) => {
                eprintln!("\nError: {e}");
                break;
            }
        }
    }

    println!("\n\nDone.");
}
