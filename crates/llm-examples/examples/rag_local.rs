use llm_providers::LocalProvider;
use llm_rag::{
    chunker::SizeChunker,
    embedding::LocalEmbedding,
    indexer::Indexer,
    rag::RagEngine,
    store::InMemoryStore,
};
use llm_runtime::Runtime;

#[tokio::main]
async fn main() {
    let llm = LocalProvider::new("http://localhost:8080", "qwen3");
    let embedder = LocalEmbedding::new("http://localhost:8081");
    let store = InMemoryStore::new();

    let indexer = Indexer::new(
        Box::new(embedder),
        Box::new(store),
        "nomic-embed-text",
    );

    let rag = RagEngine::new(
        Box::new(SizeChunker::default()),
        indexer,
        Box::new(llm),
        "qwen3",
    );

    let mut rt = Runtime::new(rag);

    // --- Indexar documentos ---
    println!("Indexing documents...");

    rt.index("doc1",
        "Rust is a systems programming language focused on safety, speed, and concurrency. \
         It achieves memory safety without a garbage collector through its ownership system. \
         The borrow checker ensures that references do not outlive the data they point to."
    ).await.unwrap();

    rt.index("doc2",
        "Embeddings are dense vector representations of data. In NLP, word embeddings \
         capture semantic relationships between words. Similar words have vectors that \
         are close together in the embedding space, measured by cosine similarity."
    ).await.unwrap();

    rt.index("doc3",
        "RAG (Retrieval Augmented Generation) combines a retrieval system with a language model. \
         First, relevant documents are retrieved from a knowledge base using semantic search. \
         Then, those documents are provided as context to the LLM to generate an accurate response."
    ).await.unwrap();

    println!("Indexed 3 documents.\n");

    // --- Consultar ---
    let question = "How does RAG work?";
    println!("Question: {question}\n");

    match rt.query(question, 2).await {
        Ok(answer) => println!("Answer:\n{answer}"),
        Err(e) => eprintln!("Error: {e}"),
    }
}
