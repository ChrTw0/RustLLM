use async_trait::async_trait;

/// Componente que puede indexar documentos.
#[async_trait]
pub trait Indexable: Send {
    type Error: std::error::Error + Send + Sync + 'static;
    async fn index(&mut self, id: &str, content: &str) -> Result<(), Self::Error>;
}

/// Componente que puede responder preguntas a partir de documentos indexados.
#[async_trait]
pub trait Queryable: Send {
    type Error: std::error::Error + Send + Sync + 'static;
    async fn query(&self, input: &str, top_k: usize) -> Result<String, Self::Error>;
}
