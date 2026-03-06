use std::pin::Pin;
use futures_util::Stream;
use async_trait::async_trait;

/// Stream de eventos tipado — genérico sobre el evento y el error
pub type EventStream<E, Err> = Pin<Box<dyn Stream<Item = Result<E, Err>> + Send>>;

/// Cualquier componente que toma input de texto y produce un output completo.
#[async_trait]
pub trait Runnable: Send {
    type Output: Send;
    type Error: std::error::Error + Send + Sync + 'static;
    async fn run(&mut self, input: &str) -> Result<Self::Output, Self::Error>;
}

/// Cualquier componente que produce un stream de eventos en tiempo real.
pub trait Streamable: Send {
    type Event: Send;
    type Error: std::error::Error + Send + Sync + 'static;
    fn stream(&mut self, input: &str) -> EventStream<Self::Event, Self::Error>;
}
