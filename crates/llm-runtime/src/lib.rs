pub use llm_core::{Runnable, Streamable, EventStream};

pub struct Runtime<R> {
    inner: R,
}

impl<R> Runtime<R> {
    pub fn new(runner: R) -> Self {
        Self { inner: runner }
    }

    pub fn inner(&self) -> &R {
        &self.inner
    }

    pub fn inner_mut(&mut self) -> &mut R {
        &mut self.inner
    }
}

impl<R: Runnable> Runtime<R> {
    pub async fn invoke(&mut self, input: &str) -> Result<R::Output, R::Error> {
        self.inner.run(input).await
    }
}

impl<R: Streamable> Runtime<R> {
    pub fn stream(&mut self, input: &str) -> EventStream<R::Event, R::Error> {
        self.inner.stream(input)
    }
}
