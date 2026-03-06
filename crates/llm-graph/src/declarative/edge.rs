/// Conexión entre nodos en el grafo.
///
/// - `Direct`      → siempre va al mismo nodo destino
/// - `Conditional` → elige el nodo destino según el estado actual
pub enum Edge<S>
where
    S: Clone + Send + 'static,
{
    /// Conexión directa: from → to siempre
    Direct {
        from: String,
        to: String,
    },

    /// Conexión condicional: from → f(state) → to
    /// La función recibe el estado y devuelve el nombre del nodo destino
    Conditional {
        from: String,
        resolver: Box<dyn Fn(&S) -> String + Send + Sync>,
    },
}

impl<S: Clone + Send + 'static> Edge<S> {
    pub fn direct(from: impl Into<String>, to: impl Into<String>) -> Self {
        Self::Direct { from: from.into(), to: to.into() }
    }

    pub fn conditional(
        from: impl Into<String>,
        resolver: impl Fn(&S) -> String + Send + Sync + 'static,
    ) -> Self {
        Self::Conditional { from: from.into(), resolver: Box::new(resolver) }
    }

    pub fn from_node(&self) -> &str {
        match self {
            Self::Direct { from, .. } => from,
            Self::Conditional { from, .. } => from,
        }
    }

    pub fn resolve(&self, state: &S) -> String {
        match self {
            Self::Direct { to, .. } => to.clone(),
            Self::Conditional { resolver, .. } => resolver(state),
        }
    }
}
