use llm_core::Message;

/// Estado persistente de una conversación con el agente.
/// Guarda el historial de mensajes y memoria relevante.
#[derive(Clone)]
pub struct Session {
    /// Historial completo de mensajes
    pub messages: Vec<Message>,
    /// Skills/instrucciones específicas inyectadas al system prompt
    pub skills: Vec<String>,
    /// Límite de mensajes en el historial antes de truncar
    pub max_history: usize,
}

impl Session {
    pub fn new() -> Self {
        Self {
            messages: vec![],
            skills: vec![],
            max_history: 50,
        }
    }

    pub fn with_max_history(mut self, max: usize) -> Self {
        self.max_history = max;
        self
    }

    /// Agrega una skill al context — se inyecta en el system prompt
    pub fn add_skill(&mut self, skill: impl Into<String>) {
        self.skills.push(skill.into());
    }

    /// Agrega un mensaje al historial
    pub fn push(&mut self, message: Message) {
        self.messages.push(message);
        // Truncar si supera el límite, preservando siempre el primer mensaje (system)
        if self.messages.len() > self.max_history {
            let system = self.messages.first().cloned();
            self.messages = self.messages.split_off(self.messages.len() - self.max_history + 1);
            if let Some(sys) = system {
                self.messages.insert(0, sys);
            }
        }
    }

    /// Construye el system prompt combinando instrucciones base y skills activas
    pub fn build_system_prompt(&self, base: &str) -> String {
        if self.skills.is_empty() {
            return base.to_string();
        }
        let skills_text = self.skills.join("\n\n");
        format!("{base}\n\n## Active Skills\n{skills_text}")
    }
}

impl Default for Session {
    fn default() -> Self {
        Self::new()
    }
}
