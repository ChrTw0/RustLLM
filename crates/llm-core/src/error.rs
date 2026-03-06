use thiserror::Error;

#[derive(Debug, Error)]
pub enum LlmError {
    #[error("HTTP request failed: {reason}")]
    HttpFailed { reason: String },

    #[error("API rejected request with status {status}: {body}")]
    ApiRejected { status: u16, body: String },

    #[error("Failed to parse response: {reason}")]
    ResponseMalformed { reason: String },

    #[error("Invalid provider configuration — field '{field}': {reason}")]
    InvalidConfig { field: String, reason: String },
}
