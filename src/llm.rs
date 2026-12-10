//! The one provider call: an OpenAI-compatible `/chat/completions` client.
//!
//! Non-streaming only. FR-301's streaming clause has no consumer until the
//! live trace at v0.8 (T-v08-05), so this module sends one request and reads
//! one complete response.
//!
//! The API key reaches exactly one place: the `Authorization` default header.
//! No error, message or log line in this module renders it.

use std::sync::OnceLock;
use std::time::Duration;

use reqwest::blocking::Client;
use reqwest::header::{
    AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderName, HeaderValue, USER_AGENT,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::config::Config;

const TIMEOUT: Duration = Duration::from_secs(60);
const SESSION_HEADER: &str = "x-opencode-session";
const MAX_BODY_CHARS: usize = 300;
const USER_AGENT_VALUE: &str = concat!("kennel/", env!("CARGO_PKG_VERSION"));

/// One id for the whole process.
///
/// The gateway requires `x-opencode-session` on chat requests. A generic
/// OpenAI-compatible server ignores unknown headers, so sending it costs
/// nothing there. It becomes the real session id at v0.5 (T-v05-03).
static SESSION_ID: OnceLock<String> = OnceLock::new();

fn session_id() -> &'static str {
    SESSION_ID.get_or_init(|| uuid::Uuid::new_v4().to_string())
}

/// One `/chat/completions` request.
///
/// The model travels with the request rather than with the client so a caller
/// can vary it per call. `tools` is omitted from the wire body when empty, so a
/// request with no tools stays byte-identical to v0.1's.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<Message>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<Value>,
}

impl ChatRequest {
    pub fn new(model: impl Into<String>, messages: Vec<Message>) -> Self {
        ChatRequest {
            model: model.into(),
            messages,
            tools: Vec::new(),
        }
    }
}

/// One wire message. Fields that are `None` are omitted, never sent as `null`:
/// a user message has no `tool_calls`, and an assistant message that requested
/// tools has no text of its own.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Message {
    pub role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl Message {
    pub fn user(text: impl Into<String>) -> Self {
        Message {
            role: "user".to_owned(),
            content: Some(text.into()),
            tool_calls: None,
            tool_call_id: None,
        }
    }

    /// The assistant turn that carried the calls. v0.2 keeps no assistant text
    /// alongside them because the loop only ever appends the call-bearing turn.
    pub fn assistant_with_calls(calls: Vec<ToolCall>) -> Self {
        Message {
            role: "assistant".to_owned(),
            content: None,
            tool_calls: Some(calls),
            tool_call_id: None,
        }
    }

    /// The result of one call, keyed to the id the assistant invented. A
    /// provider rejects a `tool` message that does not answer a known id.
    pub fn tool_result(id: impl Into<String>, content: impl Into<String>) -> Self {
        Message {
            role: "tool".to_owned(),
            content: Some(content.into()),
            tool_calls: None,
            tool_call_id: Some(id.into()),
        }
    }
}

/// A call the model asked for. `type` is always `"function"` today; the field is
/// renamed rather than omitted because the wire requires it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type", default = "function_kind")]
    pub kind: String,
    pub function: FunctionCall,
}

fn function_kind() -> String {
    "function".to_owned()
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FunctionCall {
    pub name: String,
    /// A JSON document as a string: the provider does not parse it, the caller does.
    pub arguments: String,
}

pub struct LlmClient {
    client: Client,
    base_url: String,
}

#[derive(Debug, PartialEq, Eq)]
pub struct LlmResponse {
    /// Empty when the provider sent `null`, which is what a pure tool-call turn
    /// does. Never `None`: callers should test emptiness, not shape.
    pub content: String,
    pub usage: Usage,
    /// The provider's `choices[0].finish_reason`. Absent is normal: an
    /// OpenAI-compatible server may omit it, so `None` is not an error and the
    /// trace renders it as `unknown`.
    pub finish_reason: Option<String>,
    /// Empty when the model answered in text. A non-empty list means the model
    /// wants a tool run before it will answer.
    pub tool_calls: Vec<ToolCall>,
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
}

#[derive(Debug, PartialEq, Eq)]
pub enum ProviderError {
    Auth { status: u16, message: String },
    RateLimit { status: u16, message: String },
    ContextLength { status: u16, message: String },
    Malformed { message: String },
    Network { message: String },
    Status { status: u16, body: String },
}

impl std::fmt::Display for ProviderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ProviderError::Auth { status, message } => {
                write!(f, "authentication failed ({status}): {message}")
            }
            ProviderError::RateLimit { status, message } => {
                write!(f, "rate limit exceeded ({status}): {message}")
            }
            ProviderError::ContextLength { status, message } => {
                write!(f, "context length exceeded ({status}): {message}")
            }
            ProviderError::Malformed { message } => {
                write!(f, "malformed provider response: {message}")
            }
            ProviderError::Network { message } => write!(f, "network error: {message}"),
            ProviderError::Status { status, body } => {
                write!(f, "provider returned status {status}: {body}")
            }
        }
    }
}

impl std::error::Error for ProviderError {}

impl LlmClient {
    /// Builds the blocking client once. Errors here are provider errors so the
    /// CLI keeps one failure shape and one exit code for "the call failed".
    pub fn new(config: &Config) -> Result<Self, ProviderError> {
        let mut headers = HeaderMap::new();

        let mut authorization = HeaderValue::from_str(&format!("Bearer {}", config.api_key))
            .map_err(|_| ProviderError::Malformed {
                message: "the configured API key is not a valid HTTP header value".to_owned(),
            })?;
        authorization.set_sensitive(true);
        headers.insert(AUTHORIZATION, authorization);

        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        headers.insert(USER_AGENT, HeaderValue::from_static(USER_AGENT_VALUE));
        headers.insert(
            HeaderName::from_static(SESSION_HEADER),
            HeaderValue::from_str(session_id()).map_err(|_| ProviderError::Malformed {
                message: "the generated session id is not a valid HTTP header value".to_owned(),
            })?,
        );

        let client = Client::builder()
            .timeout(TIMEOUT)
            .default_headers(headers)
            .build()
            .map_err(|error| ProviderError::Network {
                message: error.to_string(),
            })?;

        Ok(LlmClient {
            client,
            base_url: config.base_url.trim_end_matches('/').to_owned(),
        })
    }

    /// Sends one complete request. The caller owns the message list, so the
    /// client keeps no conversation state between calls.
    pub fn chat(&self, request: &ChatRequest) -> Result<LlmResponse, ProviderError> {
        let url = format!("{}/chat/completions", self.base_url);

        let response = self
            .client
            .post(&url)
            .json(request)
            .send()
            .map_err(|error| ProviderError::Network {
                message: error.to_string(),
            })?;

        let status = response.status().as_u16();
        let body = response.text().map_err(|error| ProviderError::Network {
            message: error.to_string(),
        })?;

        if !(200..300).contains(&status) {
            return Err(classify(status, &body));
        }

        parse_success(&body)
    }
}

#[derive(Deserialize)]
struct ChatCompletion {
    #[serde(default)]
    choices: Vec<Choice>,
    #[serde(default)]
    usage: WireUsage,
}

#[derive(Deserialize)]
struct Choice {
    message: WireMessage,
    #[serde(default)]
    finish_reason: Option<String>,
}

/// The response half of a message: `content` is `null` on a tool-call turn, and
/// `tool_calls` is absent on a text answer. Both default, so either shape parses.
#[derive(Deserialize)]
struct WireMessage {
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    tool_calls: Vec<ToolCall>,
}

/// `usage` carries extra keys on the gateway (`cost`,
/// `opencode.billing_source`, `prompt_tokens_details`, `reasoning_tokens`).
/// Serde ignores unknown fields, so only the two counts are read.
#[derive(Default, Deserialize)]
struct WireUsage {
    #[serde(default)]
    prompt_tokens: u32,
    #[serde(default)]
    completion_tokens: u32,
}

fn parse_success(body: &str) -> Result<LlmResponse, ProviderError> {
    let parsed: ChatCompletion =
        serde_json::from_str(body).map_err(|error| ProviderError::Malformed {
            message: error.to_string(),
        })?;

    let choice = parsed
        .choices
        .into_iter()
        .next()
        .ok_or_else(|| ProviderError::Malformed {
            message: "the response contains no choices".to_owned(),
        })?;

    let WireMessage {
        content,
        tool_calls,
    } = choice.message;

    Ok(LlmResponse {
        content: content.unwrap_or_default(),
        usage: Usage {
            prompt_tokens: parsed.usage.prompt_tokens,
            completion_tokens: parsed.usage.completion_tokens,
        },
        finish_reason: choice.finish_reason,
        tool_calls,
    })
}

fn classify(status: u16, body: &str) -> ProviderError {
    let message = summarize(body);

    match status {
        401 | 403 => ProviderError::Auth { status, message },
        429 => ProviderError::RateLimit { status, message },
        400 if mentions_context_limit(body) => ProviderError::ContextLength { status, message },
        _ => ProviderError::Status {
            status,
            body: message,
        },
    }
}

fn mentions_context_limit(body: &str) -> bool {
    let lower = body.to_lowercase();

    ["context", "too long", "maximum"]
        .iter()
        .any(|needle| lower.contains(needle))
}

/// Whitespace is collapsed so a multi-line provider body stays one line, and
/// the result is capped so an HTML error page cannot flood the terminal.
fn summarize(body: &str) -> String {
    let flat = body.split_whitespace().collect::<Vec<_>>().join(" ");

    if flat.is_empty() {
        return "empty response body".to_owned();
    }

    truncate(&flat)
}

fn truncate(text: &str) -> String {
    if text.chars().count() <= MAX_BODY_CHARS {
        return text.to_owned();
    }

    let mut truncated: String = text.chars().take(MAX_BODY_CHARS - 1).collect();
    truncated.push('…');
    truncated
}
