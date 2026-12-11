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
use crate::context::{ContentItem, MessageRole};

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
/// can vary it per call. `tools` is always present — `"tools":[]` is how a
/// caller says "no tools", and the echo proof asserts the field exists — and
/// `tool_choice` is omitted unless the caller set one.
///
/// This is the wire shape only; [`crate::request::LlmRequest`] is what a run
/// builds and renders onto it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<Message>,
    pub tools: Vec<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<crate::request::ToolChoice>,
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

/// One provider that answers a chat request.
///
/// The loop dispatches through this trait so a live client and a recorded replay
/// are interchangeable: [`crate::agent::Agent`] never knows which one it holds.
/// `complete` is named apart from [`LlmClient::chat`] so the live method keeps
/// its signature and a caller can pick either name.
pub trait Chat {
    fn complete(&self, request: &ChatRequest) -> LlmResponse;
}

impl Chat for LlmClient {
    fn complete(&self, request: &ChatRequest) -> LlmResponse {
        self.chat(request)
    }
}

pub struct LlmClient {
    client: Client,
    base_url: String,
}

/// One provider call's outcome, as a value rather than a `Result`.
///
/// A transport, HTTP, parse or classification failure is `error: Some(...)` with
/// an empty `content` and zero `usage`; a success is `error: None`. The caller
/// decides what to do — the CLI prints the error and exits 1 — so a provider
/// failure can never unwind the loop.
#[derive(Debug, PartialEq)]
pub struct LlmResponse {
    /// The assistant turn: its text as `Message{role: Assistant}` (omitted when
    /// empty) followed by one `ToolCall` per call it requested.
    pub content: Vec<ContentItem>,
    pub usage: Usage,
    /// The provider's `choices[0].finish_reason`. Absent is normal: an
    /// OpenAI-compatible server may omit it, so `None` is not an error and the
    /// trace renders it as `unknown`.
    pub finish_reason: Option<String>,
    pub error: Option<ProviderError>,
}

impl LlmResponse {
    /// The one failure shape: no content, zero usage, the error carried.
    pub fn failed(error: ProviderError) -> Self {
        LlmResponse {
            content: Vec::new(),
            usage: Usage::default(),
            finish_reason: None,
            error: Some(error),
        }
    }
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
    ///
    /// Failure is a value in the returned [`LlmResponse`], never an `Err`: a
    /// caller that wants to report the failure reads `response.error`.
    pub fn chat(&self, request: &ChatRequest) -> LlmResponse {
        let url = format!("{}/chat/completions", self.base_url);

        let response = match self.client.post(&url).json(request).send() {
            Ok(response) => response,
            Err(error) => {
                return LlmResponse::failed(ProviderError::Network {
                    message: error.to_string(),
                });
            }
        };

        let status = response.status().as_u16();
        let body = match response.text() {
            Ok(body) => body,
            Err(error) => {
                return LlmResponse::failed(ProviderError::Network {
                    message: error.to_string(),
                });
            }
        };

        if !(200..300).contains(&status) {
            return LlmResponse::failed(classify(status, &body));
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

/// Parses a success body into the response the loop consumes. One home for the
/// wire conversion: a live call, a recorded fixture and the replay client all
/// end up here.
fn parse_success(body: &str) -> LlmResponse {
    match serde_json::from_str(body) {
        Ok(value) => parse_completion(value),
        Err(error) => LlmResponse::failed(ProviderError::Malformed {
            message: error.to_string(),
        }),
    }
}

/// The one parser for a parsed response body, shared by a live provider body and
/// a recorded fixture entry. A non-object, a missing `choices` list, an invalid
/// `arguments` document or an empty choice list is a malformed response rather
/// than a panic, so a replay can be validated at load time.
pub(crate) fn parse_completion(value: Value) -> LlmResponse {
    let parsed: ChatCompletion = match serde_json::from_value(value) {
        Ok(parsed) => parsed,
        Err(error) => {
            return LlmResponse::failed(ProviderError::Malformed {
                message: error.to_string(),
            });
        }
    };

    let Some(choice) = parsed.choices.into_iter().next() else {
        return LlmResponse::failed(ProviderError::Malformed {
            message: "the response contains no choices".to_owned(),
        });
    };

    let WireMessage {
        content,
        tool_calls,
    } = choice.message;

    let mut items = Vec::new();

    if let Some(text) = content
        && !text.is_empty()
    {
        items.push(ContentItem::Message {
            role: MessageRole::Assistant,
            content: text,
        });
    }

    for call in tool_calls {
        // A parsed object is a usable call. Anything else — invalid JSON, an
        // array, a number — is kept as the raw string it arrived as: the
        // provider still made this call, so it must be echoed back verbatim,
        // and the loop answers it with an error observation instead of running
        // a tool on garbage. A string here means "unparseable arguments".
        let raw = call.function.arguments;
        let arguments = serde_json::from_str::<Value>(&raw)
            .ok()
            .filter(Value::is_object)
            .unwrap_or_else(|| Value::String(raw));

        items.push(ContentItem::ToolCall {
            tool_call_id: call.id,
            name: call.function.name,
            arguments,
        });
    }

    LlmResponse {
        content: items,
        usage: Usage {
            prompt_tokens: parsed.usage.prompt_tokens,
            completion_tokens: parsed.usage.completion_tokens,
        },
        finish_reason: choice.finish_reason,
        error: None,
    }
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
