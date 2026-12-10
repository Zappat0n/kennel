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
use serde::Deserialize;
use serde_json::json;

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

pub struct LlmClient {
    client: Client,
    base_url: String,
    model: String,
}

#[derive(Debug, PartialEq, Eq)]
pub struct LlmResponse {
    pub content: String,
    pub usage: Usage,
    /// The provider's `choices[0].finish_reason`. Absent is normal: an
    /// OpenAI-compatible server may omit it, so `None` is not an error and the
    /// trace renders it as `unknown`.
    pub finish_reason: Option<String>,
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
            model: config.model.clone(),
        })
    }

    pub fn chat(&self, user: &str) -> Result<LlmResponse, ProviderError> {
        let url = format!("{}/chat/completions", self.base_url);
        let body = json!({
            "model": self.model,
            "messages": [{"role": "user", "content": user}],
        });

        let response =
            self.client
                .post(&url)
                .json(&body)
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
    message: Message,
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(Deserialize)]
struct Message {
    content: String,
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

    Ok(LlmResponse {
        content: choice.message.content,
        usage: Usage {
            prompt_tokens: parsed.usage.prompt_tokens,
            completion_tokens: parsed.usage.completion_tokens,
        },
        finish_reason: choice.finish_reason,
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
