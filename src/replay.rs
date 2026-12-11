//! Recorded provider responses, replayed through the same parser a live call uses.
//!
//! A fixture is a bare JSON array of raw `/chat/completions` bodies, one per
//! provider call. [`ReplayClient`] validates every entry at load time by feeding
//! it through [`crate::llm::parse_completion`], so a replayed run exercises the
//! real wire conversion and the real tools: the calculator still computes, and a
//! tool result is derived rather than read from disk.
//!
//! Replay is offline and keyless: no config is resolved and no request is sent.
//! The request is accepted only to satisfy [`Chat`]; the fixture decides the
//! answer. When the fixture runs out the call fails as a malformed response
//! rather than panicking, so the loop reports `failed` like any other provider
//! failure.

use std::cell::RefCell;
use std::collections::VecDeque;

use serde_json::Value;

use crate::llm::{Chat, ChatRequest, LlmResponse, ProviderError, parse_completion};

#[derive(Debug)]
pub struct ReplayClient {
    responses: RefCell<VecDeque<LlmResponse>>,
}

impl ReplayClient {
    /// Reads and validates the fixture at `path`. Every failure is one message
    /// naming the file: the CLI prints it as `error: …` and exits 2.
    pub fn from_path(path: &str) -> Result<Self, String> {
        let source = std::fs::read_to_string(path)
            .map_err(|error| format!("cannot read {path}: {error}"))?;

        Self::from_json(&source).map_err(|error| format!("invalid replay fixture {path}: {error}"))
    }

    /// Parses a fixture that is already in memory. The array must be non-empty
    /// and every entry must parse to a successful response; a bad entry names
    /// its 1-based position, so a fixture points at its own line.
    pub fn from_json(source: &str) -> Result<Self, String> {
        let entries: Vec<Value> =
            serde_json::from_str(source).map_err(|error| format!("invalid JSON: {error}"))?;

        if entries.is_empty() {
            return Err("the fixture contains no responses".to_owned());
        }

        let mut responses = VecDeque::with_capacity(entries.len());

        for (index, value) in entries.into_iter().enumerate() {
            let response = parse_completion(value);

            if let Some(error) = response.error {
                return Err(format!("response {}: {error}", index + 1));
            }

            responses.push_back(response);
        }

        Ok(ReplayClient {
            responses: RefCell::new(responses),
        })
    }
}

impl Chat for ReplayClient {
    /// Returns the next recorded response. The request is ignored: the fixture
    /// was recorded against a real provider, and replay asserts what that
    /// provider answered, not what a new request would ask.
    fn complete(&self, _request: &ChatRequest) -> LlmResponse {
        self.responses.borrow_mut().pop_front().unwrap_or_else(|| {
            LlmResponse::failed(ProviderError::Malformed {
                message: "replay fixture exhausted".to_owned(),
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::ReplayClient;
    use crate::llm::{Chat, ChatRequest};

    fn request() -> ChatRequest {
        ChatRequest {
            model: "replay".to_owned(),
            messages: Vec::new(),
            tools: Vec::new(),
            tool_choice: None,
        }
    }

    const ONE_ANSWER: &str = r#"[
      {
        "model": "replay",
        "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 2}
      }
    ]"#;

    #[test]
    fn an_exhausted_fixture_fails_instead_of_panicking() {
        let client = ReplayClient::from_json(ONE_ANSWER).expect("the fixture is valid");

        assert_eq!(client.complete(&request()).error, None);

        let error = client
            .complete(&request())
            .error
            .expect("the second call is exhausted");

        assert!(
            error.to_string().contains("replay fixture exhausted"),
            "error: {error}"
        );
    }

    #[test]
    fn an_empty_fixture_is_a_load_error() {
        let error = ReplayClient::from_json("[]").expect_err("an empty fixture is rejected");

        assert!(error.contains("no responses"), "error: {error}");
    }

    #[test]
    fn a_malformed_entry_is_a_load_error_naming_its_position() {
        let source = r#"[
          {"model": "replay", "choices": [], "usage": {}}
        ]"#;
        let error = ReplayClient::from_json(source).expect_err("the entry has no choices");

        assert!(error.starts_with("response 1:"), "error: {error}");
        assert!(error.contains("no choices"), "error: {error}");
    }
}
