//! T-v03-03: the wire body is a golden, and a provider failure is a value.
//!
//! Every request here is built from `ContentItem`s, never from wire messages by
//! hand, so the goldens pin the conversion rather than a caller's spelling. The
//! response and CLI tests use the mockito stub: no network, no key.

use std::process::{Command, Output};

use kennel::config::{Config, ENV_API_KEY, Source};
use kennel::context::{ContentItem, MessageRole, ToolStatus};
use kennel::llm::{LlmClient, ProviderError, Usage};
use kennel::request::{LlmRequest, ToolChoice};
use mockito::Server;
use serde_json::{Value, json};
use tempfile::TempDir;

const CHAT_TWO_CALLS: &str = include_str!("fixtures/openai/chat_two_calls.json");
const ERROR_401: &str = include_str!("fixtures/openai/error_401.json");

fn user(text: &str) -> ContentItem {
    ContentItem::Message {
        role: MessageRole::User,
        content: text.to_owned(),
    }
}

fn assistant(text: &str) -> ContentItem {
    ContentItem::Message {
        role: MessageRole::Assistant,
        content: text.to_owned(),
    }
}

fn call(id: &str, name: &str, arguments: Value) -> ContentItem {
    ContentItem::ToolCall {
        tool_call_id: id.to_owned(),
        name: name.to_owned(),
        arguments,
    }
}

fn result(id: &str, name: &str, status: ToolStatus, content: &[&str]) -> ContentItem {
    ContentItem::ToolResult {
        tool_call_id: id.to_owned(),
        name: name.to_owned(),
        status,
        content: content.iter().map(|line| (*line).to_owned()).collect(),
    }
}

fn wire(request: &LlmRequest) -> Value {
    serde_json::to_value(request.wire()).expect("the request serializes")
}

fn json_of(choice: ToolChoice) -> Value {
    serde_json::to_value(choice).expect("the choice serializes")
}

fn config(base_url: String) -> Config {
    Config {
        base_url,
        model: "test-model".to_owned(),
        api_key: "test".to_owned(),
        embedding_model: "text-embedding-3-small".to_owned(),
        context_model: "test-model".to_owned(),
        context_threshold: kennel::config::DEFAULT_CONTEXT_THRESHOLD,
        api_key_source: Source::Env(ENV_API_KEY),
    }
}

fn client(server: &Server) -> LlmClient {
    LlmClient::new(&config(server.url())).expect("client")
}

fn ping() -> LlmRequest {
    LlmRequest::new("m", vec![user("ping")])
}

/// 1. A text-only assistant turn is one message with its content.
#[test]
fn assistant_text_is_one_message() {
    let request = LlmRequest::new("m", vec![assistant("hi")]);

    assert_eq!(
        wire(&request),
        json!({
            "model": "m",
            "messages": [{"role": "assistant", "content": "hi"}],
            "tools": [],
        })
    );
}

/// 2. Text and its calls are **one** assistant message, not two. The arguments
///    are the log's parsed JSON, re-serialized compactly for the wire.
#[test]
fn assistant_text_and_two_calls_are_one_message() {
    let request = LlmRequest::new(
        "m",
        vec![
            assistant("thinking"),
            call("a", "calc", json!({"x": 1})),
            call("b", "calc", json!({"x": 2})),
        ],
    );

    assert_eq!(
        wire(&request),
        json!({
            "model": "m",
            "messages": [{
                "role": "assistant",
                "content": "thinking",
                "tool_calls": [
                    {
                        "id": "a",
                        "type": "function",
                        "function": {"name": "calc", "arguments": "{\"x\":1}"},
                    },
                    {
                        "id": "b",
                        "type": "function",
                        "function": {"name": "calc", "arguments": "{\"x\":2}"},
                    },
                ],
            }],
            "tools": [],
        })
    );
}

/// A call with no assistant text before it still opens one assistant message,
/// with `content` omitted rather than `null`.
#[test]
fn a_call_without_a_message_starts_a_null_content_turn() {
    let request = LlmRequest::new("m", vec![call("a", "calc", json!({"x": 1}))]);

    assert_eq!(
        wire(&request),
        json!({
            "model": "m",
            "messages": [{
                "role": "assistant",
                "tool_calls": [{
                    "id": "a",
                    "type": "function",
                    "function": {"name": "calc", "arguments": "{\"x\":1}"},
                }],
            }],
            "tools": [],
        })
    );
}

/// 3. Each result is its own `tool`-role message, keyed to its call id, in log
///    order.
#[test]
fn two_tool_results_are_two_messages_in_order() {
    let request = LlmRequest::new(
        "m",
        vec![
            assistant("thinking"),
            call("a", "calc", json!({"x": 1})),
            call("b", "calc", json!({"x": 2})),
            result("a", "calc", ToolStatus::Success, &["1"]),
            result("b", "calc", ToolStatus::Error, &["error: boom"]),
        ],
    );

    let messages = wire(&request)["messages"].clone();

    assert_eq!(
        messages,
        json!([
            {
                "role": "assistant",
                "content": "thinking",
                "tool_calls": [
                    {
                        "id": "a",
                        "type": "function",
                        "function": {"name": "calc", "arguments": "{\"x\":1}"},
                    },
                    {
                        "id": "b",
                        "type": "function",
                        "function": {"name": "calc", "arguments": "{\"x\":2}"},
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "a", "content": "1"},
            {"role": "tool", "tool_call_id": "b", "content": "error: boom"},
        ])
    );
}

/// A multi-line result keeps one `tool` message: its strings are joined with a
/// newline, not sent as separate messages.
#[test]
fn a_result_with_several_strings_is_one_joined_message() {
    let request = LlmRequest::new(
        "m",
        vec![result("a", "calc", ToolStatus::Success, &["1", "2"])],
    );

    assert_eq!(
        wire(&request)["messages"],
        json!([{"role": "tool", "tool_call_id": "a", "content": "1\n2"}])
    );
}

/// 4. Instructions are one system message, joined with a blank line; no
///    instructions means no system message at all.
#[test]
fn instructions_join_into_one_system_message_and_empty_ones_disappear() {
    let mut request = LlmRequest::new("m", vec![user("ping")]);
    request.instructions = vec!["one".to_owned(), "two".to_owned()];

    assert_eq!(
        wire(&request)["messages"],
        json!([
            {"role": "system", "content": "one\n\ntwo"},
            {"role": "user", "content": "ping"},
        ])
    );

    let bare = LlmRequest::new("m", vec![user("ping")]);

    assert_eq!(
        wire(&bare)["messages"],
        json!([{"role": "user", "content": "ping"}])
    );
}

/// 5. `tools` is always present, and `tool_choice` only when it was set.
#[test]
fn tools_are_always_present_and_tool_choice_is_optional() {
    let request = LlmRequest::new("m", vec![user("ping")]);
    let body = wire(&request);

    assert_eq!(body["tools"], json!([]));
    assert!(
        body.get("tool_choice").is_none(),
        "tool_choice must be omitted when unset: {body}"
    );

    let mut chosen = LlmRequest::new("m", vec![user("ping")]);
    chosen.tool_choice = Some(ToolChoice::Auto);

    assert_eq!(wire(&chosen)["tool_choice"], json!("auto"));

    assert_eq!(json_of(ToolChoice::Auto), json!("auto"));
    assert_eq!(json_of(ToolChoice::None), json!("none"));
    assert_eq!(json_of(ToolChoice::Required), json!("required"));
}

/// The echo proof's byte shape, key order included: model, messages, tools.
#[test]
fn the_echo_body_is_model_messages_tools_in_that_order() {
    let mut request = LlmRequest::new("gpt-4.1-mini", vec![user("ping")]);
    request.instructions = vec!["You are a helpful assistant.".to_owned()];

    assert_eq!(
        serde_json::to_string(&request.wire()).expect("serializes"),
        r#"{"model":"gpt-4.1-mini","messages":[{"role":"system","content":"You are a helpful assistant."},{"role":"user","content":"ping"}],"tools":[]}"#
    );
}

/// 6. The fixture parses to one `LlmResponse`: text first, both calls after it,
///    and the gateway's extra usage keys are ignored.
#[test]
fn the_two_call_fixture_parses_to_one_response() {
    let mut server = Server::new();
    let mock = server
        .mock("POST", "/chat/completions")
        .with_status(200)
        .with_body(CHAT_TWO_CALLS)
        .create();

    let response = client(&server).chat(&ping().wire());

    mock.assert();
    assert_eq!(response.error, None);
    assert_eq!(
        response.content,
        vec![
            assistant("thinking"),
            call("a", "calc", json!({"x": 1})),
            call("b", "calc", json!({"x": 2})),
        ]
    );
    assert_eq!(
        response.usage,
        Usage {
            prompt_tokens: 37,
            completion_tokens: 10,
        }
    );
    assert_eq!(response.finish_reason.as_deref(), Some("tool_calls"));
}

/// 7. An error fixture is a value: the error is carried, the content is empty
///    and the usage is zero. Nothing unwinds.
#[test]
fn an_error_fixture_is_a_value_with_no_content_and_zero_usage() {
    let mut server = Server::new();
    server
        .mock("POST", "/chat/completions")
        .with_status(401)
        .with_body(ERROR_401)
        .create();

    let response = client(&server).chat(&ping().wire());

    assert!(response.content.is_empty());
    assert_eq!(response.usage, Usage::default());
    assert_eq!(response.finish_reason, None);
    assert!(matches!(
        response.error,
        Some(ProviderError::Auth { status: 401, .. })
    ));
}

/// A tool call whose arguments are not JSON still parses as a call: the raw
/// string is preserved, the response is not an error, and the caller answers it
/// with an error observation.
#[test]
fn a_non_json_tool_argument_is_preserved_as_a_string() {
    let mut server = Server::new();
    let body = r#"{"choices":[{"message":{"role":"assistant","content":null,"tool_calls":[{"id":"a","type":"function","function":{"name":"calc","arguments":"{not json"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":5,"completion_tokens":1}}"#;
    server
        .mock("POST", "/chat/completions")
        .with_status(200)
        .with_body(body)
        .create();

    let response = client(&server).chat(&ping().wire());

    assert_eq!(response.error, None);
    assert_eq!(
        response.usage,
        Usage {
            prompt_tokens: 5,
            completion_tokens: 1,
        }
    );
    assert_eq!(
        response.content,
        vec![ContentItem::ToolCall {
            tool_call_id: "a".to_owned(),
            name: "calc".to_owned(),
            arguments: Value::String("{not json".to_owned()),
        }]
    );
}

/// Arguments that parse but are not an object are preserved the same way, so a
/// later turn can report "arguments must be a JSON object" instead of guessing.
#[test]
fn a_non_object_tool_argument_is_preserved_as_a_string() {
    let mut server = Server::new();
    let body = r#"{"choices":[{"message":{"role":"assistant","content":null,"tool_calls":[{"id":"a","type":"function","function":{"name":"calc","arguments":"[1,2]"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":5,"completion_tokens":1}}"#;
    server
        .mock("POST", "/chat/completions")
        .with_status(200)
        .with_body(body)
        .create();

    let response = client(&server).chat(&ping().wire());

    assert_eq!(response.error, None);
    assert_eq!(
        response.content,
        vec![ContentItem::ToolCall {
            tool_call_id: "a".to_owned(),
            name: "calc".to_owned(),
            arguments: Value::String("[1,2]".to_owned()),
        }]
    );
}

/// A preserved string goes back on the wire verbatim, not quoted as a JSON
/// string, so the provider sees the same argument document it sent.
#[test]
fn a_preserved_string_argument_is_echoed_verbatim() {
    let request = LlmRequest::new(
        "m",
        vec![
            assistant("thinking"),
            call("a", "calc", Value::String("{not json".to_owned())),
        ],
    );

    assert_eq!(
        wire(&request)["messages"],
        json!([{
            "role": "assistant",
            "content": "thinking",
            "tool_calls": [{
                "id": "a",
                "type": "function",
                "function": {"name": "calc", "arguments": "{not json"},
            }],
        }])
    );
}

fn workspace() -> TempDir {
    tempfile::tempdir().expect("failed to create a temp directory")
}

fn kennel(dir: &TempDir) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_kennel"));
    command
        .arg("provider")
        .arg("check")
        .current_dir(dir.path())
        .env_remove("KENNEL_API_KEY")
        .env_remove("KENNEL_BASE_URL")
        .env_remove("KENNEL_MODEL");
    command
}

fn run(command: &mut Command) -> Output {
    command.output().expect("failed to run the kennel binary")
}

/// `provider check` turns the same value into one error line and exit 1.
#[test]
fn provider_check_prints_one_line_and_exits_1_on_an_error_fixture() {
    let dir = workspace();
    let mut server = Server::new();
    let mock = server
        .mock("POST", "/chat/completions")
        .with_status(401)
        .with_body(ERROR_401)
        .create();

    let output = run(kennel(&dir)
        .env("KENNEL_BASE_URL", server.url())
        .env("KENNEL_API_KEY", "test")
        .env("KENNEL_MODEL", "test-model"));

    mock.assert();
    assert_eq!(output.status.code(), Some(1), "exit: {}", output.status);
    assert!(output.stdout.is_empty());

    let stderr = String::from_utf8(output.stderr).expect("stderr is not UTF-8");
    assert_eq!(stderr.lines().count(), 1, "stderr: {stderr:?}");
    assert!(stderr.starts_with("error: "), "stderr: {stderr:?}");
}
