//! Provider-call checks: one stub server, no real network, no API key.
//!
//! The client tests run in-process; the CLI tests spawn the binary against the
//! same stub with `Command::env`. Every child runs inside a temp directory so
//! the repository's `.env` cannot supply a value.

use std::process::{Command, Output};

use kennel::config::{Config, ENV_API_KEY, Source};
use kennel::context::{ContentItem, MessageRole};
use kennel::llm::{LlmClient, ProviderError};
use kennel::request::LlmRequest;
use mockito::{Matcher, Server};
use serde_json::json;
use tempfile::TempDir;

const PROMPT: &str = "Reply with the single word: ok";
const CHAT_BASIC: &str = include_str!("fixtures/openai/chat_basic.json");
const ERROR_401: &str = include_str!("fixtures/openai/error_401.json");
const ERROR_429: &str = include_str!("fixtures/openai/error_429.json");
const ERROR_400_CONTEXT: &str = include_str!("fixtures/openai/error_400_context.json");
const ERROR_MALFORMED: &str = include_str!("fixtures/openai/error_malformed.txt");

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

fn user(text: &str) -> ContentItem {
    ContentItem::Message {
        role: MessageRole::User,
        content: text.to_owned(),
    }
}

fn request() -> LlmRequest {
    LlmRequest::new("test-model", vec![user(PROMPT)])
}

fn chat_mock(server: &mut Server) -> mockito::Mock {
    server
        .mock("POST", "/chat/completions")
        .match_header("authorization", "Bearer test")
        .match_header(
            "content-type",
            Matcher::Regex("^application/json".to_owned()),
        )
        .match_header("user-agent", Matcher::Regex("^kennel/".to_owned()))
        .match_header(
            "x-opencode-session",
            Matcher::Regex("^[0-9a-f-]{36}$".to_owned()),
        )
        .match_body(Matcher::Json(json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": PROMPT}],
            "tools": [],
        })))
        .with_status(200)
        .with_body(CHAT_BASIC)
        .create()
}

#[test]
fn chat_returns_content_and_usage_from_the_gateway_shape() {
    let mut server = Server::new();
    let mock = chat_mock(&mut server);
    let client = LlmClient::new(&config(server.url())).expect("client");

    let response = client.chat(&request().wire());

    mock.assert();
    assert_eq!(response.error, None);
    assert_eq!(
        response.content,
        vec![ContentItem::Message {
            role: MessageRole::Assistant,
            content: "ok".to_owned(),
        }]
    );
    assert_eq!(response.usage.prompt_tokens, 37);
    assert_eq!(response.usage.completion_tokens, 10);
}

#[test]
fn a_tool_call_turn_parses_with_a_null_content() {
    let mut server = Server::new();
    let body = r#"{"model":"m","choices":[{"message":{"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"calculator","arguments":"{\"expression\":\"1+1\"}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":200,"completion_tokens":10}}"#;
    let mock = server
        .mock("POST", "/chat/completions")
        .with_status(200)
        .with_body(body)
        .create();
    let client = LlmClient::new(&config(server.url())).expect("client");

    let response = client.chat(&request().wire());

    mock.assert();
    assert_eq!(response.error, None);
    assert_eq!(response.finish_reason.as_deref(), Some("tool_calls"));
    assert_eq!(
        response.content,
        vec![ContentItem::ToolCall {
            tool_call_id: "call_1".to_owned(),
            name: "calculator".to_owned(),
            arguments: json!({"expression": "1+1"}),
        }]
    );
}

#[test]
fn request_messages_never_carry_a_null_and_tools_are_always_present() {
    let bare = LlmRequest::new("m", vec![user("ping")]);

    assert_eq!(
        serde_json::to_value(bare.wire()).expect("serializes"),
        json!({
            "model": "m",
            "messages": [{"role": "user", "content": "ping"}],
            "tools": [],
        })
    );

    let call = ContentItem::ToolCall {
        tool_call_id: "call_1".to_owned(),
        name: "calculator".to_owned(),
        arguments: json!({"expression": "1+1"}),
    };
    let follow_up = LlmRequest::new(
        "m",
        vec![
            user("ping"),
            ContentItem::Message {
                role: MessageRole::Assistant,
                content: "thinking".to_owned(),
            },
            call,
            ContentItem::ToolResult {
                tool_call_id: "call_1".to_owned(),
                name: "calculator".to_owned(),
                status: kennel::context::ToolStatus::Success,
                content: vec!["2".to_owned()],
            },
        ],
    );

    assert_eq!(
        serde_json::to_value(follow_up.wire()).expect("serializes"),
        json!({
            "model": "m",
            "messages": [
                {"role": "user", "content": "ping"},
                {
                    "role": "assistant",
                    "content": "thinking",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "calculator", "arguments": "{\"expression\":\"1+1\"}"},
                    }],
                },
                {"role": "tool", "content": "2", "tool_call_id": "call_1"},
            ],
            "tools": [],
        })
    );
}

#[test]
fn a_trailing_slash_and_the_v1_suffix_are_preserved() {
    let mut server = Server::new();
    let mock = server
        .mock("POST", "/v1/chat/completions")
        .with_status(200)
        .with_body(CHAT_BASIC)
        .create();
    let client = LlmClient::new(&config(format!("{}/v1/", server.url()))).expect("client");

    let response = client.chat(&request().wire());

    assert_eq!(response.error, None);
    mock.assert();
}

#[test]
fn a_401_is_an_auth_error() {
    let mut server = Server::new();
    server
        .mock("POST", "/chat/completions")
        .with_status(401)
        .with_body(ERROR_401)
        .create();
    let client = LlmClient::new(&config(server.url())).expect("client");

    let response = client.chat(&request().wire());
    let error = response.error.expect("401 must fail");

    assert!(matches!(error, ProviderError::Auth { status: 401, .. }));
    assert!(error.to_string().contains("authentication"));
    assert!(!error.to_string().contains("test"));
    assert!(response.content.is_empty());
    assert_eq!(response.usage, kennel::llm::Usage::default());
}

#[test]
fn a_429_is_a_rate_limit_error() {
    let mut server = Server::new();
    server
        .mock("POST", "/chat/completions")
        .with_status(429)
        .with_body(ERROR_429)
        .create();
    let client = LlmClient::new(&config(server.url())).expect("client");

    let error = client.chat(&request().wire()).error.expect("429 must fail");

    assert!(matches!(
        error,
        ProviderError::RateLimit { status: 429, .. }
    ));
    assert!(error.to_string().contains("rate limit"));
}

#[test]
fn a_400_about_context_is_a_context_length_error() {
    let mut server = Server::new();
    server
        .mock("POST", "/chat/completions")
        .with_status(400)
        .with_body(ERROR_400_CONTEXT)
        .create();
    let client = LlmClient::new(&config(server.url())).expect("client");

    let error = client.chat(&request().wire()).error.expect("400 must fail");

    assert!(matches!(
        error,
        ProviderError::ContextLength { status: 400, .. }
    ));
    assert!(error.to_string().contains("context length"));
}

#[test]
fn a_body_that_is_not_json_is_malformed() {
    let mut server = Server::new();
    server
        .mock("POST", "/chat/completions")
        .with_status(200)
        .with_body(ERROR_MALFORMED)
        .create();
    let client = LlmClient::new(&config(server.url())).expect("client");

    let error = client
        .chat(&request().wire())
        .error
        .expect("bad JSON must fail");

    assert!(matches!(error, ProviderError::Malformed { .. }));
}

#[test]
fn a_response_without_choices_is_malformed() {
    let mut server = Server::new();
    server
        .mock("POST", "/chat/completions")
        .with_status(200)
        .with_body(r#"{"usage":{"prompt_tokens":3,"completion_tokens":0}}"#)
        .create();
    let client = LlmClient::new(&config(server.url())).expect("client");

    let error = client
        .chat(&request().wire())
        .error
        .expect("no choices must fail");

    assert!(matches!(error, ProviderError::Malformed { .. }));
}

#[test]
fn a_refused_connection_is_a_network_error() {
    let client = LlmClient::new(&config("http://127.0.0.1:1".to_owned())).expect("client");

    let error = client
        .chat(&request().wire())
        .error
        .expect("unreachable host must fail");

    assert!(matches!(error, ProviderError::Network { .. }));
}

#[test]
fn an_unknown_status_is_reported_with_a_truncated_body() {
    let mut server = Server::new();
    // A long body of ordinary words: a single 1000-character run is scrubbed as a
    // key-shaped token, so it would no longer exercise the cap.
    let body = "the gateway is unavailable and says nothing useful ".repeat(40);
    server
        .mock("POST", "/chat/completions")
        .with_status(500)
        .with_body(body.as_str())
        .create();
    let client = LlmClient::new(&config(server.url())).expect("client");

    let error = client.chat(&request().wire()).error.expect("500 must fail");

    assert!(matches!(error, ProviderError::Status { status: 500, .. }));
    let body = match &error {
        ProviderError::Status { body, .. } => body,
        other => panic!("unexpected variant: {other:?}"),
    };
    assert_eq!(body.chars().count(), 300);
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

fn stdout(output: &Output) -> String {
    String::from_utf8(output.stdout.clone()).expect("stdout is not UTF-8")
}

fn stderr(output: &Output) -> String {
    String::from_utf8(output.stderr.clone()).expect("stderr is not UTF-8")
}

#[test]
fn cli_provider_check_prints_one_status_line() {
    let dir = workspace();
    let mut server = Server::new();
    let mock = chat_mock(&mut server);

    let output = run(kennel(&dir)
        .env("KENNEL_BASE_URL", server.url())
        .env("KENNEL_API_KEY", "test")
        .env("KENNEL_MODEL", "test-model"));

    mock.assert();
    assert!(output.status.success(), "exit: {}", output.status);

    let stdout = stdout(&output);
    assert_eq!(stdout.lines().count(), 1, "stdout: {stdout:?}");
    assert!(stdout.contains("model=test-model"), "stdout: {stdout:?}");
    assert!(stdout.contains("status=ok"), "stdout: {stdout:?}");
    assert!(stdout.contains("prompt_tokens=37"), "stdout: {stdout:?}");
    assert!(
        stdout.contains("completion_tokens=10"),
        "stdout: {stdout:?}"
    );
    assert!(stdout.contains("latency_ms="), "stdout: {stdout:?}");
    assert!(output.stderr.is_empty(), "stderr: {:?}", stderr(&output));
}

#[test]
fn cli_provider_check_reports_auth_failure_and_exits_1() {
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
    assert!(output.stdout.is_empty(), "stdout: {:?}", stdout(&output));

    let stderr = stderr(&output);
    assert_eq!(stderr.lines().count(), 1, "stderr: {stderr:?}");
    assert!(stderr.contains("authentication"), "stderr: {stderr:?}");
    assert!(
        !stderr.contains("test"),
        "stderr leaked the key: {stderr:?}"
    );
}

#[test]
fn cli_provider_check_echoes_the_request_without_a_network_call() {
    let dir = workspace();
    let mut server = Server::new();
    let mock = server.mock("POST", "/chat/completions").expect(0).create();

    let output = run(kennel(&dir)
        .arg("--echo-request")
        .env("KENNEL_BASE_URL", server.url())
        .env("KENNEL_API_KEY", "test")
        .env("KENNEL_MODEL", "test-model"));

    mock.assert();
    assert!(output.status.success(), "exit: {}", output.status);
    assert_eq!(
        stdout(&output),
        "{\"model\":\"test-model\",\"messages\":[{\"role\":\"system\",\"content\":\"You are a helpful assistant.\"},{\"role\":\"user\",\"content\":\"ping\"}],\"tools\":[]}\n"
    );
    assert_eq!(stderr(&output), "");
}

#[test]
fn an_echo_without_a_key_still_exits_2() {
    let dir = workspace();

    let output = run(kennel(&dir).arg("--echo-request"));

    assert_eq!(output.status.code(), Some(2), "exit: {}", output.status);
    assert!(output.stdout.is_empty(), "stdout: {:?}", stdout(&output));
    assert_eq!(stderr(&output), "error: KENNEL_API_KEY is not set\n");
}

#[test]
fn a_missing_key_still_exits_2() {
    let dir = workspace();

    let output = run(&mut kennel(&dir));

    assert_eq!(output.status.code(), Some(2), "exit: {}", output.status);
    assert_eq!(stderr(&output), "error: KENNEL_API_KEY is not set\n");
}

#[test]
fn provider_with_unknown_arguments_prints_usage_and_exits_2() {
    let dir = workspace();

    let output = run(Command::new(env!("CARGO_BIN_EXE_kennel"))
        .arg("provider")
        .arg("--bogus")
        .current_dir(dir.path()));

    assert_eq!(output.status.code(), Some(2), "exit: {}", output.status);
    assert!(output.stdout.is_empty(), "stdout: {:?}", stdout(&output));
    assert!(
        stderr(&output).contains("Usage"),
        "stderr: {:?}",
        stderr(&output)
    );
}
