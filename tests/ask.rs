//! End-to-end checks of `kennel ask`: one stub server, no real network, no key.
//!
//! Every child runs inside a temp directory so the repository's `.env` cannot
//! supply a value, and receives its provider settings through `Command::env`.

use std::process::{Command, Output};

use mockito::{Matcher, Server};
use serde_json::json;
use tempfile::TempDir;

const PROMPT: &str = "What is the capital of France?";
const CHAT_PARIS: &str = r#"{"model":"m","choices":[{"message":{"role":"assistant","content":"Paris."},"finish_reason":"stop"}],"usage":{"prompt_tokens":18,"completion_tokens":2,"total_tokens":20,"cost":0,"opencode":{"billing_source":"go"}}}"#;
/// The golden trace's response: content `4`, usage 18/2, `finish_reason=stop`.
const CHAT_TRACE: &str = r#"{"model":"m","choices":[{"message":{"role":"assistant","content":"4"},"finish_reason":"stop"}],"usage":{"prompt_tokens":18,"completion_tokens":2,"total_tokens":20}}"#;
const ERROR_401: &str = include_str!("fixtures/openai/error_401.json");
const SECRET: &str = "sk-trace-DO-NOT-PRINT";

fn workspace() -> TempDir {
    tempfile::tempdir().expect("failed to create a temp directory")
}

fn kennel(dir: &TempDir) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_kennel"));
    command
        .arg("ask")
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

fn chat_mock(server: &mut Server, model: &str, content: &str) -> mockito::Mock {
    server
        .mock("POST", "/chat/completions")
        .match_header("authorization", "Bearer test")
        .match_body(Matcher::Json(json!({
            "model": model,
            "messages": [{"role": "user", "content": content}],
        })))
        .with_status(200)
        .with_body(CHAT_PARIS)
        .create()
}

#[test]
fn ask_prints_the_answer_then_one_tokens_line() {
    let dir = workspace();
    let mut server = Server::new();
    let mock = chat_mock(&mut server, "test-model", PROMPT);

    let output = run(kennel(&dir)
        .arg(PROMPT)
        .env("KENNEL_BASE_URL", server.url())
        .env("KENNEL_API_KEY", "test")
        .env("KENNEL_MODEL", "test-model"));

    mock.assert();
    assert!(output.status.success(), "exit: {}", output.status);
    assert_eq!(
        stdout(&output),
        "Paris.\ntokens: prompt=18 completion=2 total=20\n"
    );
    assert!(output.stderr.is_empty(), "stderr: {:?}", stderr(&output));
}

#[test]
fn a_content_newline_does_not_add_a_second_one() {
    let dir = workspace();
    let mut server = Server::new();
    let body = CHAT_PARIS.replace("\"content\":\"Paris.\"", "\"content\":\"Paris.\\n\"");
    let mock = server
        .mock("POST", "/chat/completions")
        .with_status(200)
        .with_body(body)
        .create();

    let output = run(kennel(&dir)
        .arg(PROMPT)
        .env("KENNEL_BASE_URL", server.url())
        .env("KENNEL_API_KEY", "test")
        .env("KENNEL_MODEL", "test-model"));

    mock.assert();
    assert!(output.status.success(), "exit: {}", output.status);
    assert_eq!(
        stdout(&output),
        "Paris.\ntokens: prompt=18 completion=2 total=20\n"
    );
}

#[test]
fn a_401_exits_1_with_one_error_line_and_no_answer() {
    let dir = workspace();
    let mut server = Server::new();
    let mock = server
        .mock("POST", "/chat/completions")
        .with_status(401)
        .with_body(ERROR_401)
        .create();

    let output = run(kennel(&dir)
        .arg(PROMPT)
        .env("KENNEL_BASE_URL", server.url())
        .env("KENNEL_API_KEY", "test")
        .env("KENNEL_MODEL", "test-model"));

    mock.assert();
    assert_eq!(output.status.code(), Some(1), "exit: {}", output.status);
    assert!(output.stdout.is_empty(), "stdout: {:?}", stdout(&output));

    let stderr = stderr(&output);
    assert_eq!(stderr.lines().count(), 1, "stderr: {stderr:?}");
    assert!(
        stderr.starts_with("error: authentication failed"),
        "stderr: {stderr:?}"
    );
}

#[test]
fn the_model_flag_overrides_the_configured_model() {
    let dir = workspace();
    let mut server = Server::new();
    let mock = chat_mock(&mut server, "override-model", PROMPT);

    let output = run(kennel(&dir)
        .arg(PROMPT)
        .arg("--model")
        .arg("override-model")
        .env("KENNEL_BASE_URL", server.url())
        .env("KENNEL_API_KEY", "test")
        .env("KENNEL_MODEL", "configured-model"));

    mock.assert();
    assert!(output.status.success(), "exit: {}", output.status);
    assert_eq!(
        stderr(&output),
        "",
        "the configured model reached the request: {}",
        stderr(&output)
    );
}

#[test]
fn the_base_url_flag_overrides_the_configured_base_url() {
    let dir = workspace();
    let mut server = Server::new();
    let mock = chat_mock(&mut server, "test-model", PROMPT);

    let output = run(kennel(&dir)
        .arg(PROMPT)
        .arg("--base-url")
        .arg(server.url())
        .env("KENNEL_BASE_URL", "http://127.0.0.1:1")
        .env("KENNEL_API_KEY", "test")
        .env("KENNEL_MODEL", "test-model"));

    mock.assert();
    assert!(output.status.success(), "exit: {}", output.status);
    assert!(
        stdout(&output).starts_with("Paris.\n"),
        "stdout: {:?}",
        stdout(&output)
    );
}

#[test]
fn unquoted_words_are_joined_into_one_prompt() {
    let dir = workspace();
    let mut server = Server::new();
    let mock = chat_mock(&mut server, "test-model", "what is 2 + 2");

    let output = run(kennel(&dir)
        .args(["what", "is", "2", "+", "2"])
        .env("KENNEL_BASE_URL", server.url())
        .env("KENNEL_API_KEY", "test")
        .env("KENNEL_MODEL", "test-model"));

    mock.assert();
    assert!(output.status.success(), "exit: {}", output.status);
}

#[test]
fn flags_may_follow_the_prompt_words() {
    let dir = workspace();
    let mut server = Server::new();
    let mock = chat_mock(&mut server, "override-model", "what is 2 + 2");

    let output = run(kennel(&dir)
        .args(["what", "is", "2", "+", "2", "--model", "override-model"])
        .env("KENNEL_BASE_URL", server.url())
        .env("KENNEL_API_KEY", "test")
        .env("KENNEL_MODEL", "configured-model"));

    mock.assert();
    assert!(output.status.success(), "exit: {}", output.status);
}

#[test]
fn an_empty_prompt_is_a_usage_error() {
    let dir = workspace();
    let mut server = Server::new();
    let mock = server
        .mock("POST", "/chat/completions")
        .expect(0)
        .with_status(200)
        .with_body(CHAT_PARIS)
        .create();

    let output = run(kennel(&dir)
        .env("KENNEL_BASE_URL", server.url())
        .env("KENNEL_API_KEY", "test")
        .env("KENNEL_MODEL", "test-model"));

    mock.assert();
    assert_eq!(output.status.code(), Some(2), "exit: {}", output.status);
    assert!(output.stdout.is_empty(), "stdout: {:?}", stdout(&output));
    assert!(
        stderr(&output).contains("Usage"),
        "stderr: {:?}",
        stderr(&output)
    );
}

#[test]
fn an_unknown_flag_is_a_usage_error() {
    let dir = workspace();
    let mut server = Server::new();
    let mock = server
        .mock("POST", "/chat/completions")
        .expect(0)
        .with_status(200)
        .with_body(CHAT_PARIS)
        .create();

    let output = run(kennel(&dir)
        .arg("--bogus")
        .arg(PROMPT)
        .env("KENNEL_BASE_URL", server.url())
        .env("KENNEL_API_KEY", "test")
        .env("KENNEL_MODEL", "test-model"));

    mock.assert();
    assert_eq!(output.status.code(), Some(2), "exit: {}", output.status);
    assert!(output.stdout.is_empty(), "stdout: {:?}", stdout(&output));
    assert!(
        stderr(&output).contains("Usage"),
        "stderr: {:?}",
        stderr(&output)
    );
}

#[test]
fn trace_is_four_contiguous_lines_on_stderr_and_stdout_is_unchanged() {
    let dir = workspace();
    let mut server = Server::new();
    let mock = server
        .mock("POST", "/chat/completions")
        .match_header("authorization", "Bearer test")
        .match_body(Matcher::Json(json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "What is 2 + 2?"}],
        })))
        .with_status(200)
        .with_body(CHAT_TRACE)
        .create();

    let output = run(kennel(&dir)
        .args(["What is 2 + 2?", "--trace"])
        .env("KENNEL_BASE_URL", server.url())
        .env("KENNEL_API_KEY", "test")
        .env("KENNEL_MODEL", "test-model"));

    mock.assert();
    assert!(output.status.success(), "exit: {}", output.status);
    assert_eq!(
        stdout(&output),
        "4\ntokens: prompt=18 completion=2 total=20\n"
    );

    // The task says "timestamps masked"; the trace prints no timestamp at all,
    // so there is nothing to mask and this comparison is exact.
    assert_eq!(
        stderr(&output),
        include_str!("fixtures/trace/ask_trace.golden")
    );
}

#[test]
fn without_trace_stderr_stays_empty() {
    let dir = workspace();
    let mut server = Server::new();
    let mock = server
        .mock("POST", "/chat/completions")
        .with_status(200)
        .with_body(CHAT_TRACE)
        .create();

    let output = run(kennel(&dir)
        .arg("What is 2 + 2?")
        .env("KENNEL_BASE_URL", server.url())
        .env("KENNEL_API_KEY", "test")
        .env("KENNEL_MODEL", "test-model"));

    mock.assert();
    assert!(output.status.success(), "exit: {}", output.status);
    assert_eq!(stderr(&output), "");
}

#[test]
fn the_trace_never_prints_the_api_key() {
    let dir = workspace();
    let mut server = Server::new();
    let mock = server
        .mock("POST", "/chat/completions")
        .with_status(200)
        .with_body(CHAT_TRACE)
        .create();

    // `--trace` first also proves the flag is accepted before the words.
    let output = run(kennel(&dir)
        .args(["--trace", "What is 2 + 2?"])
        .env("KENNEL_BASE_URL", server.url())
        .env("KENNEL_API_KEY", SECRET)
        .env("KENNEL_MODEL", "test-model"));

    mock.assert();
    assert!(output.status.success(), "exit: {}", output.status);
    assert!(!stdout(&output).contains(SECRET), "key leaked to stdout");
    assert!(!stderr(&output).contains(SECRET), "key leaked to stderr");
}

#[test]
fn a_provider_error_under_trace_reports_failed_without_the_key() {
    let dir = workspace();
    let mut server = Server::new();
    let mock = server
        .mock("POST", "/chat/completions")
        .with_status(401)
        .with_body(ERROR_401)
        .create();

    let output = run(kennel(&dir)
        .arg(PROMPT)
        .arg("--trace")
        .env("KENNEL_BASE_URL", server.url())
        .env("KENNEL_API_KEY", SECRET)
        .env("KENNEL_MODEL", "test-model"));

    mock.assert();
    assert_eq!(output.status.code(), Some(1), "exit: {}", output.status);
    assert!(output.stdout.is_empty(), "stdout: {:?}", stdout(&output));

    let stderr = stderr(&output);
    let started = stderr
        .find("run.started")
        .unwrap_or_else(|| panic!("no run.started in stderr: {stderr:?}"));
    let request = stderr
        .find("provider.request")
        .unwrap_or_else(|| panic!("no provider.request in stderr: {stderr:?}"));
    let finished = stderr
        .find("run.finished status=failed")
        .unwrap_or_else(|| panic!("no failed run.finished in stderr: {stderr:?}"));
    assert!(
        started < request && request < finished,
        "out of order: {stderr:?}"
    );
    assert!(!stderr.contains(SECRET), "key leaked to stderr");
}

#[test]
fn an_absent_finish_reason_renders_unknown() {
    let dir = workspace();
    let mut server = Server::new();
    let body = r#"{"choices":[{"message":{"role":"assistant","content":"4"}}],"usage":{"prompt_tokens":1,"completion_tokens":1}}"#;
    let mock = server
        .mock("POST", "/chat/completions")
        .with_status(200)
        .with_body(body)
        .create();

    let output = run(kennel(&dir)
        .args(["What is 2 + 2?", "--trace"])
        .env("KENNEL_BASE_URL", server.url())
        .env("KENNEL_API_KEY", "test")
        .env("KENNEL_MODEL", "test-model"));

    mock.assert();
    assert!(output.status.success(), "exit: {}", output.status);
    assert!(
        stderr(&output).contains("finish=unknown"),
        "stderr: {:?}",
        stderr(&output)
    );
}
