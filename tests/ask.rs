//! End-to-end checks of `kennel ask`: one stub server, no real network, no key.
//!
//! Every child runs inside a temp directory so the repository's `.env` cannot
//! supply a value, and receives its provider settings through `Command::env`.

use std::process::{Command, Output};

use mockito::{Matcher, Server};
use serde_json::{Value, json};
use tempfile::TempDir;

const PROMPT: &str = "What is the capital of France?";
const CHAT_PARIS: &str = r#"{"model":"m","choices":[{"message":{"role":"assistant","content":"Paris."},"finish_reason":"stop"}],"usage":{"prompt_tokens":18,"completion_tokens":2,"total_tokens":20,"cost":0,"opencode":{"billing_source":"go"}}}"#;
/// The golden trace's response: content `4`, usage 18/2, `finish_reason=stop`.
const CHAT_TRACE: &str = r#"{"model":"m","choices":[{"message":{"role":"assistant","content":"4"},"finish_reason":"stop"}],"usage":{"prompt_tokens":18,"completion_tokens":2,"total_tokens":20}}"#;
/// The calculator call both tool-round-trip tests start from.
const TOOL_ARGUMENTS: &str = r#"{"expression":"1234*5678"}"#;
/// A tool-call turn: `content` is null, so the loop must not treat it as an answer.
const CHAT_TOOL_CALL: &str = r#"{"model":"m","choices":[{"message":{"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"calculator","arguments":"{\"expression\":\"1234*5678\"}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":200,"completion_tokens":10,"total_tokens":210}}"#;
/// The answer after the tool ran, usage 14/21.
const CHAT_TOOL_ANSWER: &str = r#"{"model":"m","choices":[{"message":{"role":"assistant","content":"7006652"},"finish_reason":"stop"}],"usage":{"prompt_tokens":14,"completion_tokens":21,"total_tokens":35}}"#;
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

/// The exact body `kennel ask` sends with a given message list.
///
/// `tools` comes from the live registry, so the assertion cannot drift from the
/// definition the binary actually sends.
fn request_body(messages: Value) -> Value {
    json!({
        "model": "test-model",
        "messages": messages,
        "tools": kennel::tools::registry().definitions(),
    })
}

fn chat_mock(server: &mut Server, model: &str, content: &str) -> mockito::Mock {
    server
        .mock("POST", "/chat/completions")
        .match_header("authorization", "Bearer test")
        // A subset: every `ask` request now carries the calculator's
        // definition in `tools`, and this helper is about the message list.
        .match_body(Matcher::PartialJson(json!({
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
        .match_body(Matcher::PartialJson(json!({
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

#[test]
fn a_tool_call_round_trip_prints_the_call_and_sums_both_replies() {
    let dir = workspace();
    let mut server = Server::new();

    let first = request_body(json!([{"role": "user", "content": PROMPT}]));
    let second = request_body(json!([
        {"role": "user", "content": PROMPT},
        {
            "role": "assistant",
            "tool_calls": [{
                "id": "call_1",
                "type": "function",
                "function": {"name": "calculator", "arguments": TOOL_ARGUMENTS},
            }],
        },
        {"role": "tool", "content": "7006652", "tool_call_id": "call_1"},
    ]));

    let first_mock = server
        .mock("POST", "/chat/completions")
        .match_body(Matcher::Json(first))
        .expect(1)
        .with_status(200)
        .with_body(CHAT_TOOL_CALL)
        .create();
    let second_mock = server
        .mock("POST", "/chat/completions")
        .match_body(Matcher::Json(second))
        .expect(1)
        .with_status(200)
        .with_body(CHAT_TOOL_ANSWER)
        .create();

    let output = run(kennel(&dir)
        .arg(PROMPT)
        .env("KENNEL_BASE_URL", server.url())
        .env("KENNEL_API_KEY", "test")
        .env("KENNEL_MODEL", "test-model"));

    first_mock.assert();
    second_mock.assert();
    assert!(output.status.success(), "exit: {}", output.status);
    assert_eq!(
        stdout(&output),
        "7006652\ntokens: prompt=214 completion=31 total=245\n"
    );
    assert_eq!(
        stderr(&output),
        format!("[tool] calculator {TOOL_ARGUMENTS} -> 7006652\n")
    );
}

#[test]
fn a_failing_tool_is_an_observation_the_model_receives() {
    let dir = workspace();
    let mut server = Server::new();

    let divide = r#"{"model":"m","choices":[{"message":{"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"calculator","arguments":"{\"expression\":\"1/0\"}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":100,"completion_tokens":5}}"#;
    let answer = r#"{"model":"m","choices":[{"message":{"role":"assistant","content":"I cannot divide by zero."},"finish_reason":"stop"}],"usage":{"prompt_tokens":30,"completion_tokens":7}}"#;

    let first = request_body(json!([{"role": "user", "content": PROMPT}]));
    let second = request_body(json!([
        {"role": "user", "content": PROMPT},
        {
            "role": "assistant",
            "tool_calls": [{
                "id": "call_1",
                "type": "function",
                "function": {"name": "calculator", "arguments": r#"{"expression":"1/0"}"#},
            }],
        },
        {"role": "tool", "content": "error: division by zero", "tool_call_id": "call_1"},
    ]));

    let first_mock = server
        .mock("POST", "/chat/completions")
        .match_body(Matcher::Json(first))
        .expect(1)
        .with_status(200)
        .with_body(divide)
        .create();
    let second_mock = server
        .mock("POST", "/chat/completions")
        .match_body(Matcher::Json(second))
        .expect(1)
        .with_status(200)
        .with_body(answer)
        .create();

    let output = run(kennel(&dir)
        .arg(PROMPT)
        .env("KENNEL_BASE_URL", server.url())
        .env("KENNEL_API_KEY", "test")
        .env("KENNEL_MODEL", "test-model"));

    first_mock.assert();
    second_mock.assert();
    assert!(output.status.success(), "exit: {}", output.status);
    assert_eq!(
        stdout(&output),
        "I cannot divide by zero.\ntokens: prompt=130 completion=12 total=142\n"
    );
    assert!(
        stderr(&output).contains("-> error: division by zero"),
        "stderr: {:?}",
        stderr(&output)
    );
}

/// A call with unparseable arguments is answered with an error observation, not
/// a run failure: the assistant turn is echoed with its raw arguments, the tool
/// never runs, and the model gets a chance to correct itself.
#[test]
fn invalid_tool_arguments_are_an_error_observation_and_the_run_continues() {
    let dir = workspace();
    let mut server = Server::new();

    const RAW: &str = "{not json";
    let detail = serde_json::from_str::<Value>(RAW)
        .expect_err("the fixture raw must not parse")
        .to_string();
    let observation = format!("invalid arguments: {detail}");
    assert!(observation.starts_with("invalid arguments:"));

    let invalid_call = r#"{"model":"m","choices":[{"message":{"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"calculator","arguments":"{not json"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":100,"completion_tokens":5}}"#;
    let answer = r#"{"model":"m","choices":[{"message":{"role":"assistant","content":"The arguments were not JSON; please retry."},"finish_reason":"stop"}],"usage":{"prompt_tokens":30,"completion_tokens":7}}"#;

    let first = request_body(json!([{"role": "user", "content": PROMPT}]));
    let second = request_body(json!([
        {"role": "user", "content": PROMPT},
        {
            "role": "assistant",
            "tool_calls": [{
                "id": "call_1",
                "type": "function",
                "function": {"name": "calculator", "arguments": RAW},
            }],
        },
        {"role": "tool", "content": observation, "tool_call_id": "call_1"},
    ]));

    let first_mock = server
        .mock("POST", "/chat/completions")
        .match_body(Matcher::Json(first))
        .expect(1)
        .with_status(200)
        .with_body(invalid_call)
        .create();
    let second_mock = server
        .mock("POST", "/chat/completions")
        .match_body(Matcher::Json(second))
        .expect(1)
        .with_status(200)
        .with_body(answer)
        .create();

    let output = run(kennel(&dir)
        .arg(PROMPT)
        .env("KENNEL_BASE_URL", server.url())
        .env("KENNEL_API_KEY", "test")
        .env("KENNEL_MODEL", "test-model"));

    first_mock.assert();
    second_mock.assert();
    assert!(output.status.success(), "exit: {}", output.status);
    assert_eq!(
        stdout(&output),
        "The arguments were not JSON; please retry.\ntokens: prompt=130 completion=12 total=142\n"
    );
    assert_eq!(
        stderr(&output),
        format!("[tool] calculator {RAW} -> error: invalid arguments: {detail}\n")
    );
}

#[test]
fn the_loop_stops_at_eight_provider_calls() {
    let dir = workspace();
    let mut server = Server::new();
    let mock = server
        .mock("POST", "/chat/completions")
        .expect(8)
        .with_status(200)
        .with_body(CHAT_TOOL_CALL)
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
    assert!(
        stderr.contains("error: tool loop did not finish within 8 steps"),
        "stderr: {stderr:?}"
    );
    assert_eq!(
        stderr
            .lines()
            .filter(|line| line.starts_with("[tool] "))
            .count(),
        8,
        "stderr: {stderr:?}"
    );
}
