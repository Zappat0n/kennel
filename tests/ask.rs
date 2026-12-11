//! End-to-end checks of `kennel ask`: one stub server, no real network, no key.
//!
//! Every child runs inside a temp directory so the repository's `.env` cannot
//! supply a value, and receives its provider settings through `Command::env`.

use std::process::{Command, Output};

use kennel::tools::final_answer::FinalAnswer;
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
/// A structured run's only turn: the answer arrives as a `final_answer` call.
const FINAL_ANSWER_ARGS: &str = r#"{"sentiment":"positive","confidence":0.92}"#;
const CHAT_FINAL_ANSWER: &str = r#"{"model":"m","choices":[{"message":{"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"final_answer","arguments":"{\"sentiment\":\"positive\",\"confidence\":0.92}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":40,"completion_tokens":8,"total_tokens":48}}"#;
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

/// The absolute path of the structured-output fixture, so the child process
/// finds it whatever its working directory.
fn sentiment_schema_path() -> String {
    concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/sentiment.schema.json"
    )
    .to_owned()
}

/// The exact body a `--output` run sends: the built-ins plus the dynamic
/// `final_answer` definition, with the forced tool choice.
fn structured_request_body(messages: Value) -> Value {
    let schema: Value = serde_json::from_str(include_str!("fixtures/sentiment.schema.json"))
        .expect("the fixture is a JSON Schema object");
    let mut registry = kennel::tools::registry();

    registry
        .register(Box::new(
            FinalAnswer::new(schema).expect("the fixture schema compiles"),
        ))
        .expect("final_answer registers once");

    json!({
        "model": "test-model",
        "messages": messages,
        "tools": registry.definitions(),
        "tool_choice": "required",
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
fn ask_prints_a_labelled_answer_usage_and_status() {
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
        "answer: Paris.\ntokens: prompt=18 completion=2 total=20\nstatus=ok steps=1\n"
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
        "answer: Paris.\ntokens: prompt=18 completion=2 total=20\nstatus=ok steps=1\n"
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
    // No answer and no usage: the call never produced a response. The terminal
    // status still says why the run ended.
    assert_eq!(stdout(&output), "status=failed steps=0\n");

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
        stdout(&output).starts_with("answer: Paris.\n"),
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
fn trace_is_step_grouped_on_stderr_and_stdout_stays_answer_only() {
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
        "answer: 4\ntokens: prompt=18 completion=2 total=20\nstatus=ok steps=1\n"
    );

    // The trace prints no timestamp, so this comparison is exact.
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
    // The run failed before any response, so there is no event to trace; the
    // terminal status carries the outcome.
    assert_eq!(stdout(&output), "status=failed steps=0\n");

    let stderr = stderr(&output);
    assert_eq!(stderr.lines().count(), 1, "stderr: {stderr:?}");
    assert!(
        stderr.starts_with("error: authentication failed"),
        "stderr: {stderr:?}"
    );
    assert!(!stderr.contains("[trace]"), "stderr: {stderr:?}");
    assert!(!stderr.contains(SECRET), "key leaked to stderr");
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
        "answer: 7006652\ntokens: prompt=214 completion=31 total=245\nstatus=ok steps=2\n"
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
        .args([PROMPT, "--trace"])
        .env("KENNEL_BASE_URL", server.url())
        .env("KENNEL_API_KEY", "test")
        .env("KENNEL_MODEL", "test-model"));

    first_mock.assert();
    second_mock.assert();
    assert!(output.status.success(), "exit: {}", output.status);
    assert_eq!(
        stdout(&output),
        "answer: I cannot divide by zero.\ntokens: prompt=130 completion=12 total=142\nstatus=ok steps=2\n"
    );
    // The tool failure is one `tool.result` observation; the run continues and
    // the model's recovery is the final response.
    assert_eq!(
        stderr(&output),
        concat!(
            "[trace] step=1 event=tool.call tool=calculator args={\"expression\":\"1/0\"}\n",
            "[trace] step=1 event=tool.result ok=false error=\"division by zero\"\n",
            "[trace] step=2 event=provider.response final=true\n",
        )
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
        "answer: The arguments were not JSON; please retry.\ntokens: prompt=130 completion=12 total=142\nstatus=ok steps=2\n"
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
    assert_eq!(
        stdout(&output),
        "tokens: prompt=1600 completion=80 total=1680\nstatus=max_steps steps=8\n"
    );

    let stderr = stderr(&output);
    assert!(
        !stderr.contains("error:"),
        "the cap is a status, not a generic error: {stderr:?}"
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

/// A cap that stops a working turn keeps that turn's text: `answer:` carries
/// the partial output and the status says the run did not reach a final answer.
#[test]
fn max_steps_keeps_the_partial_text_of_a_working_turn() {
    let dir = workspace();
    let mut server = Server::new();
    let body = r#"{"model":"m","choices":[{"message":{"role":"assistant","content":"Let me compute.","tool_calls":[{"id":"call_1","type":"function","function":{"name":"calculator","arguments":"{\"expression\":\"1234*5678\"}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":200,"completion_tokens":10}}"#;
    let mock = server
        .mock("POST", "/chat/completions")
        .expect(1)
        .with_status(200)
        .with_body(body)
        .create();

    let output = run(kennel(&dir)
        .args([PROMPT, "--max-steps", "1"])
        .env("KENNEL_BASE_URL", server.url())
        .env("KENNEL_API_KEY", "test")
        .env("KENNEL_MODEL", "test-model"));

    mock.assert();
    assert_eq!(output.status.code(), Some(1), "exit: {}", output.status);
    assert_eq!(
        stdout(&output),
        "answer: Let me compute.\ntokens: prompt=200 completion=10 total=210\nstatus=max_steps steps=1\n"
    );
}

/// The flag the proof uses: one provider call, then the cap. The trace groups
/// the call and its result in the same step and the run reports `max_steps`.
#[test]
fn max_steps_one_stops_after_one_step_and_prints_max_steps() {
    let dir = workspace();
    let mut server = Server::new();
    let mock = server
        .mock("POST", "/chat/completions")
        .expect(1)
        .with_status(200)
        .with_body(CHAT_TOOL_CALL)
        .create();

    let output = run(kennel(&dir)
        .args([PROMPT, "--max-steps", "1", "--trace"])
        .env("KENNEL_BASE_URL", server.url())
        .env("KENNEL_API_KEY", "test")
        .env("KENNEL_MODEL", "test-model"));

    mock.assert();
    assert_eq!(output.status.code(), Some(1), "exit: {}", output.status);
    assert_eq!(
        stdout(&output),
        "tokens: prompt=200 completion=10 total=210\nstatus=max_steps steps=1\n"
    );
    assert_eq!(
        stderr(&output),
        concat!(
            "[trace] step=1 event=tool.call tool=calculator args={\"expression\":\"1234*5678\"}\n",
            "[trace] step=1 event=tool.result ok=true output=\"7006652\"\n",
        )
    );
}

#[test]
fn max_steps_without_a_value_is_a_usage_error_and_makes_no_request() {
    let dir = workspace();
    let mut server = Server::new();
    let mock = server.mock("POST", "/chat/completions").expect(0).create();

    let output = run(kennel(&dir)
        .args([PROMPT, "--max-steps"])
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
fn max_steps_zero_is_a_usage_error_and_makes_no_request() {
    let dir = workspace();
    let mut server = Server::new();
    let mock = server.mock("POST", "/chat/completions").expect(0).create();

    let output = run(kennel(&dir)
        .args([PROMPT, "--max-steps", "0"])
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

/// T-v03-06's CLI mock: `--output` adds the `final_answer` tool built from the
/// schema and forces `tool_choice=required`; the accepted payload is the answer.
#[test]
fn output_prints_the_validated_json_and_forces_the_final_answer_tool() {
    let dir = workspace();
    let mut server = Server::new();
    let body = structured_request_body(json!([{"role": "user", "content": PROMPT}]));
    let mock = server
        .mock("POST", "/chat/completions")
        .match_body(Matcher::Json(body))
        .expect(1)
        .with_status(200)
        .with_body(CHAT_FINAL_ANSWER)
        .create();

    let output = run(kennel(&dir)
        .arg(PROMPT)
        .arg("--output")
        .arg(sentiment_schema_path())
        .env("KENNEL_BASE_URL", server.url())
        .env("KENNEL_API_KEY", "test")
        .env("KENNEL_MODEL", "test-model"));

    mock.assert();
    assert!(output.status.success(), "exit: {}", output.status);
    assert_eq!(
        stdout(&output),
        format!(
            "answer: {FINAL_ANSWER_ARGS}\ntokens: prompt=40 completion=8 total=48\nstatus=ok steps=1\n"
        )
    );
    assert_eq!(
        stderr(&output),
        format!("[tool] final_answer {FINAL_ANSWER_ARGS} -> {FINAL_ANSWER_ARGS}\n")
    );
}

/// A schema file that is not there is a usage error raised before the provider
/// is contacted: one `error:` line, no answer, no request.
#[test]
fn output_with_a_missing_schema_file_exits_2_and_makes_no_request() {
    let dir = workspace();
    let mut server = Server::new();
    let mock = server.mock("POST", "/chat/completions").expect(0).create();

    let output = run(kennel(&dir)
        .arg(PROMPT)
        .args(["--output", "no-such-schema.json"])
        .env("KENNEL_BASE_URL", server.url())
        .env("KENNEL_API_KEY", "test")
        .env("KENNEL_MODEL", "test-model"));

    mock.assert();
    assert_eq!(output.status.code(), Some(2), "exit: {}", output.status);
    assert!(output.stdout.is_empty(), "stdout: {:?}", stdout(&output));

    let stderr = stderr(&output);
    assert_eq!(stderr.lines().count(), 1, "stderr: {stderr:?}");
    assert!(
        stderr.starts_with("error: cannot read no-such-schema.json"),
        "stderr: {stderr:?}"
    );
}

/// A file that is not a JSON Schema is also rejected before any request.
#[test]
fn output_with_an_invalid_schema_exits_2_and_makes_no_request() {
    let dir = workspace();
    std::fs::write(dir.path().join("bad.schema.json"), r#"{"type":"nonsense"}"#)
        .expect("the invalid schema is written");
    let mut server = Server::new();
    let mock = server.mock("POST", "/chat/completions").expect(0).create();

    let output = run(kennel(&dir)
        .arg(PROMPT)
        .args(["--output", "bad.schema.json"])
        .env("KENNEL_BASE_URL", server.url())
        .env("KENNEL_API_KEY", "test")
        .env("KENNEL_MODEL", "test-model"));

    mock.assert();
    assert_eq!(output.status.code(), Some(2), "exit: {}", output.status);
    assert!(output.stdout.is_empty(), "stdout: {:?}", stdout(&output));

    let stderr = stderr(&output);
    assert_eq!(stderr.lines().count(), 1, "stderr: {stderr:?}");
    assert!(
        stderr.starts_with("error: invalid schema bad.schema.json"),
        "stderr: {stderr:?}"
    );
}

#[test]
fn output_without_a_value_is_a_usage_error() {
    let dir = workspace();
    let mut server = Server::new();
    let mock = server.mock("POST", "/chat/completions").expect(0).create();

    let output = run(kennel(&dir)
        .args([PROMPT, "--output"])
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

/// The absolute path of the recorded replay fixture, so the child process finds
/// it whatever its working directory.
fn multi_step_fixture_path() -> String {
    concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/multi_step.json"
    )
    .to_owned()
}

/// T-v03-07's golden run. The fixture holds three raw provider responses, so the
/// loop asks for a calculator call, then a second one, then a text answer. The
/// real calculator computes both results; the fixture only supplies what the
/// model said. No key and no server are involved, and two runs are byte-equal.
#[test]
fn replay_multi_step_matches_the_golden_trace_and_is_deterministic() {
    let dir = workspace();
    let fixture = multi_step_fixture_path();
    let prompt = "What is 6 times 7, then add the number of days in a week?";

    let first = run(kennel(&dir)
        .arg(prompt)
        .args(["--replay", fixture.as_str()])
        .arg("--trace"));

    assert!(first.status.success(), "exit: {}", first.status);
    assert_eq!(
        stderr(&first),
        include_str!("fixtures/trace/multi_step.golden")
    );
    assert_eq!(
        stdout(&first),
        concat!(
            "answer: 49\n",
            "tokens: prompt=360 completion=50 total=410\n",
            "status=ok steps=3\n",
        )
    );

    let second = run(kennel(&dir)
        .arg(prompt)
        .args(["--replay", fixture.as_str()])
        .arg("--trace"));

    assert!(second.status.success(), "exit: {}", second.status);
    assert_eq!(
        stdout(&second),
        stdout(&first),
        "a repeated replay changed stdout"
    );
    assert_eq!(
        stderr(&second),
        stderr(&first),
        "a repeated replay changed stderr"
    );
}

/// A fixture that cannot be read is a usage error raised before the run: one
/// `error:` line, no answer, no request. The child gets no provider settings at
/// all, which proves replay needs no key.
#[test]
fn replay_with_a_missing_fixture_exits_2_and_makes_no_request() {
    let dir = workspace();
    let mut server = Server::new();
    let mock = server.mock("POST", "/chat/completions").expect(0).create();

    let output = run(kennel(&dir)
        .arg(PROMPT)
        .args(["--replay", "no-such-fixture.json"])
        .arg("--trace"));

    mock.assert();
    assert_eq!(output.status.code(), Some(2), "exit: {}", output.status);
    assert!(output.stdout.is_empty(), "stdout: {:?}", stdout(&output));

    let stderr = stderr(&output);
    assert_eq!(stderr.lines().count(), 1, "stderr: {stderr:?}");
    assert_eq!(
        stderr
            .lines()
            .next()
            .map(|line| line.starts_with("error: cannot read")),
        Some(true),
        "stderr: {stderr:?}"
    );
}
