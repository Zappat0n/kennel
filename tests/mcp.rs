//! End-to-end checks of `kennel mcp list` and `kennel ask --mcp`.
//!
//! Every server is the in-repo stub at `tests/fixtures/mcp/stub.py`: no `npx`,
//! no real network, no key. The provider is a mockito server, so the whole
//! round trip — namespaced definitions, a call, the observation — is offline.
//!
//! The stub is reached by absolute path because each child runs in a temp
//! directory, which also guarantees the repository's `.env` is not read.

use std::process::{Command, Output};
use std::time::{Duration, Instant};

use mockito::{Matcher, Server};
use serde_json::{Value, json};
use tempfile::TempDir;

const PROMPT: &str = "Add 2 and 3 with the add tool.";
const TOOL_ARGUMENTS: &str = r#"{"a":2,"b":3}"#;
const CHAT_TOOL_CALL: &str = r#"{"model":"m","choices":[{"message":{"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"mcp:stub:add","arguments":"{\"a\":2,\"b\":3}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":200,"completion_tokens":10,"total_tokens":210}}"#;
const CHAT_ANSWER: &str = r#"{"model":"m","choices":[{"message":{"role":"assistant","content":"5"},"finish_reason":"stop"}],"usage":{"prompt_tokens":14,"completion_tokens":21,"total_tokens":35}}"#;

fn workspace() -> TempDir {
    tempfile::tempdir().expect("failed to create a temp directory")
}

/// `python3 <absolute stub path>`, quoted because the manifest directory may
/// contain spaces.
fn stub() -> String {
    format!(
        "python3 \"{}/tests/fixtures/mcp/stub.py\"",
        env!("CARGO_MANIFEST_DIR")
    )
}

fn kennel(dir: &TempDir) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_kennel"));
    command
        .current_dir(dir.path())
        .env_remove("KENNEL_API_KEY")
        .env_remove("KENNEL_BASE_URL")
        .env_remove("KENNEL_MODEL")
        .env_remove("KENNEL_MCP_TIMEOUT_MS")
        .env_remove("KENNEL_MCP_PID_FILE")
        .env_remove("KENNEL_MCP_STUB_DELAY_MS")
        .env_remove("KENNEL_MCP_STUB_EXIT_AFTER_LIST");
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

/// The run's tool definitions in registry order — name order, so the built-ins
/// and the server's tools interleave alphabetically (`list_files` sorts before
/// `mcp:stub:add`, `read_file` after it). The parameters are the stub's
/// `inputSchema` verbatim, including `x-kennel-passthrough`, which no `schemars`
/// derive emits.
fn expected_tools() -> Value {
    let mut tools = kennel::tools::registry().definitions();

    tools.push(json!({
        "type": "function",
        "function": {
            "name": "mcp:stub:add",
            "description": "Add two numbers",
            "parameters": {
                "type": "object",
                "x-kennel-passthrough": {"kept": true},
                "properties": {
                    "a": {"type": "integer"},
                    "b": {"type": "integer"},
                },
                "required": ["a", "b"],
            },
        },
    }));
    tools.push(json!({
        "type": "function",
        "function": {
            "name": "mcp:stub:echo",
            "description": "Echo the input",
            "parameters": {
                "type": "object",
                "x-kennel-passthrough": {"kept": true},
                "properties": {
                    "message": {"type": "string", "maxLength": 100},
                },
                "required": ["message"],
            },
        },
    }));

    tools.sort_by(|left, right| {
        let name = |definition: &Value| {
            definition["function"]["name"]
                .as_str()
                .unwrap_or_default()
                .to_owned()
        };

        name(left).cmp(&name(right))
    });

    Value::Array(tools)
}

fn request_body(messages: Value) -> Value {
    json!({
        "model": "test-model",
        "messages": messages,
        "tools": expected_tools(),
    })
}

#[test]
fn list_prints_the_namespaced_tools_aligned_and_sorted() {
    let dir = workspace();

    let output = run(kennel(&dir).args(["mcp", "list", "--command", &stub()]));

    assert!(output.status.success(), "exit: {}", output.status);
    assert_eq!(
        stdout(&output),
        "mcp:stub:add   Add two numbers\nmcp:stub:echo  Echo the input\n"
    );
    assert_eq!(stderr(&output), "");
}

#[test]
fn a_run_calls_the_namespaced_tool_with_the_server_schema() {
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
                "function": {"name": "mcp:stub:add", "arguments": TOOL_ARGUMENTS},
            }],
        },
        {"role": "tool", "content": "5", "tool_call_id": "call_1"},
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
        .with_body(CHAT_ANSWER)
        .create();

    let output = run(kennel(&dir)
        .args(["ask", "--mcp", &stub(), PROMPT])
        .env("KENNEL_BASE_URL", server.url())
        .env("KENNEL_API_KEY", "test")
        .env("KENNEL_MODEL", "test-model"));

    first_mock.assert();
    second_mock.assert();
    assert!(output.status.success(), "exit: {}", output.status);
    assert_eq!(
        stdout(&output),
        "answer: 5\ntokens: prompt=214 completion=31 total=245\nstatus=ok steps=2\n"
    );
    assert_eq!(
        stderr(&output),
        format!("[tool] mcp:stub:add {TOOL_ARGUMENTS} -> 5\n")
    );
}

#[test]
fn an_explicit_name_replaces_the_derived_one() {
    let dir = workspace();

    let output = run(kennel(&dir).args(["mcp", "list", "--command", &stub(), "--name", "custom"]));

    assert!(output.status.success(), "exit: {}", output.status);
    assert_eq!(
        stdout(&output),
        "mcp:custom:add   Add two numbers\nmcp:custom:echo  Echo the input\n"
    );
}

#[test]
fn a_dead_command_is_one_error_line_and_exit_1() {
    let dir = workspace();

    let output = run(kennel(&dir).args(["mcp", "list", "--command", "true"]));

    assert_eq!(output.status.code(), Some(1), "exit: {}", output.status);
    assert!(output.stdout.is_empty(), "stdout: {:?}", stdout(&output));

    let stderr = stderr(&output);
    assert_eq!(stderr.lines().count(), 1, "stderr: {stderr:?}");
    assert_eq!(stderr, "error: server exited\n");
    assert!(!stderr.contains("panicked"), "stderr: {stderr:?}");
}

#[test]
fn the_child_is_reaped_when_the_command_returns() {
    let dir = workspace();
    let pid_file = dir.path().join("stub.pid");
    let command = format!("KENNEL_MCP_PID_FILE={} {}", pid_file.display(), stub());

    let output = run(kennel(&dir).args(["mcp", "list", "--command", &command]));

    assert!(output.status.success(), "exit: {}", output.status);

    let pid = std::fs::read_to_string(&pid_file)
        .expect("the stub did not write its PID")
        .trim()
        .to_owned();
    assert!(!pid.is_empty(), "the PID file is empty");

    // `kill -0` sends no signal and succeeds exactly when the process exists.
    // Its own "No such process" line is noise here, so it is discarded.
    let status = Command::new("kill")
        .arg("-0")
        .arg(&pid)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .expect("failed to run kill");
    assert!(
        !status.success(),
        "the MCP server (pid {pid}) was still running after the command returned"
    );
}

#[test]
fn a_slow_server_is_a_typed_timeout_and_does_not_hang() {
    let dir = workspace();
    let command = format!("KENNEL_MCP_STUB_DELAY_MS=5000 {}", stub());

    let started = Instant::now();
    let output = run(kennel(&dir)
        .args(["mcp", "list", "--command", &command])
        .env("KENNEL_MCP_TIMEOUT_MS", "500"));
    let elapsed = started.elapsed();

    assert_eq!(output.status.code(), Some(1), "exit: {}", output.status);
    assert_eq!(stderr(&output), "error: server timed out\n");
    assert!(
        elapsed < Duration::from_secs(3),
        "the command took {elapsed:?}, so the timeout did not fire"
    );
}

#[test]
fn a_server_that_dies_mid_run_is_an_observation_not_a_crash() {
    let dir = workspace();
    let mut server = Server::new();
    let command = format!("KENNEL_MCP_STUB_EXIT_AFTER_LIST=1 {}", stub());

    let first = request_body(json!([{"role": "user", "content": PROMPT}]));
    let second = request_body(json!([
        {"role": "user", "content": PROMPT},
        {
            "role": "assistant",
            "tool_calls": [{
                "id": "call_1",
                "type": "function",
                "function": {"name": "mcp:stub:add", "arguments": TOOL_ARGUMENTS},
            }],
        },
        {
            "role": "tool",
            "content": "error: server exited",
            "tool_call_id": "call_1",
        },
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
        .with_body(CHAT_ANSWER)
        .create();

    let output = run(kennel(&dir)
        .args(["ask", "--mcp", &command, PROMPT])
        .env("KENNEL_BASE_URL", server.url())
        .env("KENNEL_API_KEY", "test")
        .env("KENNEL_MODEL", "test-model"));

    first_mock.assert();
    second_mock.assert();
    assert!(output.status.success(), "exit: {}", output.status);
    assert_eq!(
        stdout(&output),
        "answer: 5\ntokens: prompt=214 completion=31 total=245\nstatus=ok steps=2\n"
    );

    let stderr = stderr(&output);
    assert!(
        stderr.contains("-> error: server exited"),
        "stderr: {stderr:?}"
    );
    assert!(!stderr.contains("panicked"), "stderr: {stderr:?}");
}

#[test]
fn the_derived_name_is_the_command_basename() {
    assert_eq!(
        kennel::mcp::derive_name("npx -y @modelcontextprotocol/server-everything"),
        "everything"
    );
    assert_eq!(
        kennel::mcp::derive_name("python3 tests/fixtures/mcp/stub.py"),
        "stub"
    );
    assert_eq!(kennel::mcp::derive_name("server-files.js"), "files");
    assert_eq!(kennel::mcp::derive_name("node build/index.mjs"), "index");
}
