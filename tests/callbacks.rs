//! T-v04-06: the loop's tool callbacks and the CLI's approval prompt.
//!
//! The loop half is driven by a scripted provider, so no server and no key are
//! involved. The CLI half runs recorded replays: the prompt, the denial it
//! produces and the truncation the model sees are asserted on the real binary's
//! output, and the `unzip_file` gate is proven by the directory that is or is not
//! created.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Output, Stdio};
use std::rc::Rc;

use kennel::agent::{Agent, AgentEvent, AgentOutcome, RunStatus};
use kennel::callbacks::{
    MAX_TOOL_RESULT_BYTES, TRUNCATION_MARKER, ToolCall, ToolCallbacks, ToolDecision,
    truncate_result,
};
use kennel::context::{ContentItem, ExecutionContext, MessageRole, ToolStatus};
use kennel::llm::{Chat, ChatRequest, LlmResponse, Usage};
use kennel::registry::ToolRegistry;
use kennel::tool::{Tool, ToolError};
use serde_json::{Value, json};

/// A provider whose answers are handed to it up front: one response per call, in
/// order. Every request is kept so a test can read what the model was sent.
struct ScriptedChat {
    responses: RefCell<VecDeque<LlmResponse>>,
    requests: RefCell<Vec<ChatRequest>>,
}

impl ScriptedChat {
    fn new(responses: Vec<LlmResponse>) -> Self {
        ScriptedChat {
            responses: RefCell::new(responses.into()),
            requests: RefCell::new(Vec::new()),
        }
    }

    fn requests(&self) -> Vec<ChatRequest> {
        self.requests.borrow().clone()
    }
}

impl Chat for ScriptedChat {
    fn complete(&self, request: &ChatRequest) -> LlmResponse {
        self.requests.borrow_mut().push(request.clone());

        self.responses
            .borrow_mut()
            .pop_front()
            .expect("the script holds a response for every call")
    }
}

fn turn(content: Vec<ContentItem>, prompt_tokens: u32, completion_tokens: u32) -> LlmResponse {
    LlmResponse {
        content,
        usage: Usage {
            prompt_tokens,
            completion_tokens,
        },
        finish_reason: Some("stop".to_owned()),
        error: None,
    }
}

fn text(content: &str) -> LlmResponse {
    turn(
        vec![ContentItem::Message {
            role: MessageRole::Assistant,
            content: content.to_owned(),
        }],
        10,
        2,
    )
}

fn call(name: &str, arguments: Value) -> LlmResponse {
    turn(
        vec![ContentItem::ToolCall {
            tool_call_id: "call_1".to_owned(),
            name: name.to_owned(),
            arguments,
        }],
        20,
        4,
    )
}

fn definition(name: &str, description: &str) -> Value {
    json!({
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": {}},
        },
    })
}

/// A tool that records its own execution, so "the tool never ran" is a fact in
/// the log rather than an inference from the observation text.
struct Probe {
    log: Rc<RefCell<Vec<String>>>,
}

impl Tool for Probe {
    fn name(&self) -> &str {
        "probe"
    }

    fn description(&self) -> &str {
        "Record that it ran"
    }

    fn definition(&self) -> Value {
        definition(self.name(), self.description())
    }

    fn run(&self, _context: &ExecutionContext, _args: &Value) -> Result<String, ToolError> {
        self.log.borrow_mut().push("run:probe".to_owned());

        Ok("ran".to_owned())
    }
}

/// Both hooks, in the same shared log as the probe: the order of `before`, the
/// tool's own line and `after` is what the callback contract is.
struct Recorder {
    log: Rc<RefCell<Vec<String>>>,
    decision: ToolDecision,
}

impl ToolCallbacks for Recorder {
    fn before_tool(&self, call: ToolCall<'_>) -> ToolDecision {
        self.log.borrow_mut().push(format!("before:{}", call.name));

        self.decision.clone()
    }

    fn after_tool(&self, call: ToolCall<'_>, observation: String) -> String {
        self.log
            .borrow_mut()
            .push(format!("after:{}:{observation}", call.name));

        observation
    }
}

fn single_tool_registry(tool: Box<dyn Tool>) -> ToolRegistry {
    let mut registry = ToolRegistry::new();

    registry.register(tool).expect("the tool registers once");

    registry
}

fn run(agent: &Agent, client: &ScriptedChat, prompt: &str) -> AgentOutcome {
    let mut on_event = |_event: AgentEvent<'_>| {};

    agent.run(client, prompt, &mut on_event)
}

/// The one tool result in the log, as `(status, content)`.
fn stored_result(outcome: &AgentOutcome) -> (ToolStatus, Vec<String>) {
    outcome
        .context
        .events()
        .iter()
        .flat_map(|event| event.content.iter())
        .find_map(|item| match item {
            ContentItem::ToolResult {
                status, content, ..
            } => Some((*status, content.clone())),
            _ => None,
        })
        .expect("the run logged a tool result")
}

/// The callbacks bracket an allowed call: `before`, then the tool, then `after`,
/// and the run continues to its final answer.
#[test]
fn an_allowed_call_runs_between_before_and_after() {
    let log = Rc::new(RefCell::new(Vec::new()));
    let registry = single_tool_registry(Box::new(Probe {
        log: Rc::clone(&log),
    }));
    let agent = Agent::new("agent", Vec::new(), "test-model", registry, 8).with_callbacks(
        Box::new(Recorder {
            log: Rc::clone(&log),
            decision: ToolDecision::Run,
        }),
    );
    let client = ScriptedChat::new(vec![call("probe", json!({"x": 1})), text("done")]);

    let outcome = run(&agent, &client, "go");

    assert_eq!(outcome.status, RunStatus::Ok);
    assert_eq!(outcome.output.as_deref(), Some("done"));
    assert_eq!(
        *log.borrow(),
        ["before:probe", "run:probe", "after:probe:ran"]
    );
    assert_eq!(
        stored_result(&outcome),
        (ToolStatus::Success, vec!["ran".to_owned()])
    );
    assert_eq!(client.requests().len(), 2);
}

/// A denial is an early exit: the tool never runs, `after_tool` still applies
/// once, and the denial text is the result the model reads next.
#[test]
fn a_denied_call_never_runs_and_the_run_continues() {
    let log = Rc::new(RefCell::new(Vec::new()));
    let registry = single_tool_registry(Box::new(Probe {
        log: Rc::clone(&log),
    }));
    let agent = Agent::new("agent", Vec::new(), "test-model", registry, 8).with_callbacks(
        Box::new(Recorder {
            log: Rc::clone(&log),
            decision: ToolDecision::Deny("denied by operator".to_owned()),
        }),
    );
    let client = ScriptedChat::new(vec![call("probe", json!({"x": 1})), text("done")]);

    let outcome = run(&agent, &client, "go");

    assert_eq!(
        *log.borrow(),
        ["before:probe", "after:probe:denied by operator"],
        "the denied tool ran"
    );
    assert_eq!(
        stored_result(&outcome),
        (ToolStatus::Error, vec!["denied by operator".to_owned()])
    );
    // A refusal does not end the run: the model's next turn is the answer.
    assert_eq!(outcome.status, RunStatus::Ok);
    assert_eq!(outcome.output.as_deref(), Some("done"));

    let requests = client.requests();

    assert_eq!(requests.len(), 2);
    assert!(
        requests[1]
            .messages
            .iter()
            .any(|message| message.role == "tool"
                && message.content.as_deref() == Some("denied by operator")),
        "the model was not told about the denial: {:?}",
        requests[1].messages
    );
}

/// The default agent caps an oversized result, and the cap is what both the log
/// and the next request carry — the model never sees the whole megabyte.
#[test]
fn the_default_agent_truncates_the_result_the_log_and_the_model_see() {
    struct Huge;

    impl Tool for Huge {
        fn name(&self) -> &str {
            "huge"
        }

        fn description(&self) -> &str {
            "Answer with one megabyte"
        }

        fn definition(&self) -> Value {
            definition(self.name(), self.description())
        }

        fn run(&self, _context: &ExecutionContext, _args: &Value) -> Result<String, ToolError> {
            Ok("x".repeat(1024 * 1024))
        }
    }

    let agent = Agent::new(
        "agent",
        Vec::new(),
        "test-model",
        single_tool_registry(Box::new(Huge)),
        8,
    );
    let client = ScriptedChat::new(vec![call("huge", json!({})), text("ok")]);
    let expected = truncate_result("x".repeat(1024 * 1024));

    let outcome = run(&agent, &client, "go");

    assert_eq!(
        stored_result(&outcome),
        (ToolStatus::Success, vec![expected.clone()])
    );
    assert!(expected.len() < 1024 * 1024);
    assert!(expected.len() <= MAX_TOOL_RESULT_BYTES);
    assert!(expected.ends_with(TRUNCATION_MARKER));

    let requests = client.requests();

    assert_eq!(requests.len(), 2);
    assert_eq!(
        requests[1]
            .messages
            .iter()
            .find(|message| message.role == "tool")
            .and_then(|message| message.content.as_deref()),
        Some(expected.as_str()),
        "the truncated text did not reach the model"
    );
}

fn fixture(name: &str) -> String {
    format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))
}

fn stdout(output: &Output) -> String {
    String::from_utf8(output.stdout.clone()).expect("stdout is not UTF-8")
}

fn stderr(output: &Output) -> String {
    String::from_utf8(output.stderr.clone()).expect("stderr is not UTF-8")
}

/// Runs the binary in `dir` with `input` on stdin, in a tree with no provider
/// settings, so the repository's `.env` cannot reach it.
fn kennel(dir: &Path, args: &[&str], input: &str, file_root: Option<&Path>) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_kennel"));

    command.current_dir(dir).args(args);

    for name in [
        "KENNEL_API_KEY",
        "KENNEL_BASE_URL",
        "KENNEL_MODEL",
        "KENNEL_EMBEDDING_MODEL",
        "KENNEL_FILE_ROOT",
        "KENNEL_MCP_TIMEOUT_MS",
        "KENNEL_STATE_DIR",
    ] {
        command.env_remove(name);
    }

    if let Some(root) = file_root {
        command.env("KENNEL_FILE_ROOT", root);
    }

    let mut child = command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to run the kennel binary");

    {
        let mut stdin = child.stdin.take().expect("stdin is piped");

        // A usage error exits before it reads, so a broken pipe here is the
        // expected outcome rather than a failure of what is being tested.
        let _ = stdin.write_all(input.as_bytes());
    }

    child
        .wait_with_output()
        .expect("failed to read the kennel binary's output")
}

/// The CLI proof: a listed tool prompts with its compact arguments, `n` denies it
/// without executing, and the denial is both the line the operator sees and the
/// observation the next turn is built from.
#[test]
fn the_cli_prompts_and_a_denial_is_the_observation_the_model_reads() {
    let dir = tempfile::tempdir().expect("failed to create a temp directory");
    let replay = fixture("approval.json");

    let output = kennel(
        dir.path(),
        &[
            "ask",
            "Delete notes.md",
            "--approve",
            "delete_file",
            "--replay",
            replay.as_str(),
        ],
        "n\n",
        None,
    );

    assert!(
        output.status.success(),
        "exit: {} stderr: {:?}",
        output.status,
        stderr(&output)
    );
    assert_eq!(
        stdout(&output),
        concat!(
            "answer: The file was not deleted.\n",
            "tokens: prompt=150 completion=15 total=165\n",
            "status=ok steps=2\n",
        )
    );
    // The prompt has no trailing newline, so the tool line follows it directly.
    assert_eq!(
        stderr(&output),
        concat!(
            "approve delete_file {\"path\":\"notes.md\"}? [y/N] ",
            "[tool] delete_file {\"path\":\"notes.md\"} -> denied by operator\n",
        )
    );
}

/// A gated write tool is the side-effect proof: denied, the archive is left
/// packed; approved, the same call extracts it.
#[test]
fn a_denied_unzip_writes_nothing_and_an_approved_one_extracts() {
    let replay = fixture("approval_unzip.json");

    let denied = tempfile::tempdir().expect("failed to create a temp directory");
    copy_archive(denied.path());

    let output = kennel(
        denied.path(),
        &[
            "ask",
            "Unzip the archive",
            "--approve",
            "unzip_file",
            "--replay",
            replay.as_str(),
        ],
        "n\n",
        Some(denied.path()),
    );

    assert!(
        output.status.success(),
        "exit: {} stderr: {:?}",
        output.status,
        stderr(&output)
    );
    assert!(
        !denied.path().join("archive").exists(),
        "a denied call created the destination"
    );

    let approved = tempfile::tempdir().expect("failed to create a temp directory");
    copy_archive(approved.path());

    let output = kennel(
        approved.path(),
        &[
            "ask",
            "Unzip the archive",
            "--approve",
            "unzip_file",
            "--replay",
            replay.as_str(),
        ],
        "y\n",
        Some(approved.path()),
    );

    assert!(
        output.status.success(),
        "exit: {} stderr: {:?}",
        output.status,
        stderr(&output)
    );
    assert_eq!(
        fs::read_to_string(approved.path().join("archive/hello.txt"))
            .expect("the approved call extracted hello.txt"),
        "hello\n"
    );
}

fn copy_archive(dir: &Path) {
    fs::copy(
        format!(
            "{}/tests/fixtures/workspace/archive.zip",
            env!("CARGO_MANIFEST_DIR")
        ),
        dir.join("archive.zip"),
    )
    .expect("the fixture archive is copied into the temp directory");
}

/// A name that is not listed never prompts, even when another call in the same
/// run is gated: the gate narrows a run, it does not check every call.
#[test]
fn a_tool_outside_the_approval_list_never_prompts() {
    let dir = tempfile::tempdir().expect("failed to create a temp directory");
    let replay = fixture("approval.json");

    let output = kennel(
        dir.path(),
        &[
            "ask",
            "Delete notes.md",
            "--approve",
            "calculator",
            "--replay",
            replay.as_str(),
        ],
        "n\n",
        None,
    );

    assert!(
        output.status.success(),
        "exit: {} stderr: {:?}",
        output.status,
        stderr(&output)
    );
    assert!(
        !stderr(&output).contains("approve "),
        "an ungated call prompted: {:?}",
        stderr(&output)
    );
    assert_eq!(
        stderr(&output),
        "[tool] delete_file {\"path\":\"notes.md\"} -> deleted 'notes.md' (example tool: no file was removed)\n"
    );
}

/// An empty entry anywhere in `--approve` is a usage error: a gate that silently
/// covers nothing is worse than a refused flag. No request is made.
#[test]
fn an_empty_approve_entry_is_a_usage_error_and_makes_no_request() {
    let dir = tempfile::tempdir().expect("failed to create a temp directory");
    let replay = fixture("approval.json");

    for value in ["", "delete_file,", ",delete_file", " "] {
        let output = kennel(
            dir.path(),
            &[
                "ask",
                "Delete notes.md",
                "--approve",
                value,
                "--replay",
                replay.as_str(),
            ],
            "n\n",
            None,
        );

        assert_eq!(output.status.code(), Some(2), "value {value:?}");
        assert!(
            output.stdout.is_empty(),
            "value {value:?} stdout: {:?}",
            stdout(&output)
        );
        assert_eq!(
            stderr(&output),
            "Usage: kennel [OPTIONS]\n",
            "value {value:?}"
        );
    }
}

/// A flag with no value is the same usage error, not a gate named `--replay`.
#[test]
fn a_missing_approve_value_is_a_usage_error() {
    let dir = tempfile::tempdir().expect("failed to create a temp directory");

    let output = kennel(
        dir.path(),
        &["ask", "Delete notes.md", "--approve"],
        "n\n",
        None,
    );

    assert_eq!(output.status.code(), Some(2));
    assert!(output.stdout.is_empty(), "stdout: {:?}", stdout(&output));
    assert_eq!(stderr(&output), "Usage: kennel [OPTIONS]\n");
}
