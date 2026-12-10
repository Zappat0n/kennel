//! T-v03-04: the `Agent` loop driven directly, with a scripted provider.
//!
//! Every test talks to a mockito server, so the whole file runs offline with no
//! key. The recorded callback events are the only observable side channel; the
//! stdout/stderr shape is asserted by the last test, which spawns the binary and
//! proves the CLI output did not change when the loop moved.

use std::cell::Cell;
use std::process::{Command, Output};
use std::rc::Rc;

use kennel::agent::{Agent, AgentEvent, AgentOutcome};
use kennel::config::{Config, ENV_API_KEY, Source};
use kennel::context::{Author, ContentItem, ExecutionContext, MessageRole, ToolStatus};
use kennel::llm::LlmClient;
use kennel::registry::ToolRegistry;
use kennel::tool::{Tool, ToolError};
use mockito::{Matcher, Server};
use serde_json::{Value, json};
use tempfile::TempDir;

const PROMPT: &str = "What is 6 * 7?";
const TOOL_ARGUMENTS: &str = r#"{"expression":"1234*5678"}"#;
const ERROR_401: &str = include_str!("fixtures/openai/error_401.json");

const CHAT_TEXT: &str = r#"{"model":"m","choices":[{"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":2}}"#;
/// A turn with text *and* a call, so one agent event carries both items.
const CHAT_TEXT_AND_CALL: &str = r#"{"model":"m","choices":[{"message":{"role":"assistant","content":"Let me compute.","tool_calls":[{"id":"call_1","type":"function","function":{"name":"calculator","arguments":"{\"expression\":\"6*7\"}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":200,"completion_tokens":10}}"#;
const CHAT_ANSWER: &str = r#"{"model":"m","choices":[{"message":{"role":"assistant","content":"42"},"finish_reason":"stop"}],"usage":{"prompt_tokens":14,"completion_tokens":21}}"#;

const CHAT_TOOL_CALL: &str = r#"{"model":"m","choices":[{"message":{"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"calculator","arguments":"{\"expression\":\"1234*5678\"}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":200,"completion_tokens":10}}"#;
const CHAT_TOOL_ANSWER: &str = r#"{"model":"m","choices":[{"message":{"role":"assistant","content":"7006652"},"finish_reason":"stop"}],"usage":{"prompt_tokens":14,"completion_tokens":21}}"#;

fn config(base_url: String) -> Config {
    Config {
        base_url,
        model: "test-model".to_owned(),
        api_key: "test".to_owned(),
        api_key_source: Source::Env(ENV_API_KEY),
    }
}

fn client(server: &Server) -> LlmClient {
    LlmClient::new(&config(server.url())).expect("client")
}

fn agent(registry: ToolRegistry, max_steps: u32) -> Agent {
    Agent::new("agent", Vec::new(), "test-model", registry, max_steps)
}

/// One step's request message list, as the test expects it. `tools` is ignored
/// by the partial matcher, so a stub registry and the built-ins both work.
fn step_mock(server: &mut Server, messages: Value, body: &str) -> mockito::Mock {
    server
        .mock("POST", "/chat/completions")
        .match_header("authorization", "Bearer test")
        .match_body(Matcher::PartialJson(json!({
            "model": "test-model",
            "messages": messages,
        })))
        .expect(1)
        .with_status(200)
        .with_body(body)
        .create()
}

/// The callback's borrowed views, copied so the test can inspect them after the
/// run returned.
#[derive(Debug, PartialEq, Eq)]
enum Recorded {
    Started(String),
    Request(String, usize),
    Response(u32, u32, Option<String>),
    Tool(String, String, String),
    Finished(String),
}

fn recorder(events: &mut Vec<Recorded>) -> impl FnMut(AgentEvent<'_>) + '_ {
    move |event| match event {
        AgentEvent::RunStarted { input } => events.push(Recorded::Started(input.to_owned())),
        AgentEvent::ProviderRequest { model, messages } => {
            events.push(Recorded::Request(model.to_owned(), messages));
        }
        AgentEvent::ProviderResponse { usage, finish } => events.push(Recorded::Response(
            usage.prompt_tokens,
            usage.completion_tokens,
            finish.map(str::to_owned),
        )),
        AgentEvent::ToolFinished {
            name,
            args,
            observation,
        } => events.push(Recorded::Tool(
            name.to_owned(),
            args.to_owned(),
            observation.to_owned(),
        )),
        AgentEvent::RunFinished { status } => events.push(Recorded::Finished(status.to_owned())),
    }
}

fn requests(events: &[Recorded]) -> usize {
    events
        .iter()
        .filter(|event| matches!(event, Recorded::Request(..)))
        .count()
}

/// Runs the loop with a recorder and returns both. The scope ends the callback's
/// borrow of `events` before the test inspects it.
fn drive(agent: &Agent, client: &LlmClient, prompt: &str) -> (AgentOutcome, Vec<Recorded>) {
    let mut events = Vec::new();
    let outcome = {
        let mut on_event = recorder(&mut events);
        agent.run(client, prompt, &mut on_event)
    };

    (outcome, events)
}

fn assistant_message(content: &str) -> ContentItem {
    ContentItem::Message {
        role: MessageRole::Assistant,
        content: content.to_owned(),
    }
}

/// The task's first mock: a text-only answer. One provider call, one response
/// event, one step, the text as the output and the usage summed.
#[test]
fn a_text_answer_run_stops_after_one_step() {
    let mut server = Server::new();
    let mock = step_mock(
        &mut server,
        json!([{"role": "user", "content": PROMPT}]),
        CHAT_TEXT,
    );
    let client = client(&server);
    let agent = agent(ToolRegistry::new(), 8);

    let (outcome, events) = drive(&agent, &client, PROMPT);

    mock.assert();
    assert_eq!(outcome.output.as_deref(), Some("ok"));
    assert_eq!(outcome.error, None);
    assert!(!outcome.stopped_at_cap);
    assert_eq!(outcome.usage.prompt_tokens, 5);
    assert_eq!(outcome.usage.completion_tokens, 2);
    assert_eq!(outcome.context.current_step(), 1);

    let log = outcome.context.events();
    assert_eq!(log.len(), 2);
    assert_eq!(log[0].author, Author::User);
    assert_eq!(
        log[0].content,
        vec![ContentItem::Message {
            role: MessageRole::User,
            content: PROMPT.to_owned(),
        }]
    );
    assert_eq!(log[1].author, Author::Agent);
    assert_eq!(log[1].content, vec![assistant_message("ok")]);

    assert_eq!(
        events,
        vec![
            Recorded::Started(PROMPT.to_owned()),
            Recorded::Request("test-model".to_owned(), 1),
            Recorded::Response(5, 2, Some("stop".to_owned())),
            Recorded::Finished("ok".to_owned()),
        ]
    );
}

/// The task's second mock: a tool call then an answer. The log is
/// `[user, agent(Message+ToolCall), agent(ToolResult), agent(Message)]`, two
/// requests went out, and the one tool event carries the displayed call.
#[test]
fn a_tool_call_then_an_answer_is_two_steps() {
    let mut server = Server::new();
    let first = step_mock(
        &mut server,
        json!([{"role": "user", "content": PROMPT}]),
        CHAT_TEXT_AND_CALL,
    );
    let second = step_mock(
        &mut server,
        json!([
            {"role": "user", "content": PROMPT},
            {
                "role": "assistant",
                "content": "Let me compute.",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "calculator", "arguments": r#"{"expression":"6*7"}"#},
                }],
            },
            {"role": "tool", "content": "42", "tool_call_id": "call_1"},
        ]),
        CHAT_ANSWER,
    );
    let client = client(&server);
    let agent = agent(kennel::tools::registry(), 8);

    let (outcome, events) = drive(&agent, &client, PROMPT);

    first.assert();
    second.assert();
    assert_eq!(outcome.output.as_deref(), Some("42"));
    assert_eq!(outcome.error, None);
    assert!(!outcome.stopped_at_cap);
    assert_eq!(outcome.usage.prompt_tokens, 214);
    assert_eq!(outcome.usage.completion_tokens, 31);
    assert_eq!(outcome.context.current_step(), 2);
    assert_eq!(requests(&events), 2);

    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, Recorded::Tool(..)))
            .collect::<Vec<_>>(),
        vec![&Recorded::Tool(
            "calculator".to_owned(),
            r#"{"expression":"6*7"}"#.to_owned(),
            "42".to_owned(),
        )]
    );
    assert_eq!(events.last(), Some(&Recorded::Finished("ok".to_owned())));

    let log = outcome.context.events();
    assert_eq!(log.len(), 4);
    assert_eq!(log[0].author, Author::User);
    assert_eq!(
        log[1].content,
        vec![
            assistant_message("Let me compute."),
            ContentItem::ToolCall {
                tool_call_id: "call_1".to_owned(),
                name: "calculator".to_owned(),
                arguments: json!({"expression": "6*7"}),
            },
        ]
    );
    assert_eq!(
        log[2].content,
        vec![ContentItem::ToolResult {
            tool_call_id: "call_1".to_owned(),
            name: "calculator".to_owned(),
            status: ToolStatus::Success,
            content: vec!["42".to_owned()],
        }]
    );
    assert_eq!(log[3].content, vec![assistant_message("42")]);
}

/// The task's cap mock: a provider that always asks for a tool stops after
/// `max_steps` requests instead of looping forever, with no output.
#[test]
fn the_step_cap_stops_an_endless_tool_loop() {
    let mut server = Server::new();
    let mock = server
        .mock("POST", "/chat/completions")
        .expect(2)
        .with_status(200)
        .with_body(CHAT_TOOL_CALL)
        .create();
    let client = client(&server);
    let agent = agent(kennel::tools::registry(), 2);

    let (outcome, events) = drive(&agent, &client, PROMPT);

    mock.assert();
    assert_eq!(outcome.output, None);
    assert_eq!(outcome.error, None);
    assert!(outcome.stopped_at_cap);
    assert_eq!(requests(&events), 2);
    assert_eq!(outcome.context.current_step(), 2);
    // The run's last event is the failed outcome, matching the pre-Agent CLI.
    assert_eq!(
        events.last(),
        Some(&Recorded::Finished("failed".to_owned()))
    );
}

/// A tool that records whether it was called, so "the tool never ran" is a fact
/// rather than an inference from the observation text.
struct Probe {
    called: Rc<Cell<bool>>,
}

impl Tool for Probe {
    fn name(&self) -> &str {
        "probe"
    }

    fn description(&self) -> &str {
        "Record that it was called"
    }

    fn definition(&self) -> Value {
        json!({
            "type": "function",
            "function": {
                "name": self.name(),
                "description": self.description(),
                "parameters": {"type": "object", "properties": {}},
            },
        })
    }

    fn run(&self, _context: &ExecutionContext, _args: &Value) -> Result<String, ToolError> {
        self.called.set(true);

        Ok("ran".to_owned())
    }
}

/// The task's invalid-arguments mock: a preserved string is never handed to the
/// tool; the result is an error observation and the run continues to step 2.
#[test]
fn invalid_arguments_never_run_the_tool_and_the_run_continues() {
    const RAW: &str = "{not json";
    let detail = serde_json::from_str::<Value>(RAW)
        .expect_err("the fixture raw must not parse")
        .to_string();
    let observation = format!("invalid arguments: {detail}");

    let called = Rc::new(Cell::new(false));
    let mut registry = ToolRegistry::new();
    registry
        .register(Box::new(Probe {
            called: Rc::clone(&called),
        }))
        .expect("the probe registers");

    let invalid_call = r#"{"model":"m","choices":[{"message":{"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"probe","arguments":"{not json"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":100,"completion_tokens":5}}"#;
    let retry = r#"{"model":"m","choices":[{"message":{"role":"assistant","content":"The arguments were not JSON."},"finish_reason":"stop"}],"usage":{"prompt_tokens":30,"completion_tokens":7}}"#;

    let mut server = Server::new();
    let first = step_mock(
        &mut server,
        json!([{"role": "user", "content": PROMPT}]),
        invalid_call,
    );
    let second = step_mock(
        &mut server,
        json!([
            {"role": "user", "content": PROMPT},
            {
                "role": "assistant",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "probe", "arguments": RAW},
                }],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": observation},
        ]),
        retry,
    );
    let client = client(&server);
    let agent = agent(registry, 8);

    let (outcome, events) = drive(&agent, &client, PROMPT);

    first.assert();
    second.assert();
    assert!(!called.get(), "the tool ran on unparseable arguments");
    assert_eq!(
        outcome.output.as_deref(),
        Some("The arguments were not JSON.")
    );
    assert_eq!(outcome.context.current_step(), 2);

    let log = outcome.context.events();
    assert_eq!(
        log[1].content,
        vec![ContentItem::ToolCall {
            tool_call_id: "call_1".to_owned(),
            name: "probe".to_owned(),
            arguments: Value::String(RAW.to_owned()),
        }]
    );
    assert_eq!(
        log[2].content,
        vec![ContentItem::ToolResult {
            tool_call_id: "call_1".to_owned(),
            name: "probe".to_owned(),
            status: ToolStatus::Error,
            content: vec![observation.clone()],
        }]
    );

    // The event is display text: the CLI printed `-> error: <observation>`.
    assert_eq!(
        events
            .iter()
            .find(|event| matches!(event, Recorded::Tool(..)))
            .expect("one tool event"),
        &Recorded::Tool(
            "probe".to_owned(),
            RAW.to_owned(),
            format!("error: {observation}"),
        )
    );
}

/// The task's provider-error mock: a 401 sets `error`, leaves no output and does
/// not panic. The failed outcome is reported before the caller handles the error.
#[test]
fn a_provider_error_returns_an_error_and_no_output() {
    let mut server = Server::new();
    let mock = server
        .mock("POST", "/chat/completions")
        .with_status(401)
        .with_body(ERROR_401)
        .create();
    let client = client(&server);
    let agent = agent(ToolRegistry::new(), 8);

    let (outcome, events) = drive(&agent, &client, PROMPT);

    mock.assert();
    let error = outcome.error.expect("the 401 is an error value");
    assert!(
        error.to_string().starts_with("authentication failed"),
        "error: {error}"
    );
    assert_eq!(outcome.output, None);
    assert!(!outcome.stopped_at_cap);
    // Only the user's input reached the log.
    assert_eq!(outcome.context.events().len(), 1);
    // A failed call has no response to report, so the trace gains no
    // `provider.response` line the pre-Agent loop did not print.
    assert!(
        !events
            .iter()
            .any(|event| matches!(event, Recorded::Response(..))),
        "a failed call emitted a response event: {events:?}"
    );
    assert_eq!(
        events.last(),
        Some(&Recorded::Finished("failed".to_owned()))
    );
}

fn workspace() -> TempDir {
    tempfile::tempdir().expect("failed to create a temp directory")
}

fn stdout(output: &Output) -> String {
    String::from_utf8(output.stdout.clone()).expect("stdout is not UTF-8")
}

fn stderr(output: &Output) -> String {
    String::from_utf8(output.stderr.clone()).expect("stderr is not UTF-8")
}

/// The exact body `kennel ask` sends with a given message list, with `tools`
/// taken from the live registry so the assertion cannot drift from the binary.
fn request_body(messages: Value) -> Value {
    json!({
        "model": "test-model",
        "messages": messages,
        "tools": kennel::tools::registry().definitions(),
    })
}

/// The CLI half of the task: the loop moved, the output did not. A two-step run
/// still prints the `[tool]` line on stderr and the answer plus `tokens:` on
/// stdout, byte for byte.
#[test]
fn the_cli_output_shape_is_unchanged_on_a_two_step_run() {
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

    let output = Command::new(env!("CARGO_BIN_EXE_kennel"))
        .arg("ask")
        .arg(PROMPT)
        .current_dir(dir.path())
        .env_remove("KENNEL_API_KEY")
        .env_remove("KENNEL_BASE_URL")
        .env_remove("KENNEL_MODEL")
        .env("KENNEL_BASE_URL", server.url())
        .env("KENNEL_API_KEY", "test")
        .env("KENNEL_MODEL", "test-model")
        .output()
        .expect("failed to run the kennel binary");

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
