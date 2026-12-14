//! End-to-end checks of `kennel ask --corpus`: the run-scoped `search_knowledge`
//! tool, the citations it returns and the answer it makes possible.
//!
//! One stub server serves both endpoints. `/embeddings` answers a vector that is a
//! function of the input text, so `Moon perigee` scores 1.00 against `moon.md#2` and
//! a question the corpus cannot answer is orthogonal to every chunk. The first
//! `/chat/completions` turn asks for `search_knowledge`; the turn that carries the
//! tool result answers with text. Every chat body is captured, so a test can assert
//! what the model was told — and the state file is read back, so a citation in the
//! answer is proven to name a chunk that is actually stored.
//!
//! No test needs a real key or a network: the corpus is ingested through the same
//! stub, and the children run in an isolated state directory.

use std::process::{Command, Output};
use std::sync::{Arc, Mutex};

use mockito::{Server, ServerGuard};
use serde_json::{Value, json};
use tempfile::TempDir;

/// The vectors the stub answers. `perigee` is the one term the perigee chunk and
/// the cited run's query share, so they score 1.00 together; `sourdough` is a term
/// the corpus never contains, so an unrelated question is orthogonal to every
/// chunk — below the threshold, and with no keyword term either.
fn vector_for(text: &str) -> Vec<f32> {
    if text.contains("perigee") {
        vec![1.0, 0.0, 0.0]
    } else if text.contains("sourdough") {
        vec![0.0, 0.0, 1.0]
    } else {
        vec![0.0, 1.0, 0.0]
    }
}

/// A turn that asks for `search_knowledge` with `arguments`, as raw JSON text.
fn tool_call_body(arguments: &str) -> Vec<u8> {
    json!({
        "model": "m",
        "choices": [{
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "search_knowledge", "arguments": arguments},
                }],
            },
            "finish_reason": "tool_calls",
        }],
        "usage": {"prompt_tokens": 100, "completion_tokens": 5},
    })
    .to_string()
    .into_bytes()
}

/// The turn after the tool ran: the answer, with usage 30/7.
fn answer_body(content: &str) -> Vec<u8> {
    json!({
        "model": "m",
        "choices": [{
            "message": {"role": "assistant", "content": content},
            "finish_reason": "stop",
        }],
        "usage": {"prompt_tokens": 30, "completion_tokens": 7},
    })
    .to_string()
    .into_bytes()
}

/// The stub pair, plus the request log the callers assert against.
///
/// `/chat/completions` answers a tool call on a turn whose last message is the
/// user's and the recorded answer on the turn that carries the tool result, which
/// is exactly the two-turn shape a `search_knowledge` run has.
fn server(requests: Arc<Mutex<Vec<Value>>>, arguments: &str, answer: &str) -> ServerGuard {
    let mut server = Server::new();

    server
        .mock("POST", "/embeddings")
        .with_body_from_request(|request| {
            let body = request
                .body()
                .expect("the stub reads the request body")
                .clone();
            let parsed: Value = serde_json::from_slice(&body).expect("the request body is JSON");
            let inputs = parsed
                .get("input")
                .and_then(Value::as_array)
                .expect("the request carries an input list");

            let data: Vec<Value> = inputs
                .iter()
                .enumerate()
                .map(|(index, input)| {
                    let text = input.as_str().expect("each input is a string");
                    json!({"index": index, "embedding": vector_for(text)})
                })
                .collect();

            serde_json::to_vec(&json!({"data": data})).expect("the stub body serializes")
        })
        .create();

    let call = tool_call_body(arguments);
    let recorded_answer = answer_body(answer);

    server
        .mock("POST", "/chat/completions")
        .with_body_from_request(move |request| {
            let body = request
                .body()
                .expect("the stub reads the request body")
                .clone();
            let parsed: Value = serde_json::from_slice(&body).expect("the request body is JSON");

            requests
                .lock()
                .expect("the request log is not poisoned")
                .push(parsed.clone());

            let last_role = parsed
                .get("messages")
                .and_then(Value::as_array)
                .and_then(|messages| messages.last())
                .and_then(|message| message.get("role"))
                .and_then(Value::as_str)
                .unwrap_or_default();

            if last_role == "tool" {
                recorded_answer.clone()
            } else {
                call.clone()
            }
        })
        .create();

    server
}

fn workspace() -> TempDir {
    tempfile::tempdir().expect("failed to create a temp directory")
}

/// The binary, run from the repository root, with an isolated state directory and
/// the stub as both providers.
fn kennel(state: &TempDir, server: &ServerGuard) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_kennel"));
    command
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .env("KENNEL_STATE_DIR", state.path().join("state"))
        .env("KENNEL_BASE_URL", server.url())
        .env("KENNEL_API_KEY", "test")
        .env("KENNEL_MODEL", "test-model")
        .env_remove("KENNEL_EMBEDDING_MODEL");
    command
}

/// [`kennel`] with the `ask` subcommand, which is the run every test below drives.
fn kennel_ask(state: &TempDir, server: &ServerGuard) -> Command {
    let mut command = kennel(state, server);
    command.arg("ask");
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

fn state_file(state: &TempDir) -> std::path::PathBuf {
    state.path().join("state").join("state.sqlite3")
}

/// Ingests the committed fixture corpus through the stub, asserting the counts so a
/// later failure is about the tool and not about ingest.
fn ingest(state: &TempDir, server: &ServerGuard) {
    let added = run(kennel(state, server).args([
        "corpus",
        "add",
        "tests/fixtures/corpus",
        "--name",
        "demo",
    ]));

    assert!(
        added.status.success(),
        "ingest exit: {} stderr: {}",
        added.status,
        stderr(&added)
    );
    assert_eq!(
        stdout(&added),
        "demo: 3 documents, 41 chunks (size=800 overlap=100)\n"
    );
}

/// The tool result the model received, read from the second request's `tool`-role
/// message.
fn tool_observation(request: &Value) -> String {
    request
        .get("messages")
        .and_then(Value::as_array)
        .expect("the request carries messages")
        .iter()
        .find(|message| message.get("role").and_then(Value::as_str) == Some("tool"))
        .and_then(|message| message.get("content"))
        .and_then(Value::as_str)
        .expect("the request carries the tool result")
        .to_owned()
}

/// The tool names the first request offered, in the registry's name order.
fn tool_names(request: &Value) -> Vec<String> {
    request
        .get("tools")
        .and_then(Value::as_array)
        .expect("the request carries tools")
        .iter()
        .map(|tool| {
            tool["function"]["name"]
                .as_str()
                .unwrap_or_default()
                .to_owned()
        })
        .collect()
}

/// The cited answer, end to end: `--corpus demo` registers the tool, the model
/// calls it, the result carries `moon.md#2`, the answer cites it, and the state
/// file holds the chunk the citation names.
#[test]
fn a_cited_answer_names_the_chunk_the_tool_returned() {
    let state = workspace();
    let requests = Arc::new(Mutex::new(Vec::new()));
    let answer = "The Moon's perigee is 356,500 km [moon.md#2].";
    let server = server(Arc::clone(&requests), r#"{"query":"Moon perigee"}"#, answer);

    ingest(&state, &server);

    let asked = run(kennel_ask(&state, &server).args([
        "How far is the Moon at perigee?",
        "--corpus",
        "demo",
    ]));

    assert!(
        asked.status.success(),
        "exit: {} stderr: {}",
        asked.status,
        stderr(&asked)
    );
    assert_eq!(
        stdout(&asked),
        format!(
            "answer: {answer}\ntokens: prompt=130 completion=12 total=142\nstatus=ok steps=2\n"
        )
    );
    assert!(
        stderr(&asked).contains("[tool] search_knowledge"),
        "stderr: {:?}",
        stderr(&asked)
    );

    let requests = requests.lock().expect("the request log reads").clone();

    assert_eq!(
        requests.len(),
        2,
        "the run made {} chat requests",
        requests.len()
    );

    // The run-scoped tool is offered alongside the built-ins, and the corpus
    // instruction reached the model as the system message.
    assert_eq!(
        tool_names(&requests[0]),
        [
            "calculator",
            "current_time",
            "delete_file",
            "http_fetch",
            "list_files",
            "read_file",
            "search_knowledge",
            "unzip_file"
        ]
    );
    assert!(
        requests[0]["messages"][0]["content"]
            .as_str()
            .unwrap_or_default()
            .contains("search_knowledge"),
        "the corpus instruction was not sent: {:?}",
        requests[0]["messages"][0]
    );

    let observation = tool_observation(&requests[1]);

    assert!(
        observation.contains("moon.md#2:"),
        "observation: {observation:?}"
    );

    // The line is evidence, not just a citation: the tool re-snippets the chunk
    // around the matched term, so the sentence that answers the question is in
    // what the model read.
    let evidence = observation
        .lines()
        .find(|line| line.starts_with("moon.md#2:"))
        .expect("the perigee chunk is in the tool result");

    assert!(evidence.contains("perigee"), "evidence: {evidence:?}");
    assert!(evidence.contains("356,500"), "evidence: {evidence:?}");

    // The citation resolves: the chunk is stored under exactly that document and
    // ordinal, so the answer cannot have invented it.
    let connection = rusqlite::Connection::open(state_file(&state)).expect("the state file opens");
    let stored: i64 = connection
        .query_row(
            "SELECT COUNT(*)
               FROM chunks c
               JOIN documents d ON c.document_id = d.id
              WHERE d.kb = 'demo' AND d.path = 'moon.md' AND c.ordinal = 2",
            [],
            |row| row.get(0),
        )
        .expect("the citation reads");

    assert_eq!(stored, 1, "the cited chunk is not in the state file");
}

/// A question the corpus cannot answer: no vector hits, no keyword hits, so the
/// tool result is exactly `no hits`, the answer carries no citation, and the run
/// still succeeds — an empty corpus answer is not an error.
#[test]
fn an_unrelated_question_is_no_hits_and_the_answer_cites_nothing() {
    let state = workspace();
    let requests = Arc::new(Mutex::new(Vec::new()));
    let answer = "I do not know.";
    let server = server(
        Arc::clone(&requests),
        r#"{"query":"sourdough starter"}"#,
        answer,
    );

    ingest(&state, &server);

    let asked = run(kennel_ask(&state, &server).args([
        "How do I keep a sourdough starter alive?",
        "--corpus",
        "demo",
    ]));

    assert!(
        asked.status.success(),
        "exit: {} stderr: {}",
        asked.status,
        stderr(&asked)
    );
    assert_eq!(
        stdout(&asked),
        format!(
            "answer: {answer}\ntokens: prompt=130 completion=12 total=142\nstatus=ok steps=2\n"
        )
    );

    let requests = requests.lock().expect("the request log reads").clone();

    assert_eq!(
        requests.len(),
        2,
        "the run made {} chat requests",
        requests.len()
    );
    assert_eq!(tool_observation(&requests[1]), "no hits");
    assert!(
        !stdout(&asked).contains('['),
        "an uncited answer carried a bracket: {:?}",
        stdout(&asked)
    );
}

/// The tool's keyword-fallback branch: `sourdough Earth` embeds to `[0,0,1]`,
/// while every ingested chunk is `[1,0,0]` (perigee) or `[0,1,0]` (everything
/// else), so every cosine is 0 — below the 0.35 threshold, and the vector path
/// returns nothing. A chunk holding one of the two query terms scores 0.5 on the
/// keyword path, and `planets.csv` holds `Earth`, so the observation is keyword
/// hits rather than `no hits`.
#[test]
fn the_tool_falls_back_to_keywords_when_no_vector_clears_the_threshold() {
    let state = workspace();
    let requests = Arc::new(Mutex::new(Vec::new()));
    let server = server(
        Arc::clone(&requests),
        r#"{"query":"sourdough Earth"}"#,
        "Earth is the only known habitable world [planets.csv#1].",
    );

    ingest(&state, &server);

    let asked = run(kennel_ask(&state, &server).args([
        "Which planet is the only known habitable world?",
        "--corpus",
        "demo",
    ]));

    assert!(
        asked.status.success(),
        "exit: {} stderr: {}",
        asked.status,
        stderr(&asked)
    );

    let requests = requests.lock().expect("the request log reads").clone();

    assert_eq!(
        requests.len(),
        2,
        "the run made {} chat requests",
        requests.len()
    );

    let observation = tool_observation(&requests[1]);

    assert_ne!(observation, "no hits", "observation: {observation:?}");
    assert!(
        observation.contains("planets.csv#"),
        "observation: {observation:?}"
    );

    // Every line is still `<document>#<ordinal>: <snippet>`: a keyword hit cites
    // the same way a vector hit does.
    for line in observation.lines() {
        let citation = line
            .split_once(": ")
            .unwrap_or_else(|| panic!("no snippet after the citation: {line:?}"))
            .0;

        assert!(citation.contains('#'), "citation: {citation:?}");
    }
}

/// `k` is the tool's own cut: the same call with `"k":1` returns one hit line.
#[test]
fn k_limits_the_tool_result_to_one_hit() {
    let state = workspace();
    let requests = Arc::new(Mutex::new(Vec::new()));
    let server = server(
        Arc::clone(&requests),
        r#"{"query":"Moon perigee","k":1}"#,
        "The Moon's perigee is 356,500 km [moon.md#2].",
    );

    ingest(&state, &server);

    let asked = run(kennel_ask(&state, &server).args([
        "How far is the Moon at perigee?",
        "--corpus",
        "demo",
    ]));

    assert!(
        asked.status.success(),
        "exit: {} stderr: {}",
        asked.status,
        stderr(&asked)
    );

    let requests = requests.lock().expect("the request log reads").clone();
    let observation = tool_observation(&requests[1]);

    assert_eq!(
        observation.lines().count(),
        1,
        "observation: {observation:?}"
    );
    assert!(
        observation.starts_with("moon.md#2: "),
        "observation: {observation:?}"
    );
}

/// A name the state file does not hold is one `error:` line and exit 1, raised
/// before the first chat request: neither endpoint is called and no state file is
/// created just to report it.
#[test]
fn a_missing_corpus_exits_1_before_any_chat_request() {
    let state = workspace();
    let mut server = Server::new();
    let chat = server.mock("POST", "/chat/completions").expect(0).create();
    let embeddings = server.mock("POST", "/embeddings").expect(0).create();

    let asked = run(kennel_ask(&state, &server).args([
        "How far is the Moon at perigee?",
        "--corpus",
        "ghost",
    ]));

    chat.assert();
    embeddings.assert();

    assert_eq!(asked.status.code(), Some(1), "exit: {}", asked.status);
    assert_eq!(stdout(&asked), "");
    assert_eq!(
        stderr(&asked),
        "error: knowledge base 'ghost' does not exist\n"
    );
    assert!(
        !state_file(&state).exists(),
        "the missing corpus created a state file"
    );
}

/// `--corpus` needs a value, refuses a blank one, and is not accepted with
/// `--replay`, which by contract resolves no config and reaches no network.
#[test]
fn usage_errors_exit_2_with_the_usage_line_and_make_no_request() {
    let state = workspace();
    let mut server = Server::new();
    let chat = server.mock("POST", "/chat/completions").expect(0).create();
    let replay = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/multi_step.json"
    );

    let cases: Vec<Vec<&str>> = vec![
        vec!["What is 2 + 2?", "--corpus", ""],
        vec!["What is 2 + 2?", "--corpus", "   "],
        vec!["What is 2 + 2?", "--corpus"],
        vec!["What is 2 + 2?", "--replay", replay, "--corpus", "demo"],
    ];

    for args in cases {
        let output = run(kennel_ask(&state, &server).args(&args));

        assert_eq!(
            output.status.code(),
            Some(2),
            "{args:?} exit: {}",
            output.status
        );
        assert!(output.stdout.is_empty(), "{args:?} stdout is not empty");

        let stderr = stderr(&output);
        assert_eq!(stderr.lines().count(), 1, "{args:?} stderr: {stderr:?}");
        assert!(
            stderr.starts_with("Usage: kennel"),
            "{args:?} stderr: {stderr:?}"
        );
    }

    chat.assert();
    assert!(!state_file(&state).exists(), "a usage error wrote state");
}
