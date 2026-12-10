//! Checks of the event log, its fold, the renderer, and `kennel context show`.
//!
//! The fixture is the recorded shape the proof command prints; the tests assert
//! it byte for byte so the CLI and the fold cannot drift apart.

use std::process::Command;

use chrono::{DateTime, TimeZone, Utc};
use kennel::context::{
    Author, ContentItem, ContextError, Event, ExecutionContext, MessageRole, ToolStatus,
};
use serde_json::{Value, json};

const RUN: &str = "01J9Z6K3";
const FIXTURE: &str = include_str!("fixtures/multi_step.events.json");

fn timestamp(seq: u64) -> DateTime<Utc> {
    Utc.with_ymd_and_hms(2025, 1, 1, 0, 0, seq as u32)
        .single()
        .expect("the fixture timestamp is unambiguous")
}

fn event(seq: u64, run_id: &str, author: Author, content: Vec<ContentItem>) -> Event {
    Event {
        id: format!("id-{seq}"),
        run_id: run_id.to_owned(),
        seq,
        author,
        at: timestamp(seq),
        content,
    }
}

fn message(role: MessageRole, text: &str) -> ContentItem {
    ContentItem::Message {
        role,
        content: text.to_owned(),
    }
}

fn tool_call(call_id: &str, name: &str, arguments: Value) -> ContentItem {
    ContentItem::ToolCall {
        tool_call_id: call_id.to_owned(),
        name: name.to_owned(),
        arguments,
    }
}

fn tool_result(call_id: &str, name: &str, status: ToolStatus, content: &[&str]) -> ContentItem {
    ContentItem::ToolResult {
        tool_call_id: call_id.to_owned(),
        name: name.to_owned(),
        status,
        content: content.iter().map(|line| (*line).to_owned()).collect(),
    }
}

fn kennel() -> Command {
    Command::new(env!("CARGO_BIN_EXE_kennel"))
}

fn stderr(output: &std::process::Output) -> String {
    String::from_utf8(output.stderr.clone()).expect("stderr is not UTF-8")
}

#[test]
fn authors_roles_and_statuses_serialize_lowercase() {
    for (author, wire) in [(Author::User, "\"user\""), (Author::Agent, "\"agent\"")] {
        assert_eq!(
            serde_json::to_string(&author).expect("author serializes"),
            wire
        );
        assert_eq!(
            serde_json::from_str::<Author>(wire).expect("author parses"),
            author
        );
    }

    for (role, wire) in [
        (MessageRole::System, "\"system\""),
        (MessageRole::User, "\"user\""),
        (MessageRole::Assistant, "\"assistant\""),
    ] {
        assert_eq!(serde_json::to_string(&role).expect("role serializes"), wire);
        assert_eq!(
            serde_json::from_str::<MessageRole>(wire).expect("role parses"),
            role
        );
    }

    for (status, wire) in [
        (ToolStatus::Success, "\"success\""),
        (ToolStatus::Error, "\"error\""),
    ] {
        assert_eq!(
            serde_json::to_string(&status).expect("status serializes"),
            wire
        );
        assert_eq!(
            serde_json::from_str::<ToolStatus>(wire).expect("status parses"),
            status
        );
    }
}

#[test]
fn every_content_item_round_trips_with_its_type_tag() {
    let cases = [
        (
            message(MessageRole::User, "hi"),
            json!({"type": "message", "role": "user", "content": "hi"}),
        ),
        (
            tool_call("call-1", "calculator", json!({"expression": "6*7"})),
            json!({
                "type": "tool_call",
                "tool_call_id": "call-1",
                "name": "calculator",
                "arguments": {"expression": "6*7"},
            }),
        ),
        (
            tool_result(
                "call-1",
                "calculator",
                ToolStatus::Error,
                &["boom", "trace"],
            ),
            json!({
                "type": "tool_result",
                "tool_call_id": "call-1",
                "name": "calculator",
                "status": "error",
                "content": ["boom", "trace"],
            }),
        ),
    ];

    for (content, wire) in cases {
        assert_eq!(
            serde_json::to_value(&content).expect("content serializes"),
            wire
        );
        assert_eq!(
            serde_json::from_value::<ContentItem>(wire).expect("content parses"),
            content
        );
    }
}

#[test]
fn a_full_event_round_trips_with_a_content_list() {
    let event = event(
        1,
        RUN,
        Author::User,
        vec![message(MessageRole::User, "What is 6*7?")],
    );

    let wire = serde_json::to_string(&event).expect("event serializes");
    assert!(
        wire.contains("\"at\":\"2025-01-01T00:00:01Z\""),
        "timestamp is not RFC 3339: {wire}"
    );
    assert!(
        wire.contains("\"content\":[{"),
        "content is not a list: {wire}"
    );

    let parsed: Event = serde_json::from_str(&wire).expect("event parses");
    assert_eq!(parsed, event);
}

#[test]
fn the_fixture_folds_to_the_proof_summary() {
    let events: Vec<Event> = serde_json::from_str(FIXTURE).expect("the fixture is an event array");
    let context = ExecutionContext::from_events(events).expect("the fixture is a valid log");

    assert_eq!(context.run_id(), RUN);
    assert_eq!(context.events().len(), 7);
    assert_eq!(context.current_step(), 3);
    assert_eq!(context.final_result(), Some("49"));
    assert!(context.state().is_empty(), "the fold derives no state yet");

    assert_eq!(
        context.summary(),
        "run=01J9Z6K3 events=7 step=3 final=\"49\""
    );

    let lines: Vec<String> = context.events().iter().flat_map(Event::lines).collect();
    assert_eq!(
        lines,
        [
            "1 user      message",
            "2 agent     tool_call calculator {\"expression\":\"6*7\"}",
            "3 agent     tool_result calculator success 42",
            "4 user      message",
            "5 agent     tool_call calculator {\"expression\":\"42+7\"}",
            "6 agent     tool_result calculator success 49",
            "7 agent     message",
        ]
    );
}

#[test]
fn append_numbers_events_without_gaps_and_returns_a_stable_reference() {
    let mut context = ExecutionContext::new("run-append");

    let first = context
        .append_one(Author::User, message(MessageRole::User, "hello"))
        .clone();
    assert_eq!(first.seq, 1);

    let second = context.append_one(
        Author::Agent,
        tool_call("call-1", "calculator", json!({"expression": "1+1"})),
    );
    assert_eq!(second.seq, 2);

    let third = context.append_one(
        Author::Agent,
        tool_result("call-1", "calculator", ToolStatus::Success, &["2"]),
    );
    assert_eq!(third.seq, 3);

    let seqs: Vec<u64> = context.events().iter().map(|event| event.seq).collect();
    assert_eq!(seqs, [1, 2, 3]);

    assert_ne!(
        context.events()[0].id,
        context.events()[1].id,
        "each append must get a fresh id"
    );
    assert_eq!(
        context.events()[0],
        first,
        "an appended event changed after a later append"
    );
}

#[test]
fn a_folded_context_matches_one_built_by_appending() {
    let mut live = ExecutionContext::new("run-live");

    live.append_one(Author::User, message(MessageRole::User, "What is 6*7?"));
    live.append_one(
        Author::Agent,
        tool_call("call-1", "calculator", json!({"expression": "6*7"})),
    );
    live.append_one(
        Author::Agent,
        tool_result("call-1", "calculator", ToolStatus::Success, &["42"]),
    );
    live.append_one(Author::Agent, message(MessageRole::Assistant, "42"));

    let events: Vec<Event> = live.events().to_vec();
    let folded = ExecutionContext::from_events(events).expect("the live log is valid");

    assert_eq!(folded.run_id(), live.run_id());
    assert_eq!(folded.current_step(), live.current_step());
    assert_eq!(folded.final_result(), live.final_result());
    assert_eq!(folded.state(), live.state());
    assert_eq!(folded.summary(), live.summary());
    assert_eq!(folded.events(), live.events());
}

#[test]
fn each_agent_event_without_a_tool_result_is_one_step() {
    let mut live = ExecutionContext::new("run-steps");

    assert_eq!(live.current_step(), 0, "a fresh context is on step zero");

    for _ in 0..3 {
        live.append_one(Author::Agent, message(MessageRole::Assistant, "thinking"));
    }

    assert_eq!(live.current_step(), 3, "three agent events are three steps");
    assert_eq!(
        live.summary(),
        "run=run-steps events=3 step=3 final=\"thinking\""
    );

    let folded =
        ExecutionContext::from_events(live.events().to_vec()).expect("the live log is valid");
    assert_eq!(folded.current_step(), live.current_step());
    assert_eq!(folded.summary(), live.summary());
}

#[test]
fn a_tool_result_event_does_not_advance_the_step() {
    let mut live = ExecutionContext::new("run-step-rule");

    live.append_one(
        Author::Agent,
        tool_call("call-1", "calculator", json!({"expression": "6*7"})),
    );
    assert_eq!(live.current_step(), 1, "the response event is the step");

    live.append_one(
        Author::Agent,
        tool_result("call-1", "calculator", ToolStatus::Success, &["42"]),
    );
    assert_eq!(
        live.current_step(),
        1,
        "the tool-results event is part of the same step"
    );

    live.append_one(Author::Agent, message(MessageRole::Assistant, "42"));
    assert_eq!(live.current_step(), 2, "the next response is step two");

    let folded =
        ExecutionContext::from_events(live.events().to_vec()).expect("the live log is valid");
    assert_eq!(folded.current_step(), 2);
}

#[test]
fn an_event_with_many_items_renders_one_line_per_item() {
    let mut context = ExecutionContext::new("run-multi");
    let event = context.append(
        Author::Agent,
        vec![
            message(MessageRole::Assistant, "Let me calculate."),
            tool_call("call-1", "calculator", json!({"expression": "6*7"})),
        ],
    );

    assert_eq!(event.seq, 1);
    assert_eq!(
        event.lines(),
        [
            "1 agent     message",
            "1 agent     tool_call calculator {\"expression\":\"6*7\"}",
        ]
    );
}

#[test]
fn a_tool_result_renders_its_status_and_joined_content() {
    let event = event(
        1,
        RUN,
        Author::Agent,
        vec![tool_result(
            "call-1",
            "calculator",
            ToolStatus::Error,
            &["boom", "trace"],
        )],
    );

    assert_eq!(
        event.lines(),
        ["1 agent     tool_result calculator error boom, trace"]
    );
}

#[test]
fn an_event_with_a_tool_call_is_not_a_final_result() {
    let mut live = ExecutionContext::new("run-partial");

    live.append(
        Author::Agent,
        vec![
            message(MessageRole::Assistant, "I will use a tool."),
            tool_call("call-1", "calculator", json!({"expression": "6*7"})),
        ],
    );

    assert_eq!(
        live.final_result(),
        None,
        "a working turn is never the answer"
    );

    let folded =
        ExecutionContext::from_events(live.events().to_vec()).expect("the live log is valid");
    assert_eq!(folded.final_result(), None);
}

#[test]
fn a_final_agent_message_sets_the_final_result() {
    let mut live = ExecutionContext::new("run-final");

    live.append_one(Author::User, message(MessageRole::User, "What is 6*7?"));
    live.append_one(Author::Agent, message(MessageRole::Assistant, "42"));
    assert_eq!(live.final_result(), Some("42"));

    live.append_one(Author::Agent, message(MessageRole::Assistant, "43"));
    assert_eq!(live.final_result(), Some("43"), "the last answer wins");

    let folded =
        ExecutionContext::from_events(live.events().to_vec()).expect("the live log is valid");
    assert_eq!(folded.final_result(), Some("43"));
}

#[test]
fn a_gap_is_a_typed_error() {
    let events = vec![
        event(1, RUN, Author::User, vec![message(MessageRole::User, "hi")]),
        event(
            3,
            RUN,
            Author::User,
            vec![message(MessageRole::User, "again")],
        ),
    ];

    let error = ExecutionContext::from_events(events)
        .err()
        .expect("a gap must not fold");

    assert_eq!(
        error,
        ContextError::SeqGap {
            expected: 2,
            found: 3,
        }
    );
}

#[test]
fn a_duplicate_is_a_typed_error() {
    let events = vec![
        event(1, RUN, Author::User, vec![message(MessageRole::User, "hi")]),
        event(
            2,
            RUN,
            Author::User,
            vec![message(MessageRole::User, "again")],
        ),
        event(
            2,
            RUN,
            Author::User,
            vec![message(MessageRole::User, "again")],
        ),
    ];

    let error = ExecutionContext::from_events(events)
        .err()
        .expect("a duplicate must not fold");

    assert_eq!(error, ContextError::SeqDuplicate { seq: 2 });
}

#[test]
fn a_mixed_run_id_is_a_typed_error() {
    let events = vec![
        event(1, RUN, Author::User, vec![message(MessageRole::User, "hi")]),
        event(
            2,
            "OTHER",
            Author::User,
            vec![message(MessageRole::User, "hi")],
        ),
    ];

    let error = ExecutionContext::from_events(events)
        .err()
        .expect("two runs must not fold");

    assert_eq!(
        error,
        ContextError::MixedRunId {
            seq: 2,
            expected: RUN.to_owned(),
            found: "OTHER".to_owned(),
        }
    );
}

#[test]
fn the_show_command_prints_the_proof() {
    let fixture = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/multi_step.events.json"
    );

    let output = kennel()
        .arg("context")
        .arg("show")
        .arg(fixture)
        .output()
        .expect("failed to run kennel context show");

    assert!(output.status.success(), "exit: {}", output.status);
    assert!(output.stderr.is_empty(), "stderr: {:?}", stderr(&output));
    assert_eq!(
        String::from_utf8(output.stdout).expect("stdout is not UTF-8"),
        concat!(
            "run=01J9Z6K3 events=7 step=3 final=\"49\"\n",
            "1 user      message\n",
            "2 agent     tool_call calculator {\"expression\":\"6*7\"}\n",
            "3 agent     tool_result calculator success 42\n",
            "4 user      message\n",
            "5 agent     tool_call calculator {\"expression\":\"42+7\"}\n",
            "6 agent     tool_result calculator success 49\n",
            "7 agent     message\n",
        )
    );
}

#[test]
fn a_missing_file_exits_1_with_one_error_line() {
    let output = kennel()
        .arg("context")
        .arg("show")
        .arg("/nonexistent/kennel/events.json")
        .output()
        .expect("failed to run kennel context show");

    assert_eq!(output.status.code(), Some(1));

    let stderr = stderr(&output);
    assert_eq!(stderr.lines().count(), 1, "stderr: {stderr:?}");
    assert!(stderr.starts_with("error: "), "stderr: {stderr:?}");
}

#[test]
fn a_malformed_array_exits_1_with_one_error_line() {
    let dir = tempfile::tempdir().expect("failed to create a temp directory");
    let path = dir.path().join("broken.json");
    std::fs::write(&path, "[{\"id\":\"only-an-id\"}]").expect("failed to write the fixture");

    let output = kennel()
        .arg("context")
        .arg("show")
        .arg(&path)
        .output()
        .expect("failed to run kennel context show");

    assert_eq!(output.status.code(), Some(1));
    assert!(output.stdout.is_empty(), "stdout: {:?}", output.stdout);

    let stderr = stderr(&output);
    assert_eq!(stderr.lines().count(), 1, "stderr: {stderr:?}");
    assert!(stderr.starts_with("error: "), "stderr: {stderr:?}");
}

#[test]
fn a_recorded_gap_exits_1_with_the_typed_message() {
    let dir = tempfile::tempdir().expect("failed to create a temp directory");
    let path = dir.path().join("gap.json");
    let events = vec![
        event(1, RUN, Author::User, vec![message(MessageRole::User, "hi")]),
        event(
            3,
            RUN,
            Author::User,
            vec![message(MessageRole::User, "again")],
        ),
    ];
    let wire = serde_json::to_string(&events).expect("events serialize");
    std::fs::write(&path, wire).expect("failed to write the fixture");

    let output = kennel()
        .arg("context")
        .arg("show")
        .arg(&path)
        .output()
        .expect("failed to run kennel context show");

    assert_eq!(output.status.code(), Some(1));
    assert_eq!(
        stderr(&output),
        "error: event log has a gap: expected seq 2, found 3\n"
    );
}

#[test]
fn context_without_a_path_is_a_usage_error() {
    for args in [
        vec!["context"],
        vec!["context", "show"],
        vec!["context", "show", "a.json", "b.json"],
        vec!["context", "print", "a.json"],
    ] {
        let output = kennel().args(&args).output().expect("failed to run kennel");

        assert_eq!(
            output.status.code(),
            Some(2),
            "args {args:?} did not exit 2"
        );
        assert!(
            stderr(&output).contains("Usage"),
            "args {args:?} did not print usage"
        );
    }
}
