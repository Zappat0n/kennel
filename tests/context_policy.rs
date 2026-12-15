//! T-v05-01: the context policies as a pure function of a log.
//!
//! Every test here builds a log by appending events and asserts the request the
//! policy selects. No provider is contacted and no key is read: `build_request`
//! is pure, which is the property the purity test pins.

use std::cell::RefCell;

use kennel::agent::{BeforeLlm, HookEffect};
use kennel::context::{Author, ContentItem, ExecutionContext, MessageRole, ToolStatus};
use kennel::llm::{Chat, ChatRequest, LlmResponse, Message, ProviderError, Usage};
use kennel::memory::{
    Built, ContextOptimizer, Policy, SummaryError, build_request, prepare_summary,
};
use kennel::request::{LlmRequest, estimate_tokens, groups};
use serde_json::{Value, json};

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

fn tool_result(call_id: &str, name: &str, content: &[&str]) -> ContentItem {
    ContentItem::ToolResult {
        tool_call_id: call_id.to_owned(),
        name: name.to_owned(),
        status: ToolStatus::Success,
        content: content.iter().map(|line| (*line).to_owned()).collect(),
    }
}

/// One event per inner list. The author and the sequence are irrelevant to the
/// policy, which reads content items only.
fn context(events: Vec<Vec<ContentItem>>) -> ExecutionContext {
    let mut context = ExecutionContext::new("run-context-policy");

    for content in events {
        context.append(Author::Agent, content);
    }

    context
}

/// A user turn and two assistant/tool rounds: user, text+call, result, call,
/// result. Five wire messages.
fn two_rounds() -> ExecutionContext {
    context(vec![
        vec![message(MessageRole::User, "What is 6*7, then +7?")],
        vec![
            message(MessageRole::Assistant, "Let me compute."),
            tool_call("call_1", "calculator", json!({"expression": "6*7"})),
        ],
        vec![tool_result("call_1", "calculator", &["42"])],
        vec![tool_call(
            "call_2",
            "calculator",
            json!({"expression": "42+7"}),
        )],
        vec![tool_result("call_2", "calculator", &["49"])],
    ])
}

/// One user turn and one assistant/tool round: user, text+call, result. Three
/// wire messages and one assistant turn.
fn one_round() -> ExecutionContext {
    context(vec![
        vec![message(MessageRole::User, "What is 6*7?")],
        vec![
            message(MessageRole::Assistant, "Computing."),
            tool_call("call_1", "calculator", json!({"expression": "6*7"})),
        ],
        vec![tool_result("call_1", "calculator", &["42"])],
    ])
}

/// A user turn, one assistant/tool round and a later answer: the newest
/// assistant turn is the self-contained answer, so a summary policy's middle is
/// the first round. Four wire messages.
fn round_then_answer() -> ExecutionContext {
    context(vec![
        vec![message(MessageRole::User, "What is 6*7?")],
        vec![
            message(MessageRole::Assistant, "Computing."),
            tool_call("call_1", "calculator", json!({"expression": "6*7"})),
        ],
        vec![tool_result("call_1", "calculator", &["42"])],
        vec![message(MessageRole::Assistant, "The answer is 42.")],
    ])
}

/// One assistant turn with text, then a user turn. The newest assistant turn
/// starts at the preserved prefix's end, so a summary policy has no middle to
/// summarize.
fn assistant_then_user() -> ExecutionContext {
    context(vec![
        vec![message(MessageRole::User, "old question")],
        vec![message(MessageRole::Assistant, "old answer")],
        vec![message(MessageRole::User, "new question")],
    ])
}

fn total(contents: &[ContentItem]) -> usize {
    groups(contents).len()
}

fn summary_message(summary: &str) -> ContentItem {
    ContentItem::Message {
        role: MessageRole::System,
        content: format!("Summary of the earlier conversation:\n{summary}"),
    }
}

fn assert_kept_first_is_not_a_result(built: &Built) {
    assert!(
        built
            .contents
            .first()
            .is_none_or(|item| !matches!(item, ContentItem::ToolResult { .. })),
        "the kept window starts with an orphaned tool result: {:?}",
        built.contents
    );
}

#[test]
fn policy_parse_accepts_the_grammar() {
    let cases = [
        ("off", Policy::Off),
        ("sliding:8", Policy::Sliding { keep: 8 }),
        ("sliding:1", Policy::Sliding { keep: 1 }),
        ("compact", Policy::Compact),
        ("summarize", Policy::Summarize),
        ("hierarchical:4", Policy::Hierarchical { recent: 4 }),
    ];

    for (value, expected) in cases {
        assert_eq!(
            Policy::parse(value).expect("the value is valid"),
            expected,
            "value {value}"
        );
    }
}

#[test]
fn policy_parse_rejects_bad_values() {
    for value in [
        "",
        "sliding",
        "sliding:",
        "sliding:0",
        "sliding:x",
        "sliding:-1",
        "off:1",
        "compact:1",
        "summarize:1",
        "hierarchical:0",
        "hierarchical:",
        "unknown",
    ] {
        let error = Policy::parse(value).expect_err("the value must be rejected");

        assert!(
            error.message.contains(value),
            "the error for {value:?} does not name it: {error}"
        );
    }
}

#[test]
fn policy_names_and_summary_need() {
    assert_eq!(Policy::Off.name(), "off");
    assert_eq!(Policy::Sliding { keep: 8 }.name(), "sliding");
    assert_eq!(Policy::Compact.name(), "compact");
    assert_eq!(Policy::Summarize.name(), "summarize");
    assert_eq!(Policy::Hierarchical { recent: 4 }.name(), "hierarchical");

    assert!(!Policy::Off.needs_summary());
    assert!(!Policy::Sliding { keep: 2 }.needs_summary());
    assert!(!Policy::Compact.needs_summary());
    assert!(Policy::Summarize.needs_summary());
    assert!(Policy::Hierarchical { recent: 2 }.needs_summary());
}

#[test]
fn off_keeps_the_whole_log() {
    let context = two_rounds();
    let everything: Vec<ContentItem> = context
        .events()
        .iter()
        .flat_map(|event| event.content.iter().cloned())
        .collect();

    let built = build_request(&context, &Policy::Off);

    assert_eq!(built.strategy, "off");
    assert_eq!(built.contents, everything);
    assert_eq!(built.kept, 5);
    assert_eq!(built.dropped, 0);
}

#[test]
fn sliding_keeps_the_trailing_window() {
    let context = two_rounds();

    let built = build_request(&context, &Policy::Sliding { keep: 2 });

    assert_eq!(built.strategy, "sliding");
    assert_eq!(built.kept, 3);
    assert_eq!(built.dropped, 2);
    assert_eq!(built.kept + built.dropped, total(&everything(&context)));
    assert_kept_first_is_not_a_result(&built);
    // The first user turn is preserved ahead of the window, so the window's
    // last two remaining groups still travel with the question.
    assert_eq!(
        built.contents,
        vec![
            message(MessageRole::User, "What is 6*7, then +7?"),
            tool_call("call_2", "calculator", json!({"expression": "42+7"})),
            tool_result("call_2", "calculator", &["49"]),
        ]
    );
}

#[test]
fn sliding_clamps_a_window_larger_than_the_log() {
    let context = two_rounds();

    let built = build_request(&context, &Policy::Sliding { keep: 9 });

    assert_eq!(built.kept, 5);
    assert_eq!(built.dropped, 0);
    assert_eq!(built.contents.len(), everything(&context).len());
}

#[test]
fn sliding_drops_an_orphaned_leading_tool_result() {
    let context = two_rounds();

    // The last group is the second round's result, whose call the window cut;
    // it is dropped rather than sent without its call. The preserved user turn
    // is the one message left.
    let built = build_request(&context, &Policy::Sliding { keep: 1 });

    assert_eq!(built.kept, 1);
    assert_eq!(built.dropped, 4);
    assert_kept_first_is_not_a_result(&built);
    assert_eq!(
        built.contents,
        vec![message(MessageRole::User, "What is 6*7, then +7?")]
    );
}

#[test]
fn sliding_repairs_the_edge_after_a_single_drop() {
    let context = two_rounds();

    // Three trailing groups are the second call, its result and ... the window
    // starts at the first round's result, so one drop exposes a call it can
    // keep.
    let built = build_request(&context, &Policy::Sliding { keep: 3 });

    assert_eq!(built.kept, 3);
    assert_eq!(built.dropped, 2);
    assert_kept_first_is_not_a_result(&built);
    assert_eq!(
        built.contents[0],
        message(MessageRole::User, "What is 6*7, then +7?")
    );
    assert_eq!(
        built.contents[1],
        tool_call("call_2", "calculator", json!({"expression": "42+7"})),
    );
}

#[test]
fn sliding_preserves_the_first_user_message() {
    let context = assistant_then_user();

    // The trailing window would keep only the newest user turn; the first user
    // turn is preserved before it.
    let built = build_request(&context, &Policy::Sliding { keep: 1 });

    assert_eq!(built.kept, 2);
    assert_eq!(built.dropped, 1);
    assert_eq!(
        built.contents,
        vec![
            message(MessageRole::User, "old question"),
            message(MessageRole::User, "new question"),
        ]
    );
}

#[test]
fn sliding_never_returns_an_empty_request_when_a_user_message_exists() {
    let context = one_round();

    // The only group the window would keep is a tool result whose call the
    // window cut, so the repaired window is empty; the preserved user turn is
    // still sent rather than an empty request.
    let built = build_request(&context, &Policy::Sliding { keep: 1 });

    assert_eq!(built.kept, 1);
    assert_eq!(built.dropped, 2);
    assert_eq!(
        built.contents.first(),
        Some(&message(MessageRole::User, "What is 6*7?"))
    );
}

#[test]
fn compact_replaces_old_results_with_a_per_tool_reference() {
    let context = context(vec![
        vec![message(MessageRole::User, "Read the notes.")],
        vec![
            message(MessageRole::Assistant, "Reading."),
            tool_call("call_1", "read_file", json!({"path": "notes.md"})),
        ],
        vec![tool_result("call_1", "read_file", &["a very long body"])],
        vec![message(MessageRole::Assistant, "Done.")],
    ]);

    let built = build_request(&context, &Policy::Compact);

    assert_eq!(built.strategy, "compact");
    assert_eq!(built.dropped, 1);
    assert_eq!(built.kept, 3);
    // Every message is still sent; only the old result's content changed.
    assert_eq!(total(&built.contents), total(&everything(&context)));
    assert_eq!(
        built.contents[3],
        tool_result(
            "call_1",
            "read_file",
            &["File content from 'notes.md'. Re-read if needed."],
        )
    );
}

/// The four tools whose results are large payloads each render their own
/// reference, taking the path, URL or query from the call with the same id.
#[test]
fn compact_names_each_large_result_after_its_tool() {
    let context = context(vec![
        vec![message(MessageRole::User, "Do the work.")],
        vec![
            message(MessageRole::Assistant, "Working."),
            tool_call("call_1", "read_file", json!({"path": "notes.md"})),
        ],
        vec![tool_result("call_1", "read_file", &["body"])],
        vec![tool_call("call_2", "list_files", json!({"path": "src"}))],
        vec![tool_result("call_2", "list_files", &["a.rs", "b.rs"])],
        vec![tool_call(
            "call_3",
            "http_fetch",
            json!({"url": "https://example.test"}),
        )],
        vec![tool_result("call_3", "http_fetch", &["page"])],
        vec![tool_call(
            "call_4",
            "search_knowledge",
            json!({"query": "moon"}),
        )],
        vec![tool_result("call_4", "search_knowledge", &["hit"])],
        vec![message(MessageRole::Assistant, "Done.")],
    ]);

    let built = build_request(&context, &Policy::Compact);

    assert_eq!(built.dropped, 4);
    assert_eq!(built.kept, 6);
    assert_eq!(
        built.contents[3],
        tool_result(
            "call_1",
            "read_file",
            &["File content from 'notes.md'. Re-read if needed."],
        )
    );
    assert_eq!(
        built.contents[5],
        tool_result(
            "call_2",
            "list_files",
            &["Directory listing for 'src'. Re-list if needed."],
        )
    );
    assert_eq!(
        built.contents[7],
        tool_result(
            "call_3",
            "http_fetch",
            &["Fetch result for 'https://example.test'. Re-fetch if needed."],
        )
    );
    assert_eq!(
        built.contents[9],
        tool_result(
            "call_4",
            "search_knowledge",
            &["Search results processed. Query: 'moon'. Re-search if needed."],
        )
    );
}

/// A tool whose result is not a large payload — and an unknown or MCP tool —
/// keeps its original text.
#[test]
fn compact_leaves_small_and_unknown_results_untouched() {
    let context = context(vec![
        vec![message(MessageRole::User, "Compute.")],
        vec![
            message(MessageRole::Assistant, "Computing."),
            tool_call("call_1", "calculator", json!({"expression": "6*7"})),
        ],
        vec![tool_result("call_1", "calculator", &["42"])],
        vec![tool_call("call_2", "mcp.echo", json!({"text": "hi"}))],
        vec![tool_result("call_2", "mcp.echo", &["hi"])],
        vec![message(MessageRole::Assistant, "Done.")],
    ]);

    let built = build_request(&context, &Policy::Compact);

    assert_eq!(built.dropped, 0);
    assert_eq!(built.kept, 6);
    assert_eq!(
        built.contents[3],
        tool_result("call_1", "calculator", &["42"])
    );
    assert_eq!(
        built.contents[5],
        tool_result("call_2", "mcp.echo", &["hi"])
    );
}

/// The newest assistant turn's results are what the model is about to answer
/// from, so they stay whole even when their tool has a reference.
#[test]
fn compact_leaves_the_newest_turn_results_untouched() {
    let context = context(vec![
        vec![message(MessageRole::User, "Read both.")],
        vec![
            message(MessageRole::Assistant, "First."),
            tool_call("call_1", "read_file", json!({"path": "old.md"})),
        ],
        vec![tool_result("call_1", "read_file", &["old body"])],
        vec![
            message(MessageRole::Assistant, "Second."),
            tool_call("call_2", "read_file", json!({"path": "new.md"})),
        ],
        vec![tool_result("call_2", "read_file", &["new body"])],
    ]);

    let built = build_request(&context, &Policy::Compact);

    assert_eq!(built.dropped, 1);
    assert_eq!(
        built.contents[3],
        tool_result(
            "call_1",
            "read_file",
            &["File content from 'old.md'. Re-read if needed."],
        )
    );
    assert_eq!(
        built.contents[6],
        tool_result("call_2", "read_file", &["new body"])
    );
}

/// A call that carries no path/url/query renders `unknown` rather than dropping
/// the argument that is not there.
#[test]
fn compact_renders_unknown_for_a_missing_call_argument() {
    let context = context(vec![
        vec![message(MessageRole::User, "Read it.")],
        vec![
            message(MessageRole::Assistant, "Reading."),
            tool_call("call_1", "read_file", json!({})),
        ],
        vec![tool_result("call_1", "read_file", &["body"])],
        vec![message(MessageRole::Assistant, "Done.")],
    ]);

    let built = build_request(&context, &Policy::Compact);

    assert_eq!(
        built.contents[3],
        tool_result(
            "call_1",
            "read_file",
            &["File content from 'unknown'. Re-read if needed."],
        )
    );
}

#[test]
fn compact_without_an_assistant_message_compacts_every_result() {
    let context = context(vec![
        vec![message(MessageRole::User, "Read it.")],
        vec![tool_call("call_1", "read_file", json!({"path": "x.md"}))],
        vec![tool_result("call_1", "read_file", &["body"])],
    ]);

    let built = build_request(&context, &Policy::Compact);

    assert_eq!(built.dropped, 1);
    assert_eq!(built.kept, 2);
    assert_eq!(
        built.contents[2],
        tool_result(
            "call_1",
            "read_file",
            &["File content from 'x.md'. Re-read if needed."],
        )
    );
}

#[test]
fn summarize_preserves_the_user_message_before_the_summary() {
    let mut context = round_then_answer();
    context.set_state(
        "context.summary",
        Value::String("we discussed the old thing".to_owned()),
    );
    context.set_state("context.covered", json!(1));

    let built = build_request(&context, &Policy::Summarize);

    assert_eq!(built.strategy, "summarize");
    // The user's question, then what replaced the middle, then the kept tail.
    assert_eq!(
        built.contents,
        vec![
            message(MessageRole::User, "What is 6*7?"),
            summary_message("we discussed the old thing"),
            message(MessageRole::Assistant, "The answer is 42."),
        ]
    );
    assert_eq!(built.kept, 2);
    assert_eq!(built.dropped, 2);
}

#[test]
fn summarize_with_only_one_assistant_turn_does_not_summarize() {
    let mut context = one_round();
    context.set_state("context.summary", Value::String("nothing yet".to_owned()));
    context.set_state("context.covered", json!(0));

    // The newest assistant turn starts where the preserved prefix ends, so the
    // middle is empty and there is nothing to stand in for.
    let built = build_request(&context, &Policy::Summarize);

    assert_eq!(built.contents, everything(&context));
    assert_eq!(built.kept, total(&everything(&context)));
    assert_eq!(built.dropped, 0);
}

#[test]
fn summarize_without_a_summary_keeps_everything() {
    let context = assistant_then_user();

    let built = build_request(&context, &Policy::Summarize);

    assert_eq!(built.strategy, "summarize");
    assert_eq!(built.contents, everything(&context));
    assert_eq!(built.kept, 3);
    assert_eq!(built.dropped, 0);
}

#[test]
fn summarize_with_no_assistant_message_keeps_everything() {
    let context = context(vec![
        vec![message(MessageRole::User, "hello")],
        vec![tool_call(
            "call_1",
            "calculator",
            json!({"expression": "1+1"}),
        )],
    ]);

    let built = build_request(&context, &Policy::Summarize);

    assert_eq!(built.contents.len(), 2);
    assert_eq!(built.kept, 2);
    assert_eq!(built.dropped, 0);
}

#[test]
fn hierarchical_keeps_the_recent_window_and_summarizes_the_prefix() {
    let mut context = two_rounds();
    context.set_state("context.summary", Value::String("first round".to_owned()));
    context.set_state("context.covered", json!(4));

    // Three groups from the end start on the first round's result; the cutoff
    // moves forward past it, so the summary covers it instead. The user turn is
    // preserved ahead of the summary.
    let built = build_request(&context, &Policy::Hierarchical { recent: 3 });

    assert_eq!(built.strategy, "hierarchical");
    assert_eq!(built.dropped, 2);
    assert_eq!(built.kept, 3);
    assert_eq!(
        built.contents,
        vec![
            message(MessageRole::User, "What is 6*7, then +7?"),
            summary_message("first round"),
            tool_call("call_2", "calculator", json!({"expression": "42+7"})),
            tool_result("call_2", "calculator", &["49"]),
        ]
    );
}

#[test]
fn hierarchical_preserves_the_user_message_before_the_summary() {
    let mut context = round_then_answer();
    context.set_state("context.summary", Value::String("first round".to_owned()));
    context.set_state("context.covered", json!(1));

    // The last two groups start on the first round's result, which moves
    // forward; the user turn stays before the summary.
    let built = build_request(&context, &Policy::Hierarchical { recent: 2 });

    assert_eq!(built.dropped, 2);
    assert_eq!(built.kept, 2);
    assert_eq!(
        built.contents,
        vec![
            message(MessageRole::User, "What is 6*7?"),
            summary_message("first round"),
            message(MessageRole::Assistant, "The answer is 42."),
        ]
    );
}

#[test]
fn hierarchical_with_a_window_larger_than_the_log_keeps_everything() {
    let mut context = two_rounds();
    context.set_state("context.summary", Value::String("all of it".to_owned()));
    context.set_state("context.covered", json!(5));

    let built = build_request(&context, &Policy::Hierarchical { recent: 9 });

    assert_eq!(built.contents, everything(&context));
    assert_eq!(built.kept, 5);
    assert_eq!(built.dropped, 0);
}

/// A `Chat` that records every request and answers with fixed text, so a test
/// can inspect the summarizer's prompt without a server.
#[derive(Default)]
struct RecordingChat {
    requests: RefCell<Vec<ChatRequest>>,
}

impl Chat for RecordingChat {
    fn complete(&self, request: &ChatRequest) -> LlmResponse {
        self.requests.borrow_mut().push(request.clone());

        LlmResponse {
            content: vec![message(MessageRole::Assistant, "the middle, summarized")],
            usage: Usage {
                prompt_tokens: 7,
                completion_tokens: 3,
            },
            finish_reason: Some("stop".to_owned()),
            error: None,
        }
    }
}

fn request_for(context: &ExecutionContext) -> LlmRequest {
    LlmRequest::new("m", everything(context))
}

/// Below the threshold the hook reports the policy but leaves the request
/// alone: the full log still goes out.
#[test]
fn optimizer_below_the_threshold_leaves_the_request_unchanged() {
    let mut context = two_rounds();
    let full = everything(&context);
    let mut request = request_for(&context);
    request.instructions = vec!["be helpful".to_owned()];

    let estimate = estimate_tokens(&request.wire());
    let threshold = estimate + 1;
    let mut optimizer = ContextOptimizer::new(Policy::Sliding { keep: 1 }, threshold, None);
    let chat = RecordingChat::default();

    let outcome = optimizer.before_llm(&mut context, &mut request, &chat);

    assert_eq!(request.contents, full, "the request was narrowed");
    let report = match outcome.effect {
        HookEffect::Continue { report } => report.expect("a report is always returned"),
        _ => panic!("expected the optimizer to continue"),
    };
    assert!(!report.applied);
    assert_eq!(report.strategy, "sliding");
    assert_eq!(report.kept, groups(&full).len());
    assert_eq!(report.dropped, 0);
    assert_eq!(report.threshold, threshold);
    assert!(chat.requests.borrow().is_empty(), "the provider was called");
}

/// At and above the threshold the hook swaps in the policy's request and
/// reports what it kept and dropped.
#[test]
fn optimizer_at_the_threshold_applies_the_policy() {
    let mut context = two_rounds();
    let mut request = request_for(&context);

    let threshold = estimate_tokens(&request.wire());
    let mut optimizer = ContextOptimizer::new(Policy::Sliding { keep: 2 }, threshold, None);
    let chat = RecordingChat::default();

    let outcome = optimizer.before_llm(&mut context, &mut request, &chat);

    let expected = build_request(&context, &Policy::Sliding { keep: 2 });
    assert_eq!(request.contents, expected.contents);
    let report = match outcome.effect {
        HookEffect::Continue { report } => report.expect("a report is always returned"),
        _ => panic!("expected the optimizer to continue"),
    };
    assert!(report.applied);
    assert_eq!(report.strategy, "sliding");
    assert_eq!(report.kept, expected.kept);
    assert_eq!(report.dropped, expected.dropped);
}

/// A zero threshold always applies a non-`off` policy, even to a tiny request.
#[test]
fn optimizer_with_a_zero_threshold_always_applies() {
    let mut context = assistant_then_user();
    let mut request = request_for(&context);
    let mut optimizer = ContextOptimizer::new(Policy::Sliding { keep: 1 }, 0, None);
    let chat = RecordingChat::default();

    let outcome = optimizer.before_llm(&mut context, &mut request, &chat);

    let report = match outcome.effect {
        HookEffect::Continue { report } => report.expect("a report is always returned"),
        _ => panic!("expected the optimizer to continue"),
    };
    assert!(report.applied);
    assert_eq!(
        request.contents,
        build_request(&context, &Policy::Sliding { keep: 1 }).contents
    );
}

/// `off` never applies, even at a zero threshold, and never mutates.
#[test]
fn optimizer_off_never_applies() {
    let mut context = two_rounds();
    let mut request = request_for(&context);
    let mut optimizer = ContextOptimizer::new(Policy::Off, 0, None);
    let chat = RecordingChat::default();

    let outcome = optimizer.before_llm(&mut context, &mut request, &chat);

    assert_eq!(request.contents, everything(&context));
    let report = match outcome.effect {
        HookEffect::Continue { report } => report.expect("a report is always returned"),
        _ => panic!("expected the optimizer to continue"),
    };
    assert!(!report.applied);
    assert_eq!(report.strategy, "off");
    assert_eq!(report.kept, groups(&everything(&context)).len());
}

/// The memoized build is reused for the same log length, policy and threshold:
/// a second call over an unchanged log does not re-summarize, so the provider
/// sees only the first call's request.
#[test]
fn optimizer_reuses_the_cached_build_for_the_same_key() {
    let mut context = round_then_answer();
    let chat = RecordingChat::default();
    let mut optimizer = ContextOptimizer::new(Policy::Summarize, 0, None);

    let mut first_request = request_for(&context);
    let first = optimizer.before_llm(&mut context, &mut first_request, &chat);
    let first_report = match first.effect {
        HookEffect::Continue { report } => report.expect("a report is always returned"),
        _ => panic!("expected the optimizer to continue"),
    };
    assert!(first_report.applied);
    assert_eq!(chat.requests.borrow().len(), 1, "no summary was requested");

    // The same log length rebuilds to the same report without a second summary
    // call, which is the cache hit this pins.
    let mut second_request = request_for(&context);
    let second = optimizer.before_llm(&mut context, &mut second_request, &chat);
    let second_report = match second.effect {
        HookEffect::Continue { report } => report.expect("a report is always returned"),
        _ => panic!("expected the optimizer to continue"),
    };
    assert!(second_report.applied);
    assert_eq!(
        chat.requests.borrow().len(),
        1,
        "the cache hit re-summarized"
    );
    assert_eq!(first_request.contents, second_request.contents);
}

#[test]
fn prepare_summary_starts_at_the_preserved_prefix() {
    let mut context = round_then_answer();
    let chat = RecordingChat::default();

    let usage = prepare_summary(&chat, "m", &mut context, &Policy::Summarize)
        .expect("the scripted summarizer succeeds");

    assert_eq!(
        usage,
        Some(Usage {
            prompt_tokens: 7,
            completion_tokens: 3,
        })
    );

    let requests = chat.requests.borrow();
    assert_eq!(requests.len(), 1);

    let prompt = requests[0].messages[1]
        .content
        .as_deref()
        .expect("the summarizer prompt is text");

    // The transcript is the middle: it starts after the user turn and stops at
    // the kept tail.
    assert!(
        prompt.starts_with("Conversation:\nassistant: Computing."),
        "prompt: {prompt:?}"
    );
    assert!(
        prompt.contains("tool: 42"),
        "the middle's tool result is missing: {prompt:?}"
    );
    assert!(
        !prompt.contains("What is 6*7?"),
        "the preserved user turn was summarized: {prompt:?}"
    );

    // The summary covers through the middle; the next request keeps the prefix
    // and the tail on either side of it.
    assert_eq!(context.state().get("context.covered"), Some(&json!(4)));
    assert_eq!(
        context.state().get("context.summary"),
        Some(&Value::String("the middle, summarized".to_owned()))
    );
}

#[test]
fn prepare_summary_previews_long_messages_and_tool_results() {
    let mut context = context(vec![
        vec![message(MessageRole::User, "What is 7*6?")],
        vec![
            message(MessageRole::Assistant, &"a".repeat(600)),
            tool_call("call_1", "calculator", json!({"expression": "7*6"})),
        ],
        vec![tool_result("call_1", "calculator", &[&"b".repeat(300)])],
        vec![message(MessageRole::Assistant, "The answer is 42.")],
    ]);
    let chat = RecordingChat::default();

    prepare_summary(&chat, "m", &mut context, &Policy::Summarize)
        .expect("the scripted summarizer succeeds");

    let requests = chat.requests.borrow();
    assert_eq!(requests.len(), 1);

    let prompt = requests[0].messages[1]
        .content
        .as_deref()
        .expect("the summarizer prompt is text");

    assert!(
        prompt.contains(&format!("assistant: {}", "a".repeat(499) + "…")),
        "the long assistant message is not capped at 500 chars: {prompt:?}"
    );
    assert!(
        prompt.contains(&format!("tool: {}", "b".repeat(199) + "…")),
        "the long tool result is not capped at 200 chars: {prompt:?}"
    );
    assert!(
        prompt.contains("calculator({\"expression\":\"7*6\"})"),
        "the tool-call arguments are missing: {prompt:?}"
    );
    assert!(
        !prompt.contains("The answer is 42."),
        "the preserved tail was summarized: {prompt:?}"
    );
    assert!(
        !prompt.contains(&"a".repeat(500)),
        "the long assistant message was sent uncut: {prompt:?}"
    );
    assert!(
        !prompt.contains(&"b".repeat(200)),
        "the long tool result was sent uncut: {prompt:?}"
    );
    assert!(
        !prompt.contains(&"a".repeat(600)),
        "the full assistant message was sent verbatim: {prompt:?}"
    );
    assert!(
        !prompt.contains(&"b".repeat(300)),
        "the full tool result was sent verbatim: {prompt:?}"
    );
}

/// A summarizer that answers with no text fails without caching: the spent
/// usage is carried on the error, and neither state key is written.
struct EmptySummaryChat;

impl Chat for EmptySummaryChat {
    fn complete(&self, _request: &ChatRequest) -> LlmResponse {
        LlmResponse {
            content: Vec::new(),
            usage: Usage {
                prompt_tokens: 9,
                completion_tokens: 4,
            },
            finish_reason: Some("stop".to_owned()),
            error: None,
        }
    }
}

#[test]
fn prepare_summary_failure_carries_the_spent_usage() {
    let mut context = round_then_answer();
    let chat = EmptySummaryChat;

    let error = prepare_summary(&chat, "m", &mut context, &Policy::Summarize)
        .expect_err("a summary with no text must fail");

    assert_eq!(
        error,
        SummaryError {
            error: ProviderError::Malformed {
                message: "the summarizer returned no text".to_owned(),
            },
            usage: Usage {
                prompt_tokens: 9,
                completion_tokens: 4,
            },
        }
    );
    assert!(context.state().get("context.summary").is_none());
    assert!(context.state().get("context.covered").is_none());

    let mut optimizer = ContextOptimizer::new(Policy::Summarize, 0, None);
    let mut request = request_for(&context);
    let outcome = optimizer.before_llm(&mut context, &mut request, &chat);

    assert_eq!(
        outcome.usage,
        Usage {
            prompt_tokens: 9,
            completion_tokens: 4,
        }
    );
    match outcome.effect {
        HookEffect::Failed(ProviderError::Malformed { message }) => {
            assert_eq!(message, "the summarizer returned no text");
        }
        _ => panic!("expected the optimizer to fail the run"),
    }
}

#[test]
fn build_request_is_pure_and_leaves_the_log_unchanged() {
    let mut context = two_rounds();
    context.set_state("context.summary", Value::String("first round".to_owned()));
    context.set_state("context.covered", json!(4));

    let before: Vec<u64> = context.events().iter().map(|event| event.seq).collect();

    for policy in [
        Policy::Off,
        Policy::Sliding { keep: 2 },
        Policy::Compact,
        Policy::Summarize,
        Policy::Hierarchical { recent: 3 },
    ] {
        let first = build_request(&context, &policy);
        let second = build_request(&context, &policy);

        assert_eq!(first.contents, second.contents, "policy {policy:?}");
        assert_eq!(first.strategy, second.strategy, "policy {policy:?}");
        assert_eq!(first.kept, second.kept, "policy {policy:?}");
        assert_eq!(first.dropped, second.dropped, "policy {policy:?}");
        assert_eq!(
            context.events().len(),
            before.len(),
            "policy {policy:?} changed the event count"
        );
        assert_eq!(
            context
                .events()
                .iter()
                .map(|event| event.seq)
                .collect::<Vec<u64>>(),
            before,
            "policy {policy:?} changed the sequence"
        );
    }

    // The seeded cache is the input, not a side effect of building a request.
    assert_eq!(
        context.state().get("context.summary"),
        Some(&Value::String("first round".to_owned()))
    );
}

#[test]
fn estimate_tokens_counts_characters_and_tool_definitions() {
    let empty = ChatRequest {
        model: "m".to_owned(),
        messages: Vec::new(),
        tools: Vec::new(),
        tool_choice: None,
    };
    assert_eq!(estimate_tokens(&empty), 0);

    let four = request_with(vec![wire_message("user", Some("abcd"))], Vec::new());
    assert_eq!(estimate_tokens(&four), 1, "four characters is one token");

    let five = request_with(vec![wire_message("user", Some("abcde"))], Vec::new());
    assert_eq!(estimate_tokens(&five), 2, "five characters rounds up");

    // `{"a":1}` is seven characters, so the tool definition alone is two.
    let with_tool = request_with(Vec::new(), vec![json!({"a": 1})]);
    assert_eq!(estimate_tokens(&with_tool), 2);

    let combined = request_with(
        vec![wire_message("user", Some("abc"))],
        vec![json!({"a": 1})],
    );
    assert_eq!(
        estimate_tokens(&combined),
        3,
        "3 + 7 characters rounds to 3"
    );

    let saturated = request_with(vec![wire_message("user", Some(&"x".repeat(5)))], Vec::new());
    assert_eq!(estimate_tokens(&saturated), 2);
}

#[test]
fn estimate_tokens_counts_call_ids_names_and_arguments() {
    let call = kennel::llm::ToolCall {
        id: "call_1".to_owned(),
        kind: "function".to_owned(),
        function: kennel::llm::FunctionCall {
            name: "calculator".to_owned(),
            arguments: "{\"expression\":\"1+1\"}".to_owned(),
        },
    };
    let message = Message {
        role: "assistant".to_owned(),
        content: None,
        tool_calls: Some(vec![call]),
        tool_call_id: None,
    };
    let wire = request_with(vec![message], Vec::new());

    // The call name (10) and arguments (20) are 30 characters, which rounds
    // to 8. The call id is not part of the estimate.
    assert_eq!(estimate_tokens(&wire), 8);
}

fn everything(context: &ExecutionContext) -> Vec<ContentItem> {
    context.contents()
}

fn wire_message(role: &str, content: Option<&str>) -> Message {
    Message {
        role: role.to_owned(),
        content: content.map(str::to_owned),
        tool_calls: None,
        tool_call_id: None,
    }
}

fn request_with(messages: Vec<Message>, tools: Vec<Value>) -> ChatRequest {
    ChatRequest {
        model: "m".to_owned(),
        messages,
        tools,
        tool_choice: None,
    }
}
