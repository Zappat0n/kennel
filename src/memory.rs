//! Context strategies: which part of the log one request carries.
//!
//! [`build_request`] is pure. It reads a context and a policy and returns the
//! content items to send; it never appends, rewrites or removes an event, so the
//! log a caller folds afterwards is the log it passed in. [`ContextOptimizer`]
//! wraps a policy as the loop's [`BeforeLlm`] hook: it measures the request the
//! loop built, and only when the estimate clears a threshold does it swap the
//! contents for what [`build_request`] selects. [`prepare_summary`] is the one
//! step that needs a provider: the optimizer calls it before [`build_request`],
//! it caches the summary text and the covered item index in the context's state,
//! and the request then reads that cache. The log is still untouched.
//!
//! Counts are wire messages, the same messages [`crate::request::LlmRequest`]
//! renders, not log events and not content items. The instruction message is the
//! agent's, not the policy's, so it is counted by the trace and not here:
//! `kept + dropped` is the number of messages the log would have produced on its
//! own.
//!
//! Every strategy preserves the first user turn verbatim: the user's original
//! question is never cut or summarized away. The sliding window and the summary
//! window both start after it, so a request built from a log with a user message
//! can never be empty.

use std::collections::BTreeMap;
use std::fmt;

use serde_json::{Value, json};

use crate::agent::{BeforeLlm, BeforeLlmOutcome, ContextReport, HookEffect};
use crate::context::{ContentItem, ExecutionContext, MessageRole};
use crate::llm::{Chat, ChatRequest, Message, ProviderError, Usage};
use crate::request::{LlmRequest, estimate_tokens, groups};

/// The cache key holding the summary of the covered prefix.
const SUMMARY_KEY: &str = "context.summary";
/// The cache key holding the item index that summary covers.
const COVERED_KEY: &str = "context.covered";

/// What the summarizer is told to do. Its behaviour is part of the request, so
/// the end-to-end mock matches this text.
const SUMMARIZER_INSTRUCTION: &str = "You summarize an agent's conversation so it can continue with \
less context. Preserve facts, decisions, tool results and open tasks. Reply with the summary only.";

/// Per-message preview cap the summarizer prompt uses, mirroring "Build an AI
/// Agent (From Scratch)" Listing 6.6 (p. 164). A summarizer that re-sends the
/// whole middle can exceed the provider window, so each message is previewed.
const MAX_MESSAGE_PREVIEW_CHARS: usize = 500;
/// Per-tool-result preview cap the summarizer prompt uses, mirroring "Build an
/// AI Agent (From Scratch)" Listing 6.6 (p. 164). A summarizer that re-sends
/// the whole middle can exceed the provider window, so each tool result is
/// previewed more tightly than other messages.
const MAX_TOOL_RESULT_PREVIEW_CHARS: usize = 200;

/// How much of the log one request carries.
///
/// Every variant is a complete policy, never a modifier: `off` is the full log,
/// and the four strategies each decide their own slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Policy {
    /// The whole log. The default.
    Off,
    /// The trailing `keep` wire messages, with a leading cut-off tool result
    /// dropped rather than left orphaned. The first user turn is preserved
    /// whole ahead of the window, so the question is never dropped.
    Sliding { keep: usize },
    /// Every tool result before the newest assistant turn replaced by a short
    /// per-tool reference; every message is still sent.
    Compact,
    /// The middle of the log — everything between the first user turn and the
    /// newest assistant turn — replaced by one summary message.
    Summarize,
    /// The trailing `recent` wire messages kept whole, the first user turn
    /// preserved ahead of them, and the middle between the two replaced by one
    /// summary message.
    Hierarchical { recent: usize },
}

/// Why a policy string is not valid. The message names the rejected value, so a
/// typo in `--context` is readable without the diagram.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PolicyError {
    pub message: String,
}

impl fmt::Display for PolicyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for PolicyError {}

impl Policy {
    /// Parses the one grammar `--context` accepts: `off`, `sliding:N`,
    /// `compact`, `summarize` or `hierarchical:N`, with `N` a positive count.
    /// `compact` and `summarize` take no argument, so `compact:1` is invalid
    /// rather than ignored.
    pub fn parse(value: &str) -> Result<Policy, PolicyError> {
        match value {
            "off" => Ok(Policy::Off),
            "compact" => Ok(Policy::Compact),
            "summarize" => Ok(Policy::Summarize),
            _ => {
                let (strategy, count) = value.split_once(':').ok_or_else(|| invalid(value))?;
                let count = count
                    .parse::<usize>()
                    .ok()
                    .filter(|count| *count >= 1)
                    .ok_or_else(|| invalid(value))?;

                match strategy {
                    "sliding" => Ok(Policy::Sliding { keep: count }),
                    "hierarchical" => Ok(Policy::Hierarchical { recent: count }),
                    _ => Err(invalid(value)),
                }
            }
        }
    }

    /// The name the trace prints.
    pub fn name(&self) -> &'static str {
        match self {
            Policy::Off => "off",
            Policy::Sliding { .. } => "sliding",
            Policy::Compact => "compact",
            Policy::Summarize => "summarize",
            Policy::Hierarchical { .. } => "hierarchical",
        }
    }

    /// Whether the strategy replaces a prefix with a summary, and so needs one
    /// provider call before the request is built.
    pub fn needs_summary(&self) -> bool {
        matches!(self, Policy::Summarize | Policy::Hierarchical { .. })
    }
}

/// The request one policy selects: the items to send, the strategy to report,
/// and how the log's own wire messages were divided.
///
/// `kept + dropped` is the number of wire messages the full log would have
/// produced, which is what makes the two counts comparable across strategies.
/// For [`Policy::Compact`] nothing is removed, so `dropped` counts results whose
/// original content was replaced by a reference while every message is still
/// sent; for the two summary policies `dropped` counts the messages the one
/// summary message replaces.
#[derive(Clone)]
pub struct Built {
    pub contents: Vec<ContentItem>,
    pub strategy: &'static str,
    pub kept: usize,
    pub dropped: usize,
}

/// The request one policy selects. Pure: the context is read, never changed.
pub fn build_request(context: &ExecutionContext, policy: &Policy) -> Built {
    let contents = context.contents();
    let total = groups(&contents).len();

    match policy {
        Policy::Off => Built {
            contents,
            strategy: policy.name(),
            kept: total,
            dropped: 0,
        },
        Policy::Sliding { keep } => sliding(contents, total, *keep),
        Policy::Compact => compact(contents, total),
        Policy::Summarize | Policy::Hierarchical { .. } => {
            let window = summary_window(&contents, policy);
            let summary = cached_summary(context);

            with_summary(contents, total, window, policy.name(), summary.as_deref())
        }
    }
}

/// The context hook the loop installs: a policy applied only once a request is
/// estimated to be large enough to be worth narrowing.
///
/// It implements [`BeforeLlm`], so the loop knows nothing about policies: the
/// hook reads the request the loop built from the full log; `off` returns
/// immediately without estimating, while every other policy measures the
/// request and — only when the estimate clears the threshold — replaces the
/// request's contents with what [`build_request`] selects. The log itself is never
/// changed; a summary policy caches its text in the context's state and the
/// next request is built from that.
///
/// The built result is memoized for one key — the log length, the policy and
/// the threshold — so two hooks in one step (or a repeated step over an
/// unchanged log) do not rebuild or re-summarize.
pub struct ContextOptimizer {
    policy: Policy,
    threshold: u32,
    /// The model the summarizer call uses; absent means the request's own model.
    model: Option<String>,
    cache: Option<CachedBuild>,
}

impl ContextOptimizer {
    pub fn new(policy: Policy, threshold: u32, model: Option<String>) -> Self {
        ContextOptimizer {
            policy,
            threshold,
            model,
            cache: None,
        }
    }
}

/// One memoized [`Built`] and the key it was built for.
struct CachedBuild {
    events: usize,
    policy: Policy,
    threshold: u32,
    built: Built,
}

impl BeforeLlm for ContextOptimizer {
    fn before_llm(
        &mut self,
        context: &mut ExecutionContext,
        request: &mut LlmRequest,
        chat: &dyn Chat,
    ) -> BeforeLlmOutcome {
        if self.policy == Policy::Off {
            return BeforeLlmOutcome {
                usage: Usage::default(),
                effect: HookEffect::Continue {
                    report: Some(ContextReport {
                        strategy: self.policy.name(),
                        applied: false,
                        kept: groups(&request.contents).len(),
                        dropped: 0,
                        threshold: self.threshold,
                    }),
                },
            };
        }

        let full_est = estimate_tokens(&request.wire());

        if full_est < self.threshold {
            return BeforeLlmOutcome {
                usage: Usage::default(),
                effect: HookEffect::Continue {
                    report: Some(ContextReport {
                        strategy: self.policy.name(),
                        applied: false,
                        kept: groups(&request.contents).len(),
                        dropped: 0,
                        threshold: self.threshold,
                    }),
                },
            };
        }

        let events = context.events().len();
        let cached = self.cache.as_ref().and_then(|cached| {
            (cached.events == events
                && cached.policy == self.policy
                && cached.threshold == self.threshold)
                .then(|| cached.built.clone())
        });

        // The summarizer's own call is provider work this hook did, and only a
        // fresh summary spends it; a cache hit spends nothing.
        let mut usage = Usage::default();

        let built = match cached {
            Some(built) => built,
            None => {
                if self.policy.needs_summary() {
                    let model = self.model.as_deref().unwrap_or(request.model.as_str());

                    match prepare_summary(chat, model, context, &self.policy) {
                        Ok(spent) => usage = spent.unwrap_or_default(),
                        Err(failure) => {
                            return BeforeLlmOutcome {
                                usage: failure.usage,
                                effect: HookEffect::Failed(failure.error),
                            };
                        }
                    }
                }

                let built = build_request(context, &self.policy);

                self.cache = Some(CachedBuild {
                    events,
                    policy: self.policy,
                    threshold: self.threshold,
                    built: built.clone(),
                });

                built
            }
        };

        request.contents = built.contents.clone();

        BeforeLlmOutcome {
            usage,
            effect: HookEffect::Continue {
                report: Some(ContextReport {
                    strategy: built.strategy,
                    applied: true,
                    kept: built.kept,
                    dropped: built.dropped,
                    threshold: self.threshold,
                }),
            },
        }
    }
}

/// A summarizer call that failed, with whatever that attempt spent.
#[derive(Debug, PartialEq, Eq)]
pub struct SummaryError {
    pub error: ProviderError,
    pub usage: Usage,
}

/// Summarizes the middle the policy is about to replace — the gap between the
/// preserved prefix and the kept tail — if it has grown since the last summary,
/// and caches the text with the item index it covers.
///
/// The policy and [`build_request`] share [`summary_window`], so the middle this
/// call summarizes is exactly the middle the next request replaces. The first
/// user turn is never part of it. `Ok(None)` means there is nothing new to
/// summarize: the middle is empty, or it is already covered. A provider failure
/// is returned as a [`SummaryError`] carrying the attempt's spent [`Usage`]
/// — including a response with no usable text — rather than cached, so a
/// failed summary never leaves a request believing a middle is covered while
/// the caller can still charge the spend to the run.
pub fn prepare_summary(
    chat: &dyn Chat,
    model: &str,
    context: &mut ExecutionContext,
    policy: &Policy,
) -> Result<Option<Usage>, SummaryError> {
    let contents = context.contents();

    let Some((prefix_end, tail_start)) = summary_window(&contents, policy) else {
        return Ok(None);
    };

    if tail_start <= prefix_end {
        return Ok(None);
    }

    // The transcript starts no earlier than the preserved prefix: a cached
    // covered index cannot pull the user turn into the middle a summary repeats.
    let covered = covered_index(context).max(prefix_end);

    if covered >= tail_start {
        return Ok(None);
    }

    // The prior summary is only useful when it covers something still replaced:
    // if it ends at the preserved prefix, carrying it forward would repeat what
    // the next request now sends verbatim.
    let prior = cached_summary(context).filter(|_| covered > prefix_end);
    let transcript = transcript(&contents[covered..tail_start], model);
    let prompt = match &prior {
        Some(prior) => format!("Existing summary:\n{prior}\n\nNew conversation:\n{transcript}"),
        None => format!("Conversation:\n{transcript}"),
    };
    let request = ChatRequest {
        model: model.to_owned(),
        messages: vec![
            Message {
                role: "system".to_owned(),
                content: Some(SUMMARIZER_INSTRUCTION.to_owned()),
                tool_calls: None,
                tool_call_id: None,
            },
            Message {
                role: "user".to_owned(),
                content: Some(prompt),
                tool_calls: None,
                tool_call_id: None,
            },
        ],
        tools: Vec::new(),
        tool_choice: None,
    };

    let response = chat.complete(&request);

    if let Some(error) = response.error {
        return Err(SummaryError {
            error,
            usage: response.usage,
        });
    }

    let summary = response.content.iter().find_map(|item| match item {
        ContentItem::Message {
            role: MessageRole::Assistant,
            content,
        } if !content.trim().is_empty() => Some(content.trim().to_owned()),
        _ => None,
    });

    let Some(summary) = summary else {
        return Err(SummaryError {
            error: ProviderError::Malformed {
                message: "the summarizer returned no text".to_owned(),
            },
            usage: response.usage,
        });
    };

    context.set_state(SUMMARY_KEY, Value::String(summary));
    context.set_state(COVERED_KEY, json!(tail_start as u64));

    Ok(Some(response.usage))
}

/// The trailing window after the preserved prefix, repaired at its left edge.
///
/// The first user turn and everything before it are preserved whole; only the
/// groups after the prefix compete for the `keep` window, so the question is
/// never dropped. Within that tail a tool result whose assistant call fell
/// outside the window is not a message a provider accepts: it names a call the
/// request no longer carries. Such a leading result is dropped and counted with
/// the rest, and the same rule is repeated because dropping one exposes the next.
fn sliding(contents: Vec<ContentItem>, total: usize, keep: usize) -> Built {
    let ranges = groups(&contents);
    let prefix_end = preserve_prefix_end(&contents);
    let prefix_groups = ranges
        .iter()
        .filter(|range| range.end <= prefix_end)
        .count();
    let tail_groups = ranges.len() - prefix_groups;
    let mut window = prefix_groups + tail_groups.saturating_sub(keep);

    while window < ranges.len() && is_tool_result(&contents[ranges[window].start]) {
        window += 1;
    }

    let window_start = ranges
        .get(window)
        .map_or(contents.len(), |range| range.start);
    let kept = prefix_groups + (ranges.len() - window);

    Built {
        contents: contents[..prefix_end]
            .iter()
            .chain(contents[window_start..].iter())
            .cloned()
            .collect(),
        strategy: Policy::Sliding { keep }.name(),
        kept,
        dropped: total - kept,
    }
}

/// Every tool result before the newest assistant message replaced by a short
/// reference chosen by tool name, so the message list is unchanged and only its
/// contents shrink.
///
/// The newest turn's results stay whole — they are what the model is about to
/// answer from — and a tool whose result is not a large payload is left alone:
/// `calculator`, `current_time`, `delete_file`, `unzip_file` and any unknown or
/// MCP tool keep their original text. The reference reads the call's own
/// arguments, the one carrying the same `tool_call_id`, so a re-read names the
/// same path. A call whose argument is absent renders `unknown`.
///
/// `dropped` counts the results whose content was not carried whole; every
/// message still goes out.
fn compact(contents: Vec<ContentItem>, total: usize) -> Built {
    let call_args: BTreeMap<&str, &Value> = contents
        .iter()
        .filter_map(|item| match item {
            ContentItem::ToolCall {
                tool_call_id,
                arguments,
                ..
            } => Some((tool_call_id.as_str(), arguments)),
            _ => None,
        })
        .collect();
    let newest_assistant = contents.iter().rposition(|item| {
        matches!(
            item,
            ContentItem::Message {
                role: MessageRole::Assistant,
                ..
            }
        )
    });
    let mut compacted = 0;
    let mut kept = Vec::with_capacity(contents.len());

    for (index, item) in contents.iter().enumerate() {
        match item {
            ContentItem::ToolResult {
                tool_call_id,
                name,
                status,
                ..
            } if newest_assistant.is_none_or(|assistant| index < assistant) => {
                match reference(name, call_args.get(tool_call_id.as_str()).copied()) {
                    Some(reference) => {
                        compacted += 1;

                        kept.push(ContentItem::ToolResult {
                            tool_call_id: tool_call_id.clone(),
                            name: name.clone(),
                            status: *status,
                            content: vec![reference],
                        });
                    }
                    None => kept.push(item.clone()),
                }
            }
            other => kept.push(other.clone()),
        }
    }

    Built {
        contents: kept,
        strategy: Policy::Compact.name(),
        kept: total - compacted,
        dropped: compacted,
    }
}

/// The line a compacted result carries, or `None` when the tool's output is not
/// a large payload worth replacing. The four that are: file reads, directory
/// listings, fetches and knowledge-base searches.
fn reference(name: &str, arguments: Option<&Value>) -> Option<String> {
    match name {
        "read_file" => Some(format!(
            "File content from '{}'. Re-read if needed.",
            argument(arguments, "path")
        )),
        "list_files" => Some(format!(
            "Directory listing for '{}'. Re-list if needed.",
            argument(arguments, "path")
        )),
        "http_fetch" => Some(format!(
            "Fetch result for '{}'. Re-fetch if needed.",
            argument(arguments, "url")
        )),
        "search_knowledge" => Some(format!(
            "Search results processed. Query: '{}'. Re-search if needed.",
            argument(arguments, "query")
        )),
        _ => None,
    }
}

/// One string field of a call's arguments, or `unknown` when the call is absent
/// or the field is not a string.
fn argument(arguments: Option<&Value>, key: &str) -> String {
    arguments
        .and_then(|arguments| arguments.get(key))
        .and_then(Value::as_str)
        .unwrap_or("unknown")
        .to_owned()
}

/// The summary policies' one shape: the preserved prefix, one summary message,
/// then the kept tail — or the full log when there is no summary to insert.
///
/// `dropped` counts the messages in the summarized middle; the summary message
/// itself is additional, which the trace's `messages` count includes. An empty
/// middle (`tail_start <= prefix_end`) keeps everything, because there is
/// nothing to stand in for, and a summary would only duplicate the log.
fn with_summary(
    contents: Vec<ContentItem>,
    total: usize,
    window: Option<(usize, usize)>,
    strategy: &'static str,
    summary: Option<&str>,
) -> Built {
    let (Some(summary), Some((prefix_end, tail_start))) = (summary, window) else {
        return Built {
            contents,
            strategy,
            kept: total,
            dropped: 0,
        };
    };

    if tail_start <= prefix_end {
        return Built {
            contents,
            strategy,
            kept: total,
            dropped: 0,
        };
    }

    let kept = groups(&contents[..prefix_end]).len() + groups(&contents[tail_start..]).len();
    let mut items = Vec::with_capacity(contents.len() - (tail_start - prefix_end) + 1);

    items.extend(contents[..prefix_end].iter().cloned());
    items.push(ContentItem::Message {
        role: MessageRole::System,
        content: format!("Summary of the earlier conversation:\n{summary}"),
    });
    items.extend(contents[tail_start..].iter().cloned());

    Built {
        contents: items,
        strategy,
        kept,
        dropped: total - kept,
    }
}

/// The two boundaries a summary policy works between: the preserved prefix
/// `[0..prefix_end)` and the kept tail `[tail_start..]`. The middle between them
/// is what the summary replaces.
///
/// `None` when the policy does not summarize. `tail_start <= prefix_end` means
/// there is nothing to summarize, and both callers treat that as "no summary".
fn summary_window(contents: &[ContentItem], policy: &Policy) -> Option<(usize, usize)> {
    match policy {
        Policy::Summarize => Some((
            preserve_prefix_end(contents),
            last_assistant_message_start(contents),
        )),
        Policy::Hierarchical { recent } => {
            let prefix_end = preserve_prefix_end(contents);

            Some((
                prefix_end,
                hierarchical_cutoff(contents, *recent).max(prefix_end),
            ))
        }
        Policy::Off | Policy::Sliding { .. } | Policy::Compact => None,
    }
}

/// The item index just past the first user turn, or zero when the log has none.
///
/// The prefix is the first group whose first item is a user message, taken
/// whole: everything a policy removes starts after it, so the user's original
/// question is sent verbatim under every strategy.
fn preserve_prefix_end(contents: &[ContentItem]) -> usize {
    groups(contents)
        .iter()
        .find(|range| {
            matches!(
                contents.get(range.start),
                Some(ContentItem::Message {
                    role: MessageRole::User,
                    ..
                })
            )
        })
        .map_or(0, |range| range.end)
}

/// The start of the newest group that begins with an assistant message. A bare
/// tool-call turn has no message of its own, so it never moves the cutoff.
fn last_assistant_message_start(contents: &[ContentItem]) -> usize {
    let ranges = groups(contents);

    ranges
        .iter()
        .rev()
        .find(|range| {
            matches!(
                contents.get(range.start),
                Some(ContentItem::Message {
                    role: MessageRole::Assistant,
                    ..
                })
            )
        })
        .map_or(0, |range| range.start)
}

/// The start of the last `recent` groups, moved forward past leading tool
/// results: their calls are covered by the summary rather than kept.
fn hierarchical_cutoff(contents: &[ContentItem], recent: usize) -> usize {
    let ranges = groups(contents);
    let mut start = ranges.len().saturating_sub(recent);

    while start < ranges.len() && is_tool_result(&contents[ranges[start].start]) {
        start += 1;
    }

    ranges
        .get(start)
        .map_or(contents.len(), |range| range.start)
}

/// Previews `text` at `max_chars` characters, counting the trailing ellipsis
/// inside the cap. Returns short text unchanged; longer text keeps its shape
/// (whitespace and newlines are preserved) truncated to `max_chars - 1`
/// characters plus `'…'`. A zero cap still yields `"…"` rather than panicking.
fn preview(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_owned();
    }

    if max_chars == 0 {
        return "…".to_owned();
    }

    let kept: String = text.chars().take(max_chars - 1).collect();

    format!("{kept}…")
}

/// One wire message rendered as the line the summarizer reads: the role and its
/// content, then the calls it made. A message that carried both is two lines.
fn transcript(contents: &[ContentItem], model: &str) -> String {
    let request = LlmRequest::new(model, contents.to_vec());

    request
        .wire()
        .messages
        .iter()
        .map(render_message)
        .collect::<Vec<String>>()
        .join("\n")
}

fn render_message(message: &Message) -> String {
    let mut lines = Vec::new();

    if let Some(content) = &message.content {
        let capped = if message.role == "tool" {
            preview(content, MAX_TOOL_RESULT_PREVIEW_CHARS)
        } else {
            preview(content, MAX_MESSAGE_PREVIEW_CHARS)
        };

        lines.push(format!("{}: {capped}", message.role));
    }

    if let Some(calls) = &message.tool_calls {
        let rendered: Vec<String> = calls
            .iter()
            .map(|call| format!("{}({})", call.function.name, call.function.arguments))
            .collect();

        lines.push(format!("assistant calls: {}", rendered.join(", ")));
    }

    lines.join("\n")
}

fn cached_summary(context: &ExecutionContext) -> Option<String> {
    match context.state().get(SUMMARY_KEY) {
        Some(Value::String(summary)) => Some(summary.clone()),
        _ => None,
    }
}

fn covered_index(context: &ExecutionContext) -> usize {
    match context.state().get(COVERED_KEY) {
        Some(Value::Number(index)) => index
            .as_u64()
            .map_or(0, |index| usize::try_from(index).unwrap_or(usize::MAX)),
        _ => 0,
    }
}

fn is_tool_result(item: &ContentItem) -> bool {
    matches!(item, ContentItem::ToolResult { .. })
}

fn invalid(value: &str) -> PolicyError {
    PolicyError {
        message: format!(
            "invalid context policy '{value}': expected off, sliding:N, compact, summarize or \
             hierarchical:N with N >= 1"
        ),
    }
}
