//! The run's event log and the fold that rebuilds a run from it.
//!
//! The log is append-only: [`ExecutionContext::events`] is the only read access
//! and it hands out `&[Event]`, there is no mutable accessor and no removal, so
//! an event that was appended cannot be changed afterwards. [`Event::seq`] is
//! allocated from the log length, so the sequence has no gaps.
//!
//! One event carries a list of [`ContentItem`]s. A response event holds a
//! `Message` and, when the model asked for tools, its `ToolCall`s; the tool
//! results are a second agent-authored event in the same step. The step and the
//! final result are therefore derived from the log rather than stored, so a live
//! context and a fold of its own log agree by construction (FR-202).
//!
//! The wire message in [`crate::llm`] is a provider detail; this module's
//! content items are the log. They are deliberately separate types and may
//! diverge: the log records what happened, the wire carries what to send.

use std::collections::BTreeMap;
use std::fmt;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Who produced an event. The user's input is `user`; everything the agent
/// records — its response and the tool results — is `agent`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Author {
    User,
    Agent,
}

impl fmt::Display for Author {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(match self {
            Author::User => "user",
            Author::Agent => "agent",
        })
    }
}

/// The speaker of a [`ContentItem::Message`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MessageRole {
    System,
    User,
    Assistant,
}

/// How a tool call ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ToolStatus {
    Success,
    Error,
}

impl fmt::Display for ToolStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            ToolStatus::Success => "success",
            ToolStatus::Error => "error",
        })
    }
}

/// One item inside an event. The `type` tag is what makes the log
/// self-describing on disk, so a recorded run can be read without a schema.
///
/// `ToolResult::content` holds the tool's output strings, not nested content
/// items: a tool returns text, and nesting would let a result grow the log
/// without bound.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentItem {
    Message {
        role: MessageRole,
        content: String,
    },
    ToolCall {
        tool_call_id: String,
        name: String,
        arguments: Value,
    },
    ToolResult {
        tool_call_id: String,
        name: String,
        status: ToolStatus,
        content: Vec<String>,
    },
}

/// One entry in a run's log.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Event {
    pub id: String,
    pub run_id: String,
    pub seq: u64,
    pub author: Author,
    pub at: DateTime<Utc>,
    pub content: Vec<ContentItem>,
}

impl Event {
    /// One line per content item, all carrying this event's sequence number and
    /// author. An event with several items is several lines, so the renderer
    /// never hides one of them.
    pub fn lines(&self) -> Vec<String> {
        self.content
            .iter()
            .map(|item| format!("{} {:<10}{}", self.seq, self.author, render(item)))
            .collect()
    }
}

fn render(content: &ContentItem) -> String {
    match content {
        ContentItem::Message { .. } => "message".to_owned(),
        ContentItem::ToolCall {
            name, arguments, ..
        } => format!("tool_call {name} {arguments}"),
        ContentItem::ToolResult {
            name,
            status,
            content,
            ..
        } => format!("tool_result {name} {status} {}", content.join(", ")),
    }
}

/// Why a recorded log cannot be folded. Every variant names the event that broke
/// the sequence, so a bad fixture points at its own line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ContextError {
    SeqGap {
        expected: u64,
        found: u64,
    },
    SeqDuplicate {
        seq: u64,
    },
    MixedRunId {
        seq: u64,
        expected: String,
        found: String,
    },
}

impl fmt::Display for ContextError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ContextError::SeqGap { expected, found } => {
                write!(
                    f,
                    "event log has a gap: expected seq {expected}, found {found}"
                )
            }
            ContextError::SeqDuplicate { seq } => {
                write!(f, "event log repeats seq {seq}")
            }
            ContextError::MixedRunId {
                seq,
                expected,
                found,
            } => write!(
                f,
                "event seq {seq} belongs to run '{found}', expected '{expected}'"
            ),
        }
    }
}

impl std::error::Error for ContextError {}

/// The fold of a run's events: the log plus the state it carries.
pub struct ExecutionContext {
    run_id: String,
    events: Vec<Event>,
    state: BTreeMap<String, Value>,
}

impl ExecutionContext {
    /// A context with an empty log. An event appended here is numbered 1.
    pub fn new(run_id: impl Into<String>) -> Self {
        ExecutionContext {
            run_id: run_id.into(),
            events: Vec::new(),
            state: BTreeMap::new(),
        }
    }

    pub fn run_id(&self) -> &str {
        &self.run_id
    }

    /// The only log access. There is no mutable counterpart: once an event is
    /// appended, nothing can rewrite or remove it.
    pub fn events(&self) -> &[Event] {
        &self.events
    }

    /// The log flattened to one ordered content-item list.
    pub fn contents(&self) -> Vec<ContentItem> {
        self.events
            .iter()
            .flat_map(|event| event.content.iter().cloned())
            .collect()
    }

    /// Appends one event and returns it. `seq` comes from the log length, the
    /// id is fresh and the timestamp is the clock at append time, so a caller
    /// cannot supply a sequence number that leaves a gap.
    ///
    /// Nothing is incremented: the step and the final result are computed from
    /// the log on every read, so a live context and a fold of its own log agree
    /// by construction.
    pub fn append(&mut self, author: Author, content: Vec<ContentItem>) -> &Event {
        let seq = self.events.len() as u64 + 1;

        self.events.push(Event {
            id: uuid::Uuid::new_v4().to_string(),
            run_id: self.run_id.clone(),
            seq,
            author,
            at: Utc::now(),
            content,
        });

        self.events
            .last()
            .expect("an event was just appended to a non-empty log")
    }

    /// Appends one single-item event. A response event that carries both text
    /// and tool calls uses [`Self::append`] with a list instead.
    pub fn append_one(&mut self, author: Author, content: ContentItem) -> &Event {
        self.append(author, vec![content])
    }

    /// Folds a recorded log. The log must be one run whose `seq` runs `1..=N`
    /// with no gap and no repeat; anything else is a typed error naming the
    /// offending `seq`.
    ///
    /// The step and the final result are not stored: both are computed from the
    /// events, so a folded context is the same context a live one would be after
    /// appending the same events. `state` is empty: nothing in the log carries
    /// it yet.
    pub fn from_events(events: Vec<Event>) -> Result<Self, ContextError> {
        let Some(first) = events.first() else {
            return Ok(ExecutionContext::new(String::new()));
        };

        let run_id = first.run_id.clone();

        for (index, event) in events.iter().enumerate() {
            let expected = index as u64 + 1;

            if event.seq > expected {
                return Err(ContextError::SeqGap {
                    expected,
                    found: event.seq,
                });
            }

            if event.seq < expected {
                return Err(ContextError::SeqDuplicate { seq: event.seq });
            }

            if event.run_id != run_id {
                return Err(ContextError::MixedRunId {
                    seq: event.seq,
                    expected: run_id.clone(),
                    found: event.run_id.clone(),
                });
            }
        }

        Ok(ExecutionContext {
            run_id,
            events,
            state: BTreeMap::new(),
        })
    }

    /// The step the run is on. One step appends the agent's response event and,
    /// when it requested tools, a second agent-authored event with the results.
    /// Counting agent events would therefore double-count a tool step, so a step
    /// is an agent event whose content holds no `ToolResult`.
    pub fn current_step(&self) -> u32 {
        self.events
            .iter()
            .filter(|event| {
                event.author == Author::Agent && !event.content.iter().any(is_tool_result)
            })
            .count() as u32
    }

    /// The answer, taken from the last event that is neither a tool request nor
    /// a tool result: its assistant `Message`, if it has one. An event carrying
    /// text *and* a `ToolCall` is a working turn, never the final answer.
    pub fn final_result(&self) -> Option<&str> {
        let event = self
            .events
            .iter()
            .rev()
            .find(|event| !event.content.iter().any(is_tool_item))?;

        event.content.iter().find_map(|item| match item {
            ContentItem::Message {
                role: MessageRole::Assistant,
                content,
            } => Some(content.as_str()),
            _ => None,
        })
    }

    /// The last assistant text anywhere in the log, including a working turn
    /// that also asked for a tool. [`Self::final_result`] deliberately skips
    /// such a turn; the step cap keeps its text as partial output.
    pub fn last_assistant_message(&self) -> Option<&str> {
        self.events.iter().rev().find_map(|event| {
            event.content.iter().rev().find_map(|item| match item {
                ContentItem::Message {
                    role: MessageRole::Assistant,
                    content,
                } => Some(content.as_str()),
                _ => None,
            })
        })
    }

    pub fn state(&self) -> &BTreeMap<String, Value> {
        &self.state
    }

    pub fn set_state(&mut self, key: impl Into<String>, value: Value) {
        self.state.insert(key.into(), value);
    }

    /// The fold's one-line report: what `kennel context show` prints above the
    /// event lines.
    pub fn summary(&self) -> String {
        format!(
            "run={} events={} step={} final=\"{}\"",
            self.run_id,
            self.events.len(),
            self.current_step(),
            self.final_result().unwrap_or("")
        )
    }
}

fn is_tool_result(item: &ContentItem) -> bool {
    matches!(item, ContentItem::ToolResult { .. })
}

fn is_tool_item(item: &ContentItem) -> bool {
    matches!(
        item,
        ContentItem::ToolCall { .. } | ContentItem::ToolResult { .. }
    )
}
