//! The run's event log and the fold that rebuilds a run from it.
//!
//! The log is append-only: [`ExecutionContext::events`] is the only read access
//! and it hands out `&[Event]`, there is no mutable accessor and no removal, so
//! an event that was appended cannot be changed afterwards. [`Event::seq`] is
//! allocated from the log length, so the sequence has no gaps.
//!
//! [`ExecutionContext::from_events`] is the fold (FR-202): it checks that the
//! recorded log is one run with a contiguous sequence, then derives the step
//! counter, the last answer and the state map. A folded context behaves like one
//! built by appending the same events.
//!
//! The wire message in [`crate::llm`] is a provider detail; this module's
//! content items are the log. They are deliberately separate types and may
//! diverge: the log records what happened, the wire carries what to send.

use std::collections::BTreeMap;
use std::fmt;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Who produced an event.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Author {
    System,
    User,
    Agent,
    Tool,
}

impl fmt::Display for Author {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(match self {
            Author::System => "system",
            Author::User => "user",
            Author::Agent => "agent",
            Author::Tool => "tool",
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
    Tool,
}

/// What one event contains. The `type` tag is what makes the log self-describing
/// on disk, so a recorded run can be read without a schema.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentItem {
    Message {
        role: MessageRole,
        text: String,
    },
    ToolCall {
        id: String,
        tool: String,
        args: Value,
    },
    ToolResult {
        tool_call_id: String,
        tool: String,
        ok: bool,
        output: Value,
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
    pub content: ContentItem,
}

impl fmt::Display for Event {
    /// One log line: the sequence number, the author padded to ten columns, and
    /// the content rendered without its text. `message` carries no text on
    /// purpose: the fold's summary is the answer, not the transcript.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} {:<10}{}",
            self.seq,
            self.author,
            render(&self.content)
        )
    }
}

fn render(content: &ContentItem) -> String {
    match content {
        ContentItem::Message { .. } => "message".to_owned(),
        ContentItem::ToolCall { tool, args, .. } => format!("tool_call {tool} {args}"),
        ContentItem::ToolResult {
            tool, ok, output, ..
        } => {
            format!("tool_result {tool} ok={ok} {output}")
        }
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

/// The fold of a run's events: the log plus what is derived from it.
pub struct ExecutionContext {
    run_id: String,
    events: Vec<Event>,
    state: BTreeMap<String, Value>,
    final_result: Option<String>,
}

impl ExecutionContext {
    /// A context with an empty log. An event appended here is numbered 1.
    pub fn new(run_id: impl Into<String>) -> Self {
        ExecutionContext {
            run_id: run_id.into(),
            events: Vec::new(),
            state: BTreeMap::new(),
            final_result: None,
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

    /// Appends one event and returns it. `seq` comes from the log length, the
    /// id is fresh and the timestamp is the clock at append time, so a caller
    /// cannot supply a sequence number that leaves a gap.
    ///
    /// Nothing in the context is incremented: [`Self::current_step`] is computed
    /// from the log, so appending an agent event is what advances the step. A
    /// live context and a fold of its own log therefore agree by construction.
    /// The final result is derived here for the same reason.
    pub fn append(&mut self, author: Author, content: ContentItem) -> &Event {
        let seq = self.events.len() as u64 + 1;

        if let ContentItem::Message {
            role: MessageRole::Assistant,
            text,
        } = &content
        {
            self.final_result = Some(text.clone());
        }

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

    /// Folds a recorded log. The log must be one run whose `seq` runs `1..=N`
    /// with no gap and no repeat; anything else is a typed error naming the
    /// offending `seq`.
    ///
    /// The step and the final result are not stored during the fold: both are
    /// computed from the events, so a folded context is the same context a live
    /// one would be after appending the same events. `state` is empty: nothing
    /// in the log carries it yet.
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

        let final_result = events.iter().rev().find_map(|event| match &event.content {
            ContentItem::Message {
                role: MessageRole::Assistant,
                text,
            } => Some(text.clone()),
            _ => None,
        });

        Ok(ExecutionContext {
            run_id,
            events,
            state: BTreeMap::new(),
            final_result,
        })
    }

    /// The step the run is on: the number of agent-authored events. Zero before
    /// the first agent turn. Computed from the log, so it cannot drift from it.
    pub fn current_step(&self) -> u32 {
        self.events
            .iter()
            .filter(|event| event.author == Author::Agent)
            .count() as u32
    }

    pub fn state(&self) -> &BTreeMap<String, Value> {
        &self.state
    }

    pub fn set_state(&mut self, key: impl Into<String>, value: Value) {
        self.state.insert(key.into(), value);
    }

    pub fn final_result(&self) -> Option<&str> {
        self.final_result.as_deref()
    }

    pub fn set_final_result(&mut self, text: impl Into<String>) {
        self.final_result = Some(text.into());
    }

    /// The fold's one-line report: what `kennel context show` prints above the
    /// event lines.
    pub fn summary(&self) -> String {
        format!(
            "run={} events={} step={} final=\"{}\"",
            self.run_id,
            self.events.len(),
            self.current_step(),
            self.final_result.as_deref().unwrap_or("")
        )
    }
}
