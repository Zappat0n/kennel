//! The provider request, built from the run's content items.
//!
//! [`LlmRequest`] is the run's view of one call: the instructions, the flattened
//! event log, the tool definitions and the tool choice. [`LlmRequest::wire`]
//! turns it into the body [`crate::llm`] puts on the wire, so message assembly
//! has one home and a recorded log can be replayed without touching the client.
//!
//! Three conversion rules matter, because they are what the goldens assert:
//!
//! - An assistant `Message` and the `ToolCall`s that follow it are **one**
//!   assistant message: the text in `content`, the calls in `tool_calls`.
//! - `ToolResult` becomes a `tool`-role message keyed to the id the assistant
//!   invented; the result strings are joined with a newline.
//! - Instructions become the single system message, joined with a blank line,
//!   and are omitted entirely when there are none.

use std::ops::Range;

use serde::Serialize;
use serde_json::Value;

use crate::context::{ContentItem, MessageRole};
use crate::llm::{ChatRequest, FunctionCall, Message, ToolCall};

/// The chars/4 estimate of one request, over its messages and tool definitions.
///
/// A placeholder until T-v05-02: it is deliberately naive and deterministic, so
/// the same request always reports the same number. `chars` counts every
/// character of content, tool call id, call name and call arguments, plus the
/// compact JSON of each tool definition; the sum is rounded up per four
/// characters and saturates rather than wrapping.
///
/// It lives here, beside [`LlmRequest::wire`], because both the loop that
/// reports it and the memory strategies that measure a request read the same
/// wire body.
pub fn estimate_tokens(wire: &ChatRequest) -> u32 {
    let mut chars: u64 = 0;

    for message in &wire.messages {
        if let Some(content) = &message.content {
            chars += content.chars().count() as u64;
        }

        if let Some(id) = &message.tool_call_id {
            chars += id.chars().count() as u64;
        }

        if let Some(calls) = &message.tool_calls {
            for call in calls {
                chars += call.function.name.chars().count() as u64;
                chars += call.function.arguments.chars().count() as u64;
            }
        }
    }

    for tool in &wire.tools {
        chars += serde_json::to_string(tool).map_or(0, |rendered| rendered.chars().count()) as u64;
    }

    u32::try_from(chars.div_ceil(4)).unwrap_or(u32::MAX)
}

/// How the provider may use the tools it was given. The variants serialize to
/// the three strings the OpenAI-compatible wire accepts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ToolChoice {
    Auto,
    None,
    Required,
}

/// One provider call, ready to be rendered onto the wire.
///
/// Nothing here is provider-specific: `contents` is the run's log and `tools`
/// is the wire definition list. [`Self::wire`] is the only place the two are
/// combined.
#[derive(Debug, Clone, PartialEq)]
pub struct LlmRequest {
    pub model: String,
    /// Joined into one system message when non-empty.
    pub instructions: Vec<String>,
    /// The flattened event log, in order.
    pub contents: Vec<ContentItem>,
    /// Wire definitions, `{"type":"function","function":{…}}` as the registry
    /// derived them.
    pub tools: Vec<Value>,
    pub tool_choice: Option<ToolChoice>,
}

impl LlmRequest {
    pub fn new(model: impl Into<String>, contents: Vec<ContentItem>) -> Self {
        LlmRequest {
            model: model.into(),
            instructions: Vec::new(),
            contents,
            tools: Vec::new(),
            tool_choice: None,
        }
    }

    /// The body that goes on the wire. `tools` is always present — an empty list
    /// is a statement ("no tools"), not an absence — and `tool_choice` is
    /// omitted unless the caller made a choice.
    pub fn wire(&self) -> ChatRequest {
        ChatRequest {
            model: self.model.clone(),
            messages: self.messages(),
            tools: self.tools.clone(),
            tool_choice: self.tool_choice,
        }
    }

    /// One wire message per group, with the instructions message first when
    /// there are any.
    fn messages(&self) -> Vec<Message> {
        let mut messages = Vec::new();

        if !self.instructions.is_empty() {
            messages.push(Message {
                role: "system".to_owned(),
                content: Some(self.instructions.join("\n\n")),
                tool_calls: None,
                tool_call_id: None,
            });
        }

        messages.extend(
            groups(&self.contents)
                .into_iter()
                .map(|range| wire_message(&self.contents, range)),
        );

        messages
    }
}

/// The item ranges that each become one wire message, in order.
///
/// The three rules are the ones [`LlmRequest::wire`] has always applied: an
/// assistant `Message` absorbs the `ToolCall`s that follow it, consecutive bare
/// `ToolCall`s are one call-bearing turn, and every other item — a
/// `ToolResult`, a non-assistant `Message` — stands alone. The ranges index the
/// flattened content list, so a caller that slices the log must use the range
/// start and end rather than a group index.
pub fn groups(contents: &[ContentItem]) -> Vec<Range<usize>> {
    let mut groups = Vec::new();
    let mut index = 0;

    while index < contents.len() {
        let end = match &contents[index] {
            ContentItem::Message { role, .. } => {
                let mut next = index + 1;

                // Only an assistant turn absorbs the calls that follow it; a
                // call after any other role stands on its own.
                if *role == MessageRole::Assistant {
                    while matches!(contents.get(next), Some(ContentItem::ToolCall { .. })) {
                        next += 1;
                    }
                }

                next
            }
            ContentItem::ToolCall { .. } => {
                // Consecutive calls with no assistant message before them are
                // one call-bearing turn with no text.
                let mut next = index;

                while matches!(contents.get(next), Some(ContentItem::ToolCall { .. })) {
                    next += 1;
                }

                next
            }
            ContentItem::ToolResult { .. } => index + 1,
        };

        groups.push(index..end);
        index = end;
    }

    groups
}

/// One wire message for one group. The group's first item decides the shape;
/// the calls a group absorbs are the rest of its range.
fn wire_message(contents: &[ContentItem], range: Range<usize>) -> Message {
    match &contents[range.start] {
        ContentItem::Message { role, content } => {
            let calls: Vec<ToolCall> = contents[range.start + 1..range.end]
                .iter()
                .filter_map(|item| match item {
                    ContentItem::ToolCall {
                        tool_call_id,
                        name,
                        arguments,
                    } => Some(wire_call(tool_call_id, name, arguments)),
                    _ => None,
                })
                .collect();

            Message {
                role: wire_role(*role).to_owned(),
                content: Some(content.clone()),
                tool_calls: (!calls.is_empty()).then_some(calls),
                tool_call_id: None,
            }
        }
        ContentItem::ToolCall { .. } => {
            let calls = contents[range.start..range.end]
                .iter()
                .filter_map(|item| match item {
                    ContentItem::ToolCall {
                        tool_call_id,
                        name,
                        arguments,
                    } => Some(wire_call(tool_call_id, name, arguments)),
                    _ => None,
                })
                .collect();

            Message {
                role: "assistant".to_owned(),
                content: None,
                tool_calls: Some(calls),
                tool_call_id: None,
            }
        }
        ContentItem::ToolResult {
            tool_call_id,
            content,
            ..
        } => Message {
            role: "tool".to_owned(),
            content: Some(content.join("\n")),
            tool_calls: None,
            tool_call_id: Some(tool_call_id.clone()),
        },
    }
}

fn wire_role(role: MessageRole) -> &'static str {
    match role {
        MessageRole::System => "system",
        MessageRole::User => "user",
        MessageRole::Assistant => "assistant",
    }
}

/// The log keeps arguments parsed. The wire carries a JSON document as a string:
/// an object is re-serialized compactly, and a `Value::String` is an argument
/// document that could not be parsed, so it goes back verbatim rather than as a
/// quoted JSON string.
fn wire_call(tool_call_id: &str, name: &str, arguments: &Value) -> ToolCall {
    ToolCall {
        id: tool_call_id.to_owned(),
        kind: "function".to_owned(),
        function: FunctionCall {
            name: name.to_owned(),
            arguments: match arguments {
                Value::String(raw) => raw.clone(),
                other => other.to_string(),
            },
        },
    }
}
