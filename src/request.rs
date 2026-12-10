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

use serde::Serialize;
use serde_json::Value;

use crate::context::{ContentItem, MessageRole};
use crate::llm::{ChatRequest, FunctionCall, Message, ToolCall};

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

        let mut index = 0;

        while index < self.contents.len() {
            match &self.contents[index] {
                ContentItem::Message { role, content } => {
                    let mut calls = Vec::new();
                    let mut next = index + 1;

                    // Only an assistant turn absorbs the calls that follow it;
                    // a call after any other role stands on its own.
                    if *role == MessageRole::Assistant {
                        while let Some(ContentItem::ToolCall {
                            tool_call_id,
                            name,
                            arguments,
                        }) = self.contents.get(next)
                        {
                            calls.push(wire_call(tool_call_id, name, arguments));
                            next += 1;
                        }
                    }

                    messages.push(Message {
                        role: wire_role(*role).to_owned(),
                        content: Some(content.clone()),
                        tool_calls: (!calls.is_empty()).then_some(calls),
                        tool_call_id: None,
                    });

                    index = next;
                }
                ContentItem::ToolCall { .. } => {
                    let mut calls = Vec::new();
                    let mut next = index;

                    // Consecutive calls with no assistant message before them are
                    // one call-bearing turn with no text.
                    while let Some(ContentItem::ToolCall {
                        tool_call_id,
                        name,
                        arguments,
                    }) = self.contents.get(next)
                    {
                        calls.push(wire_call(tool_call_id, name, arguments));
                        next += 1;
                    }

                    messages.push(Message {
                        role: "assistant".to_owned(),
                        content: None,
                        tool_calls: Some(calls),
                        tool_call_id: None,
                    });

                    index = next;
                }
                ContentItem::ToolResult {
                    tool_call_id,
                    content,
                    ..
                } => {
                    messages.push(Message {
                        role: "tool".to_owned(),
                        content: Some(content.join("\n")),
                        tool_calls: None,
                        tool_call_id: Some(tool_call_id.clone()),
                    });

                    index += 1;
                }
            }
        }

        messages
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
