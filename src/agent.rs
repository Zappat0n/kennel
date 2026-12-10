//! The ReAct loop: one `run` over `step`s, where a step is think then act.
//!
//! The loop owns the log. `run` starts a fresh [`ExecutionContext`], appends the
//! user's input, and calls [`Agent::step`] until the log yields a final answer or
//! the step cap stops it. A step builds the request from the flattened log, sends
//! it, appends the assistant turn as one agent event, runs each requested tool,
//! and appends all their results as a second agent event — so the next request is
//! a fold of what already happened.
//!
//! Nothing here prints. Progress is reported through the [`AgentEvent`] callback,
//! which is the only side channel: the CLI renders the lines, and a test records
//! them without a terminal. That is what lets the rendering change without
//! touching the loop (T-v03-05).

use serde_json::Value;

use crate::context::{Author, ContentItem, ExecutionContext, MessageRole, ToolStatus};
use crate::llm::{LlmClient, ProviderError, Usage};
use crate::registry::ToolRegistry;
use crate::request::LlmRequest;

/// One agent: its identity, its instructions, the model it talks to, the tools
/// it may call and the cap that bounds a run.
pub struct Agent {
    pub name: String,
    /// Joined into the single system message; empty means no system message.
    pub instructions: Vec<String>,
    pub model: String,
    pub tools: ToolRegistry,
    /// The provider is asked at most this many times in one run.
    pub max_steps: u32,
}

/// What a run produced. `output` is the final answer when there is one; the
/// context is the whole log, so a caller can render or persist it later.
pub struct AgentOutcome {
    pub output: Option<String>,
    pub context: ExecutionContext,
    /// Summed over every provider call in the run, not just the last one.
    pub usage: Usage,
    /// The provider failure that ended the run, if one did.
    pub error: Option<ProviderError>,
    /// The step cap stopped a run that had no answer yet.
    pub stopped_at_cap: bool,
}

/// The run's only side channel. Each variant carries borrowed views, so a
/// callback cannot retain them past the call.
pub enum AgentEvent<'a> {
    RunStarted {
        input: &'a str,
    },
    ProviderRequest {
        model: &'a str,
        messages: usize,
    },
    ProviderResponse {
        usage: &'a Usage,
        finish: Option<&'a str>,
    },
    /// `args` and `observation` are the text to display: compact JSON (or the
    /// preserved raw string) and the line's right-hand side. The observation the
    /// model receives is the same text except for invalid arguments, where the
    /// result keeps `invalid arguments: …` without the display's `error: `.
    ToolFinished {
        name: &'a str,
        args: &'a str,
        observation: &'a str,
    },
    RunFinished {
        status: &'a str,
    },
}

impl Agent {
    pub fn new(
        name: impl Into<String>,
        instructions: Vec<String>,
        model: impl Into<String>,
        tools: ToolRegistry,
        max_steps: u32,
    ) -> Self {
        Agent {
            name: name.into(),
            instructions,
            model: model.into(),
            tools,
            max_steps,
        }
    }

    /// Runs the loop on a fresh log and returns its outcome. The log starts with
    /// the user's input; every later event is the agent's own.
    ///
    /// `current_step` is derived from the log, so a response that appends nothing
    /// — no text and no calls — does not advance it. The iteration count is the
    /// same bound expressed in provider calls, which is what the cap means, so a
    /// provider returning empty turns still stops instead of looping.
    pub fn run(
        &self,
        client: &LlmClient,
        prompt: &str,
        on_event: &mut dyn FnMut(AgentEvent<'_>),
    ) -> AgentOutcome {
        let mut context = ExecutionContext::new(uuid::Uuid::new_v4().to_string());
        context.append_one(
            Author::User,
            ContentItem::Message {
                role: MessageRole::User,
                content: prompt.to_owned(),
            },
        );

        on_event(AgentEvent::RunStarted { input: prompt });

        let mut usage = Usage::default();
        let mut iterations: u32 = 0;

        while context.final_result().is_none()
            && context.current_step() < self.max_steps
            && iterations < self.max_steps
        {
            iterations += 1;

            if let Some(error) = self.step(client, &mut context, &mut usage, on_event) {
                on_event(AgentEvent::RunFinished { status: "failed" });

                return AgentOutcome {
                    output: None,
                    context,
                    usage,
                    error: Some(error),
                    stopped_at_cap: false,
                };
            }
        }

        match context.final_result().map(str::to_owned) {
            Some(output) => {
                on_event(AgentEvent::RunFinished { status: "ok" });

                AgentOutcome {
                    output: Some(output),
                    context,
                    usage,
                    error: None,
                    stopped_at_cap: false,
                }
            }
            None => {
                // Today's CLI prints `status=failed` when the cap stops the run;
                // the distinct `max_steps` status is T-v03-05's change.
                on_event(AgentEvent::RunFinished { status: "failed" });

                AgentOutcome {
                    output: None,
                    context,
                    usage,
                    error: None,
                    stopped_at_cap: true,
                }
            }
        }
    }

    /// One step: build the request from the flattening of the log, think, append
    /// the assistant turn, act on each call, append the results. Returns the
    /// provider error that ended the step, if any.
    ///
    /// The caller owns `usage` so the run's totals span every request. The
    /// request's `tool_choice` is left `None` so the wire bytes stay what they
    /// were before this type existed.
    pub fn step(
        &self,
        client: &LlmClient,
        context: &mut ExecutionContext,
        usage: &mut Usage,
        on_event: &mut dyn FnMut(AgentEvent<'_>),
    ) -> Option<ProviderError> {
        let contents: Vec<ContentItem> = context
            .events()
            .iter()
            .flat_map(|event| event.content.iter().cloned())
            .collect();

        let mut request = LlmRequest::new(self.model.clone(), contents);
        request.instructions = self.instructions.clone();
        request.tools = self.tools.definitions();

        let wire = request.wire();

        on_event(AgentEvent::ProviderRequest {
            model: &self.model,
            messages: wire.messages.len(),
        });

        let response = client.chat(&wire);

        // A failed call produced no response to report, and today's trace has no
        // `provider.response` line for it. Emitting the event here would add a
        // meaningless `tokens=0/0 finish=unknown`, so the error is returned
        // before the event — the one ordering the no-output-change rule fixes.
        if let Some(error) = response.error {
            return Some(error);
        }

        on_event(AgentEvent::ProviderResponse {
            usage: &response.usage,
            finish: response.finish_reason.as_deref(),
        });

        usage.prompt_tokens += response.usage.prompt_tokens;
        usage.completion_tokens += response.usage.completion_tokens;

        let calls: Vec<(String, String, Value)> = response
            .content
            .iter()
            .filter_map(|item| match item {
                ContentItem::ToolCall {
                    tool_call_id,
                    name,
                    arguments,
                } => Some((tool_call_id.clone(), name.clone(), arguments.clone())),
                _ => None,
            })
            .collect();

        // The response is one agent event whether it carries text, calls or both,
        // which is what keeps the assistant turn one wire message.
        if !response.content.is_empty() {
            context.append(Author::Agent, response.content);
        }

        if calls.is_empty() {
            return None;
        }

        let mut results = Vec::with_capacity(calls.len());

        for (tool_call_id, name, arguments) in calls {
            let (status, observation, display_args, display_observation) =
                self.act(context, &name, &arguments);

            on_event(AgentEvent::ToolFinished {
                name: &name,
                args: &display_args,
                observation: &display_observation,
            });

            results.push(ContentItem::ToolResult {
                tool_call_id,
                name,
                status,
                content: vec![observation],
            });
        }

        // The results are a second agent event in the same step, so the next
        // request carries them as `tool`-role messages.
        context.append(Author::Agent, results);

        None
    }

    /// Executes one call, or refuses it. Only a JSON object is a usable call:
    /// anything else still reached us as a call the provider made, so it is
    /// answered with an error observation and the tool is never invoked. The
    /// model may correct the arguments on the next turn.
    ///
    /// Returns the result's status, the observation the model receives, the
    /// arguments to display and the observation to display — the last one
    /// carries the `error: ` prefix the CLI printed before this type existed.
    fn act(
        &self,
        context: &ExecutionContext,
        name: &str,
        arguments: &Value,
    ) -> (ToolStatus, String, String, String) {
        if let Value::Object(_) = arguments {
            let display_args = arguments.to_string();

            return match self.tools.run(name, context, arguments) {
                Ok(result) => (ToolStatus::Success, result.clone(), display_args, result),
                Err(error) => {
                    let observation = format!("error: {error}");

                    (
                        ToolStatus::Error,
                        observation.clone(),
                        display_args,
                        observation,
                    )
                }
            };
        }

        let raw = match arguments {
            Value::String(raw) => raw.clone(),
            other => other.to_string(),
        };
        let detail = serde_json::from_str::<Value>(&raw).err().map_or_else(
            || "arguments must be a JSON object".to_owned(),
            |error| error.to_string(),
        );
        let observation = format!("invalid arguments: {detail}");

        (
            ToolStatus::Error,
            observation.clone(),
            raw,
            format!("error: {observation}"),
        )
    }
}
