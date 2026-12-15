//! The ReAct loop: one `run` over `step`s, where a step is think then act.
//!
//! The loop owns the log. `run` starts a fresh [`ExecutionContext`], appends the
//! user's input, and calls [`Agent::step`] until the log yields a final answer or
//! the step cap stops it. A step builds the request from the whole flattened log,
//! lets each [`BeforeLlm`] hook narrow or answer it, sends it, appends the
//! assistant turn as one agent event, runs each requested tool, and appends all
//! their results as a second agent event — so the next request is a fold of what
//! already happened.
//!
//! Nothing here prints. Progress is reported through the [`AgentEvent`] callback,
//! which is the only side channel: the CLI renders the lines, and a test records
//! them without a terminal. That is what lets the rendering change without
//! touching the loop (T-v03-05).

use std::fmt;

use serde_json::Value;

use crate::callbacks::{ToolCall, ToolCallbacks, ToolDecision, TruncateResults};
use crate::context::{Author, ContentItem, ExecutionContext, MessageRole, ToolStatus};
use crate::llm::{Chat, LlmResponse, ProviderError, Usage};
use crate::registry::ToolRegistry;
use crate::request::{LlmRequest, ToolChoice, estimate_tokens, groups};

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
    /// The name of the tool whose successful call is the run's answer. `None`
    /// keeps the free-text rule; `Some(name)` is structured output: the run ends
    /// only on a successful result from that tool, never on text alone.
    pub output_tool: Option<String>,
    /// The hooks that see every request before it is sent, in order. Each may
    /// narrow or rewrite the request, answer in place of the provider, or end the
    /// run. Empty by default: the request is the full flattened log.
    before_llm: Vec<Box<dyn BeforeLlm>>,
    /// The run's one hook pair, private so every dispatch has a hook pair.
    /// [`Agent::new`] installs [`TruncateResults`], which caps an observation by
    /// default; [`Agent::with_callbacks`] replaces that pair wholesale, so a
    /// caller that installs its own pair owns the cap.
    callbacks: Box<dyn ToolCallbacks>,
}

/// What one request did to the log, as the trace prints it.
///
/// `kept + dropped` is the number of wire messages the full log would have
/// produced; `applied` says whether a strategy actually narrowed the request.
/// The hook supplies this, so a strategy can report its own numbers without the
/// loop knowing what a strategy is.
pub struct ContextReport {
    pub strategy: &'static str,
    pub applied: bool,
    pub kept: usize,
    pub dropped: usize,
    pub threshold: u32,
}

/// The result of one [`BeforeLlm`] hook.
pub struct BeforeLlmOutcome {
    /// Provider work the hook did itself (e.g. a summarizer call); the run's
    /// totals include it even when the hook failed.
    pub usage: Usage,
    /// What the hook decided to do with the request.
    pub effect: HookEffect,
}

/// What a hook does after seeing the request. The variants are mutually
/// exclusive, so a hook cannot both answer and fail, or answer and continue.
pub enum HookEffect {
    /// Proceed to the next hook (or the provider). `report` is what the
    /// trace prints; `None` keeps the agent's default report.
    Continue { report: Option<ContextReport> },
    /// Answer in place of the provider; the response is handled exactly as
    /// a provider response. `report` is what the trace prints.
    Answered {
        response: LlmResponse,
        report: Option<ContextReport>,
    },
    /// End the run with this failure before any provider request is sent.
    Failed(ProviderError),
}

/// A seam between building a request and sending it.
///
/// The loop hands the hook the mutable context, the mutable request it just
/// built from the full log, and the provider the hook may need (a summary
/// strategy makes its own call). A hook returns what to do next as a
/// [`HookEffect`]: continue to the next hook, answer in place of the provider,
/// or fail the run. Hooks run in the order they were installed.
pub trait BeforeLlm {
    fn before_llm(
        &mut self,
        context: &mut ExecutionContext,
        request: &mut LlmRequest,
        chat: &dyn Chat,
    ) -> BeforeLlmOutcome;
}

/// How a run ended. The terminal status the CLI prints, and the value a caller
/// branches on; a tool error never selects [`RunStatus::Failed`] (FR-203,
/// FR-204).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunStatus {
    Ok,
    MaxSteps,
    Failed,
}

impl RunStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            RunStatus::Ok => "ok",
            RunStatus::MaxSteps => "max_steps",
            RunStatus::Failed => "failed",
        }
    }
}

impl fmt::Display for RunStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// What a run produced. `output` is the final answer when there is one; the
/// context is the whole log, so a caller can render or persist it later.
pub struct AgentOutcome {
    pub output: Option<String>,
    /// The last assistant text when the step cap stopped a run before an answer.
    /// A working turn that carried text and a tool call is partial output, not a
    /// final answer.
    pub partial_output: Option<String>,
    pub context: ExecutionContext,
    /// Summed over every provider call in the run, not just the last one.
    pub usage: Usage,
    /// The provider failure that ended the run, if one did.
    pub error: Option<ProviderError>,
    pub status: RunStatus,
}

/// The run's only side channel. Each variant carries borrowed views, so a
/// callback cannot retain them past the call.
///
/// `step` is the run's step as the log derives it: the response event and the
/// tool events it triggers share one step, and the next response starts the
/// next one. A provider response is reported after its event is appended, so a
/// tool-call turn and its results all carry the same number.
pub enum AgentEvent<'a> {
    /// The request about to be sent, reported immediately before the call.
    /// `step` is the step the request belongs to: the first one is 1 while the
    /// log still says 0, and [`AgentEvent::ProviderResponse`] later reports the
    /// same number. `report` is what the installed hook made of the log — its
    /// strategy, whether it applied, the message counts and the threshold —
    /// and `messages` is the wire message list actually sent, including the
    /// instructions message when there is one.
    ProviderRequest {
        step: u32,
        report: &'a ContextReport,
        tokens_est: u32,
        messages: usize,
    },
    ProviderResponse {
        step: u32,
        usage: &'a Usage,
        finish: Option<&'a str>,
        /// The response ended the run: it carried assistant text and no call.
        final_answer: bool,
    },
    /// The call the model made, reported before the tool runs.
    ToolCall {
        step: u32,
        name: &'a str,
        args: &'a str,
    },
    /// The call's outcome. `observation` is the line's right-hand side as the
    /// CLI displays it, so a tool failure carries its `error: ` prefix. The
    /// observation the model receives is the same text except for invalid
    /// arguments, where the result keeps `invalid arguments: …` without that
    /// prefix.
    ToolResult {
        step: u32,
        name: &'a str,
        args: &'a str,
        status: ToolStatus,
        observation: &'a str,
    },
    RunFinished {
        status: RunStatus,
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
            output_tool: None,
            before_llm: Vec::new(),
            callbacks: Box::new(TruncateResults),
        }
    }

    /// Installs one request hook. Hooks run in installation order; the context
    /// strategies are installed through this seam (T-v05-01), so the loop has no
    /// policy of its own.
    pub fn with_before_llm(mut self, hook: Box<dyn BeforeLlm>) -> Self {
        self.before_llm.push(hook);

        self
    }

    /// Replaces the default result cap with a richer pair. [`TruncateResults`]
    /// is the default; [`crate::callbacks::Approval`] adds the prompt and caps as
    /// well.
    pub fn with_callbacks(mut self, callbacks: Box<dyn ToolCallbacks>) -> Self {
        self.callbacks = callbacks;

        self
    }

    /// Declares the tool whose successful call carries a structured answer.
    /// Every request then forces `tool_choice=required`, and the run ends only
    /// when that tool returns successfully (T-v03-06).
    pub fn with_output_tool(mut self, name: impl Into<String>) -> Self {
        self.output_tool = Some(name.into());

        self
    }

    /// Runs the loop on a fresh log and returns its outcome. The log starts with
    /// the user's input; every later event is the agent's own.
    ///
    /// `current_step` is derived from the log, so a response that appends nothing
    /// — no text and no calls — does not advance it. The iteration count is the
    /// same bound expressed in provider calls, which is what the cap means, so a
    /// provider returning empty turns still stops instead of looping.
    ///
    /// The loop's stopping condition is [`Self::final_output`]: free assistant
    /// text when no output tool is configured, and only a successful result from
    /// that tool when one is (T-v03-06).
    pub fn run(
        &mut self,
        client: &dyn Chat,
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

        let mut usage = Usage::default();
        let mut iterations: u32 = 0;

        while self.final_output(&context).is_none()
            && context.current_step() < self.max_steps
            && iterations < self.max_steps
        {
            iterations += 1;

            if let Some(error) = self.step(client, &mut context, &mut usage, on_event) {
                on_event(AgentEvent::RunFinished {
                    status: RunStatus::Failed,
                });

                return AgentOutcome {
                    output: None,
                    partial_output: None,
                    context,
                    usage,
                    error: Some(error),
                    status: RunStatus::Failed,
                };
            }
        }

        match self.final_output(&context).map(str::to_owned) {
            Some(output) => {
                on_event(AgentEvent::RunFinished {
                    status: RunStatus::Ok,
                });

                AgentOutcome {
                    output: Some(output),
                    partial_output: None,
                    context,
                    usage,
                    error: None,
                    status: RunStatus::Ok,
                }
            }
            None => {
                // The cap is its own outcome, not a generic failure: the partial
                // text stays available and the status says why the run stopped.
                let partial_output = context.last_assistant_message().map(str::to_owned);

                on_event(AgentEvent::RunFinished {
                    status: RunStatus::MaxSteps,
                });

                AgentOutcome {
                    output: None,
                    partial_output,
                    context,
                    usage,
                    error: None,
                    status: RunStatus::MaxSteps,
                }
            }
        }
    }

    /// The answer the run's loop tests against, and the one the outcome carries.
    ///
    /// With no output tool this is [`ExecutionContext::final_result`]: the last
    /// assistant text. With one, only a successful result from that tool counts,
    /// so a free-text turn never ends the run and text that arrives alongside a
    /// tool call is never mistaken for the answer.
    fn final_output<'a>(&self, context: &'a ExecutionContext) -> Option<&'a str> {
        let Some(name) = self.output_tool.as_deref() else {
            return context.final_result();
        };

        context
            .events()
            .iter()
            .rev()
            .flat_map(|event| event.content.iter().rev())
            .find_map(|item| match item {
                ContentItem::ToolResult {
                    name: tool,
                    status: ToolStatus::Success,
                    content,
                    ..
                } if tool == name => content.first().map(String::as_str),
                _ => None,
            })
    }

    /// One step: build the request from the flattening of the log, run the hooks,
    /// think, append the assistant turn, act on each call, append the results.
    /// Returns the provider error that ended the step, if any.
    ///
    /// The caller owns `usage` so the run's totals span every request. The
    /// request's `tool_choice` is left `None` unless a structured-output tool is
    /// configured, which forces `required`: the model must call a tool rather
    /// than answer in free text.
    ///
    /// The request is the full flattened log first; each installed [`BeforeLlm`]
    /// hook then sees it and may continue, answer in its place, or fail the run.
    /// A summary strategy's one provider call happens inside its hook, and the
    /// log is only read, so every later step still folds what happened. Whatever
    /// a hook reports as its own [`BeforeLlmOutcome`] usage is summed into the
    /// run's totals first, before the hook's effect is acted on.
    pub fn step(
        &mut self,
        client: &dyn Chat,
        context: &mut ExecutionContext,
        usage: &mut Usage,
        on_event: &mut dyn FnMut(AgentEvent<'_>),
    ) -> Option<ProviderError> {
        let contents = context.contents();
        let mut request = LlmRequest::new(self.model.clone(), contents);
        request.instructions = self.instructions.clone();
        request.tools = self.tools.definitions();

        if self.output_tool.is_some() {
            request.tool_choice = Some(ToolChoice::Required);
        }

        let mut report = None;
        let mut answered = None;

        for hook in &mut self.before_llm {
            let outcome = hook.before_llm(context, &mut request, client);

            // Whatever the hook spent is part of the run, even when the hook
            // also failed: the tokens went to the provider either way.
            usage.prompt_tokens += outcome.usage.prompt_tokens;
            usage.completion_tokens += outcome.usage.completion_tokens;

            match outcome.effect {
                HookEffect::Failed(error) => {
                    return Some(error);
                }
                HookEffect::Continue { report: reported } => {
                    if let Some(reported) = reported {
                        report = Some(reported);
                    }
                }
                HookEffect::Answered {
                    response,
                    report: reported,
                } => {
                    if let Some(reported) = reported {
                        report = Some(reported);
                    }

                    answered = Some(response);

                    break;
                }
            }
        }

        let report = report.unwrap_or_else(|| ContextReport {
            strategy: "off",
            applied: false,
            kept: groups(&request.contents).len(),
            dropped: 0,
            threshold: 0,
        });

        let wire = request.wire();
        let messages = wire.messages.len();
        let tokens_est = estimate_tokens(&wire);

        on_event(AgentEvent::ProviderRequest {
            step: context.current_step() + 1,
            report: &report,
            tokens_est,
            messages,
        });

        // A hook that answered replaces the provider call; the response is then
        // handled exactly as if the provider had returned it.
        let response = match answered {
            Some(response) => response,
            None => client.complete(&wire),
        };

        // A failed call produced no response to report, so there is no
        // `provider.response` event; the run reports `failed` at its own
        // terminal point.
        if let Some(error) = response.error {
            return Some(error);
        }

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

        let has_text = response
            .content
            .iter()
            .any(|item| matches!(item, ContentItem::Message { .. }));

        // The response is one agent event whether it carries text, calls or both,
        // which is what keeps the assistant turn one wire message.
        if !response.content.is_empty() {
            context.append(Author::Agent, response.content);
        }

        let step = context.current_step();
        // A text-only turn is the free-text answer only when no output tool is
        // configured; with one, the run continues until its call succeeds.
        let final_answer = self.output_tool.is_none() && calls.is_empty() && has_text;

        on_event(AgentEvent::ProviderResponse {
            step,
            usage: &response.usage,
            finish: response.finish_reason.as_deref(),
            final_answer,
        });

        if calls.is_empty() {
            return None;
        }

        let mut results = Vec::with_capacity(calls.len());

        for (tool_call_id, name, arguments) in calls {
            let display_args = display_arguments(&arguments);

            on_event(AgentEvent::ToolCall {
                step,
                name: &name,
                args: &display_args,
            });

            let (status, observation, display_observation) = self.act(context, &name, &arguments);

            on_event(AgentEvent::ToolResult {
                step,
                name: &name,
                args: &display_args,
                status,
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
    /// The callbacks bracket a call that could actually run: a refused or denied
    /// call still reaches `after_tool` once, so a cap and a display rule apply to
    /// every observation alike, but neither hook ever sees unparseable arguments
    /// — there is no call to approve and nothing the tool could truncate.
    ///
    /// The one exception is a successful call to the configured output tool:
    /// [`ToolCallbacks::before_tool`] still applies, so approval still gates it,
    /// but its result never reaches `after_tool`. That result is the run's
    /// answer, not an observation, and truncating a schema-valid payload over
    /// the cap would hand back malformed JSON while the run reported `ok`.
    ///
    /// Returns the result's status, the observation the model receives and the
    /// observation to display. For a tool failure both carry `error: …`; for a
    /// denial the text is the operator's own, printed without a prefix, which is
    /// why `-> denied by operator` reads as a refusal rather than a crash.
    fn act(
        &self,
        context: &ExecutionContext,
        name: &str,
        arguments: &Value,
    ) -> (ToolStatus, String, String) {
        if let Value::Object(_) = arguments {
            let call = ToolCall { name, arguments };

            return match self.callbacks.before_tool(call) {
                ToolDecision::Deny(text) => {
                    let observation = self.callbacks.after_tool(call, text);

                    (ToolStatus::Error, observation.clone(), observation)
                }
                ToolDecision::Run => match self.tools.run(name, context, arguments) {
                    // A structured answer is the run's result, not an
                    // observation: the cap belongs to observations, and
                    // truncating a valid payload would corrupt the answer.
                    Ok(result) if self.output_tool.as_deref() == Some(name) => {
                        (ToolStatus::Success, result.clone(), result)
                    }
                    Ok(result) => {
                        let observation = self.callbacks.after_tool(call, result);

                        (ToolStatus::Success, observation.clone(), observation)
                    }
                    Err(error) => {
                        let observation =
                            self.callbacks.after_tool(call, format!("error: {error}"));

                        (ToolStatus::Error, observation.clone(), observation)
                    }
                },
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
            format!("error: {observation}"),
        )
    }
}

/// The text a Call displays: compact JSON for an object, the preserved raw
/// string otherwise.
fn display_arguments(arguments: &Value) -> String {
    match arguments {
        Value::Object(_) => arguments.to_string(),
        Value::String(raw) => raw.clone(),
        other => other.to_string(),
    }
}
