use std::io::{self, Write};
use std::process::ExitCode;
use std::time::Instant;

use kennel::config::{self, Overrides};
use kennel::context::{Author, ContentItem, Event, ExecutionContext, MessageRole, ToolStatus};
use kennel::llm::{LlmClient, Usage};
use kennel::mcp;
use kennel::registry::ToolRegistry;
use kennel::request::LlmRequest;
use kennel::tools;
use kennel::trace::Trace;
use serde_json::Value;

const USAGE: &str = "Usage: kennel [OPTIONS]";
const CHECK_PROMPT: &str = "Reply with the single word: ok";

/// A run may ask the provider at most this many times. A model that keeps
/// calling tools without answering is stopped here rather than looping forever;
/// the cap becomes `--max-steps` at v0.3 (T-v03-05).
const MAX_STEPS: usize = 8;

enum Command {
    Version,
    Help,
    Usage,
    ConfigCheck(Overrides),
    ProviderCheck {
        echo_request: bool,
    },
    Ask {
        prompt: String,
        overrides: Overrides,
        trace: bool,
        mcp: Option<McpSpec>,
    },
    ToolSchema(String),
    ToolRun {
        name: String,
        args: String,
        mcp: Option<McpSpec>,
    },
    ToolsList,
    McpList {
        command: String,
        name: Option<String>,
    },
    ContextShow(String),
}

/// The MCP server one run is given. `name` defaults to the command's derived
/// name, so `--name` is only needed when two servers would collide.
struct McpSpec {
    command: String,
    name: Option<String>,
}

fn main() -> ExitCode {
    match parse(std::env::args().skip(1)) {
        Command::Version => emit(
            io::stdout(),
            &format!("kennel {}", env!("CARGO_PKG_VERSION")),
            ExitCode::SUCCESS,
        ),
        Command::Help => emit(io::stdout(), USAGE, ExitCode::SUCCESS),
        Command::Usage => emit(io::stderr(), USAGE, ExitCode::from(2)),
        Command::ConfigCheck(overrides) => config_check(overrides),
        Command::ProviderCheck { echo_request } => provider_check(echo_request),
        Command::Ask {
            prompt,
            overrides,
            trace,
            mcp,
        } => ask(&prompt, overrides, trace, mcp),
        Command::ToolSchema(name) => tool_schema(&name),
        Command::ToolRun { name, args, mcp } => tool_run(&name, &args, mcp),
        Command::ToolsList => tools_list(),
        Command::McpList { command, name } => mcp_list(&command, name.as_deref()),
        Command::ContextShow(path) => context_show(&path),
    }
}

fn parse(args: impl Iterator<Item = String>) -> Command {
    let args: Vec<String> = args.collect();

    match args.first().map(String::as_str) {
        Some("--version" | "-V") if args.len() == 1 => Command::Version,
        Some("--help" | "-h") if args.len() == 1 => Command::Help,
        Some("config") => parse_config(&args[1..]),
        Some("provider") => parse_provider(&args[1..]),
        Some("ask") => parse_ask(&args[1..]),
        Some("tool") => parse_tool(&args[1..]),
        Some("tools") => parse_tools(&args[1..]),
        Some("mcp") => parse_mcp(&args[1..]),
        Some("context") => parse_context(&args[1..]),
        _ => Command::Usage,
    }
}

fn parse_config(args: &[String]) -> Command {
    if args.first().map(String::as_str) != Some("check") {
        return Command::Usage;
    }

    let mut overrides = Overrides::default();
    let mut rest = args[1..].iter();

    while let Some(flag) = rest.next() {
        let slot = match flag.as_str() {
            "--api-key" => &mut overrides.api_key,
            "--base-url" => &mut overrides.base_url,
            "--model" => &mut overrides.model,
            _ => return Command::Usage,
        };

        match rest.next() {
            Some(value) => *slot = Some(value.clone()),
            None => return Command::Usage,
        }
    }

    Command::ConfigCheck(overrides)
}

/// `provider check` sends one call; `provider check --echo-request` builds the
/// same request and prints its wire body without sending it. Both resolve the
/// config first, so the echoed model is the one the run would use.
fn parse_provider(args: &[String]) -> Command {
    match args {
        [subcommand] if subcommand == "check" => Command::ProviderCheck {
            echo_request: false,
        },
        [subcommand, flag] if subcommand == "check" && flag == "--echo-request" => {
            Command::ProviderCheck { echo_request: true }
        }
        _ => Command::Usage,
    }
}

/// Every non-flag argument is part of the prompt, so an unquoted prompt works
/// as well as a quoted one. Flags may sit on either side of the words; the
/// `--flag=value` form is deliberately absent, matching `config check`.
/// `--trace` takes no value, so it may appear anywhere among the words.
/// `--name` only makes sense with `--mcp`, so it alone is a usage error.
fn parse_ask(args: &[String]) -> Command {
    let mut overrides = Overrides::default();
    let mut words: Vec<&str> = Vec::new();
    let mut trace = false;
    let mut mcp_command: Option<String> = None;
    let mut mcp_name: Option<String> = None;
    let mut rest = args.iter();

    while let Some(arg) = rest.next() {
        if arg == "--trace" {
            trace = true;
            continue;
        }

        let slot = match arg.as_str() {
            "--model" => &mut overrides.model,
            "--base-url" => &mut overrides.base_url,
            "--mcp" => {
                match rest.next() {
                    Some(value) => mcp_command = Some(value.clone()),
                    None => return Command::Usage,
                }
                continue;
            }
            "--name" => {
                match rest.next() {
                    Some(value) => mcp_name = Some(value.clone()),
                    None => return Command::Usage,
                }
                continue;
            }
            other if other.starts_with('-') => return Command::Usage,
            other => {
                words.push(other);
                continue;
            }
        };

        match rest.next() {
            Some(value) => *slot = Some(value.clone()),
            None => return Command::Usage,
        }
    }

    let prompt = words.join(" ");

    if prompt.trim().is_empty() {
        return Command::Usage;
    }

    let mcp = match (mcp_command, mcp_name) {
        (Some(command), name) => Some(McpSpec { command, name }),
        (None, None) => None,
        (None, Some(_)) => return Command::Usage,
    };

    Command::Ask {
        prompt,
        overrides,
        trace,
        mcp,
    }
}

/// `tool schema <name>` takes exactly that shape. `tool run <name> --args
/// '<json>'` also accepts `--mcp '<cmd>'` and `--name <server>`, parsed exactly
/// as `ask` parses them, so a remote tool is proven through the same registry
/// the run uses. A missing name, a missing `--args` value, a missing `--mcp`
/// value or an extra word is a usage error, not a guess.
fn parse_tool(args: &[String]) -> Command {
    match args {
        [subcommand, name] if subcommand == "schema" => Command::ToolSchema(name.clone()),
        [subcommand, rest @ ..] if subcommand == "run" => parse_tool_run(rest),
        _ => Command::Usage,
    }
}

/// Flags may sit on either side of the tool name, matching `ask`; repeated
/// flags overwrite. `--name` only makes sense with `--mcp`, so it alone is a
/// usage error.
fn parse_tool_run(args: &[String]) -> Command {
    let mut name: Option<String> = None;
    let mut json: Option<String> = None;
    let mut mcp_command: Option<String> = None;
    let mut mcp_name: Option<String> = None;
    let mut rest = args.iter();

    while let Some(arg) = rest.next() {
        match arg.as_str() {
            "--args" => match rest.next() {
                Some(value) => json = Some(value.clone()),
                None => return Command::Usage,
            },
            "--mcp" => match rest.next() {
                Some(value) => mcp_command = Some(value.clone()),
                None => return Command::Usage,
            },
            "--name" => match rest.next() {
                Some(value) => mcp_name = Some(value.clone()),
                None => return Command::Usage,
            },
            other if other.starts_with('-') => return Command::Usage,
            other if name.is_none() => name = Some(other.to_owned()),
            _ => return Command::Usage,
        }
    }

    let (Some(name), Some(args)) = (name, json) else {
        return Command::Usage;
    };

    let mcp = match (mcp_command, mcp_name) {
        (Some(command), name) => Some(McpSpec { command, name }),
        (None, None) => None,
        (None, Some(_)) => return Command::Usage,
    };

    Command::ToolRun { name, args, mcp }
}

/// `tools list` is the whole supported shape; a bare `tools` is a usage error,
/// not a default listing.
fn parse_tools(args: &[String]) -> Command {
    match args {
        [subcommand] if subcommand == "list" => Command::ToolsList,
        _ => Command::Usage,
    }
}

/// `mcp list --command "<cmd>" [--name <n>]`. `--command` is required and
/// repeated flags overwrite, matching the rest of the parser.
fn parse_mcp(args: &[String]) -> Command {
    if args.first().map(String::as_str) != Some("list") {
        return Command::Usage;
    }

    let mut command = None;
    let mut name = None;
    let mut rest = args[1..].iter();

    while let Some(flag) = rest.next() {
        match flag.as_str() {
            "--command" => match rest.next() {
                Some(value) => command = Some(value.clone()),
                None => return Command::Usage,
            },
            "--name" => match rest.next() {
                Some(value) => name = Some(value.clone()),
                None => return Command::Usage,
            },
            _ => return Command::Usage,
        }
    }

    match command {
        Some(command) => Command::McpList { command, name },
        None => Command::Usage,
    }
}

/// `context show <events.json>` is the whole supported shape: a missing path or
/// an extra word is a usage error. The command reads a recorded log only, so it
/// makes no provider call and loads no config.
fn parse_context(args: &[String]) -> Command {
    match args {
        [subcommand, path] if subcommand == "show" => Command::ContextShow(path.clone()),
        _ => Command::Usage,
    }
}

/// The run id a fresh context carries. One process is one run, so a v4 UUID is
/// enough; the v0.8 store allocates its own ids (T-v08-04).
fn new_run_id() -> String {
    uuid::Uuid::new_v4().to_string()
}

fn tool_schema(name: &str) -> ExitCode {
    let registry = tools::registry();

    match registry.get(name) {
        // `Value`'s `Display` is `serde_json::to_string`: compact, one line.
        Ok(tool) => emit(
            io::stdout(),
            &tool.definition().to_string(),
            ExitCode::SUCCESS,
        ),
        Err(error) => emit(io::stderr(), &format!("error: {error}"), ExitCode::from(1)),
    }
}

/// One call through the same registry and the same context type `ask` uses.
/// The context is empty: there is no run to fold and no prompt, so only the
/// fresh run id reaches the tool — a local tool that ignores the context and an
/// MCP tool that cannot read it behave exactly as they do inside a run.
fn tool_run(name: &str, args: &str, mcp: Option<McpSpec>) -> ExitCode {
    let parsed: Value = match serde_json::from_str(args) {
        Ok(parsed) => parsed,
        Err(error) => {
            return emit(
                io::stderr(),
                &format!("error: invalid arguments: {error}"),
                ExitCode::from(1),
            );
        }
    };

    let registry = match build_registry(mcp) {
        Ok(registry) => registry,
        Err(error) => return emit(io::stderr(), &format!("error: {error}"), ExitCode::from(1)),
    };

    let context = ExecutionContext::new(new_run_id());

    match registry.run(name, &context, &parsed) {
        Ok(result) => emit(io::stdout(), &result, ExitCode::SUCCESS),
        Err(error) => emit(io::stderr(), &format!("error: {error}"), ExitCode::from(1)),
    }
}

/// One line per callable tool, names padded to the longest name plus two
/// spaces so the descriptions line up. An empty registry writes nothing at
/// all, so `emit`'s newline is not spent on a blank line the proof does not
/// have.
fn tools_list() -> ExitCode {
    let registry = tools::registry();
    let listed = registry.list();
    let width = listed
        .iter()
        .map(|(name, _)| name.chars().count())
        .max()
        .unwrap_or(0);
    let lines: Vec<String> = listed
        .iter()
        .map(|(name, description)| format!("{name:<width$}  {description}"))
        .collect();

    if lines.is_empty() {
        return ExitCode::SUCCESS;
    }

    emit(io::stdout(), &lines.join("\n"), ExitCode::SUCCESS)
}

/// Connects to the server, registers every tool through the same registry the
/// run uses, and prints one line per callable tool. Names are padded to the
/// longest name plus two spaces so the descriptions line up; an empty server
/// writes nothing at all, matching `tools list`.
fn mcp_list(command: &str, name: Option<&str>) -> ExitCode {
    let proxies = match mcp::connect_tools(command, name) {
        Ok(proxies) => proxies,
        Err(error) => return emit(io::stderr(), &format!("error: {error}"), ExitCode::from(1)),
    };

    let mut registry = ToolRegistry::new();

    for proxy in proxies {
        if let Err(error) = registry.register(Box::new(proxy)) {
            return emit(io::stderr(), &format!("error: {error}"), ExitCode::from(1));
        }
    }

    let listed = registry.list();
    let width = listed
        .iter()
        .map(|(name, _)| name.chars().count())
        .max()
        .unwrap_or(0);
    let lines: Vec<String> = listed
        .iter()
        .map(|(name, description)| format!("{name:<width$}  {description}"))
        .collect();

    if lines.is_empty() {
        return ExitCode::SUCCESS;
    }

    emit(io::stdout(), &lines.join("\n"), ExitCode::SUCCESS)
}

/// Reads a recorded log, folds it, and prints the summary plus one line per
/// content item. A read, parse or fold failure exits 1 with one `error:` line;
/// the command never touches the provider or the config, so it runs without a
/// key.
fn context_show(path: &str) -> ExitCode {
    let source = match std::fs::read_to_string(path) {
        Ok(source) => source,
        Err(error) => {
            return emit(
                io::stderr(),
                &format!("error: cannot read {path}: {error}"),
                ExitCode::from(1),
            );
        }
    };

    let events: Vec<Event> = match serde_json::from_str(&source) {
        Ok(events) => events,
        Err(error) => {
            return emit(
                io::stderr(),
                &format!("error: invalid event log: {error}"),
                ExitCode::from(1),
            );
        }
    };

    let context = match ExecutionContext::from_events(events) {
        Ok(context) => context,
        Err(error) => return emit(io::stderr(), &format!("error: {error}"), ExitCode::from(1)),
    };

    let mut lines = vec![context.summary()];
    lines.extend(context.events().iter().flat_map(Event::lines));

    emit(io::stdout(), &lines.join("\n"), ExitCode::SUCCESS)
}

fn config_check(overrides: Overrides) -> ExitCode {
    match config::resolve(overrides) {
        Ok(config) => {
            let report = format!(
                "base_url  {}\nmodel     {}\napi_key   set (redacted)\nsource    {}",
                config.base_url, config.model, config.api_key_source
            );

            emit(io::stdout(), &report, ExitCode::SUCCESS)
        }
        Err(error) => emit(io::stderr(), &format!("error: {error}"), ExitCode::from(2)),
    }
}

fn provider_check(echo_request: bool) -> ExitCode {
    let config = match config::resolve(Overrides::default()) {
        Ok(config) => config,
        Err(error) => return emit(io::stderr(), &format!("error: {error}"), ExitCode::from(2)),
    };

    if echo_request {
        return echo_request_body(&config.model);
    }

    let client = match LlmClient::new(&config) {
        Ok(client) => client,
        Err(error) => return emit(io::stderr(), &format!("error: {error}"), ExitCode::from(1)),
    };

    let started = Instant::now();
    let request = LlmRequest::new(
        config.model.clone(),
        vec![ContentItem::Message {
            role: MessageRole::User,
            content: CHECK_PROMPT.to_owned(),
        }],
    );
    let response = client.chat(&request.wire());

    if let Some(error) = response.error {
        return emit(io::stderr(), &format!("error: {error}"), ExitCode::from(1));
    }

    let latency_ms = started.elapsed().as_millis();

    let report = format!(
        "model={} status=ok prompt_tokens={} completion_tokens={} latency_ms={latency_ms}",
        config.model, response.usage.prompt_tokens, response.usage.completion_tokens
    );

    emit(io::stdout(), &report, ExitCode::SUCCESS)
}

/// The request `provider check` would send, printed instead of sent.
///
/// The shape is fixed here so the proof is byte-stable: one instruction, one
/// user turn, no tools, no tool choice. The model comes from the config and the
/// key never appears in a body.
fn echo_request_body(model: &str) -> ExitCode {
    let mut request = LlmRequest::new(
        model,
        vec![ContentItem::Message {
            role: MessageRole::User,
            content: "ping".to_owned(),
        }],
    );
    request.instructions = vec!["You are a helpful assistant.".to_owned()];

    match serde_json::to_string(&request.wire()) {
        Ok(body) => emit(io::stdout(), &body, ExitCode::SUCCESS),
        Err(error) => emit(
            io::stderr(),
            &format!("error: cannot render the request: {error}"),
            ExitCode::from(1),
        ),
    }
}

/// The run's tools: the built-in calculator, plus every tool an `--mcp` server
/// exposes. A server that cannot be reached fails the run before the first
/// provider call, with one error line and no partial registry.
fn build_registry(server: Option<McpSpec>) -> Result<ToolRegistry, String> {
    let mut registry = tools::registry();

    let Some(spec) = server else {
        return Ok(registry);
    };

    let proxies = mcp::connect_tools(&spec.command, spec.name.as_deref())
        .map_err(|error| error.to_string())?;

    for proxy in proxies {
        registry
            .register(Box::new(proxy))
            .map_err(|error| error.to_string())?;
    }

    Ok(registry)
}

/// The bounded tool loop.
///
/// One request carries the whole message list and the tool definitions. A
/// response with no tool calls and text is the answer; a response with calls is
/// executed, appended as an assistant turn plus one `tool` turn per call, and
/// sent again. A failed call is an observation the model may recover from, so
/// only a provider failure or the step cap ends the run early.
fn ask(prompt: &str, overrides: Overrides, traced: bool, mcp: Option<McpSpec>) -> ExitCode {
    let config = match config::resolve(overrides) {
        Ok(config) => config,
        Err(error) => return emit(io::stderr(), &format!("error: {error}"), ExitCode::from(2)),
    };

    let mut trace = traced.then(|| Trace::new(io::stderr()));

    trace_line(&mut trace, "run.started", &format!("input={prompt:?}"));

    let client = match LlmClient::new(&config) {
        Ok(client) => client,
        Err(error) => {
            trace_line(&mut trace, "run.finished", "status=failed");
            return emit(io::stderr(), &format!("error: {error}"), ExitCode::from(1));
        }
    };

    let registry = match build_registry(mcp) {
        Ok(registry) => registry,
        Err(error) => {
            trace_line(&mut trace, "run.finished", "status=failed");
            return emit(io::stderr(), &format!("error: {error}"), ExitCode::from(1));
        }
    };

    let definitions = registry.definitions();
    let mut usage = Usage::default();

    // The run's log is the only source of the request's contents. The user's
    // input is the first event, appended before any provider call; each response
    // and its tool results are appended as they happen, so the next request is a
    // fold of what already occurred. T-v03-04 replaces this loop with `Agent`.
    let mut context = ExecutionContext::new(new_run_id());
    context.append_one(
        Author::User,
        ContentItem::Message {
            role: MessageRole::User,
            content: prompt.to_owned(),
        },
    );

    for _ in 0..MAX_STEPS {
        let contents: Vec<ContentItem> = context
            .events()
            .iter()
            .flat_map(|event| event.content.iter().cloned())
            .collect();
        let mut request = LlmRequest::new(config.model.clone(), contents);
        request.tools = definitions.clone();

        let wire = request.wire();

        trace_line(
            &mut trace,
            "provider.request",
            &format!("model={} messages={}", config.model, wire.messages.len()),
        );

        let response = client.chat(&wire);

        if let Some(error) = response.error {
            trace_line(&mut trace, "run.finished", "status=failed");
            return emit(io::stderr(), &format!("error: {error}"), ExitCode::from(1));
        }

        // The run's totals span every request, so the printed line is the sum
        // for the run and not just the last call's usage.
        usage.prompt_tokens += response.usage.prompt_tokens;
        usage.completion_tokens += response.usage.completion_tokens;

        trace_line(
            &mut trace,
            "provider.response",
            &format!(
                "tokens={}/{} finish={}",
                response.usage.prompt_tokens,
                response.usage.completion_tokens,
                response.finish_reason.as_deref().unwrap_or("unknown"),
            ),
        );

        let mut text: Option<String> = None;
        let mut calls: Vec<(String, String, Value)> = Vec::new();

        for item in &response.content {
            match item {
                ContentItem::Message {
                    role: MessageRole::Assistant,
                    content,
                } => {
                    text.get_or_insert_with(|| content.clone());
                }
                ContentItem::ToolCall {
                    tool_call_id,
                    name,
                    arguments,
                } => calls.push((tool_call_id.clone(), name.clone(), arguments.clone())),
                _ => {}
            }
        }

        // The response is one agent event whether it carries text, calls, or
        // both, which is what makes the assistant turn one wire message.
        if !response.content.is_empty() {
            context.append(Author::Agent, response.content.clone());
        }

        if calls.is_empty() {
            // No calls but no text either: there is nothing to print, so ask
            // again rather than treating an empty string as the answer. The
            // step cap still bounds the run.
            let Some(text) = text else {
                continue;
            };

            trace_line(&mut trace, "run.finished", "status=ok");

            let total = usage.prompt_tokens + usage.completion_tokens;
            let report = format!(
                "{}\ntokens: prompt={} completion={} total={total}",
                text.trim_end_matches('\n'),
                usage.prompt_tokens,
                usage.completion_tokens,
            );

            return emit(io::stdout(), &report, ExitCode::SUCCESS);
        }

        let mut results = Vec::with_capacity(calls.len());

        for (tool_call_id, name, arguments) in calls {
            // Only a JSON object is a usable call. Anything else still reached
            // us as a call the provider made, so it is answered with an error
            // observation and the tool is never invoked; the model may correct
            // the arguments on the next turn.
            if let Value::Object(_) = &arguments {
                let displayed = arguments.to_string();
                let outcome = registry.run(&name, &context, &arguments);
                let (status, observation) = match outcome {
                    Ok(result) => (ToolStatus::Success, result),
                    Err(error) => (ToolStatus::Error, format!("error: {error}")),
                };

                // The call and its outcome are one line each on stderr, so
                // stdout stays the answer and its usage. A broken stderr does
                // not fail the run, matching the trace.
                let _ = writeln!(io::stderr(), "[tool] {name} {displayed} -> {observation}");

                results.push(ContentItem::ToolResult {
                    tool_call_id,
                    name,
                    status,
                    content: vec![observation],
                });

                continue;
            }

            let raw = match &arguments {
                Value::String(raw) => raw.clone(),
                other => other.to_string(),
            };
            let detail = serde_json::from_str::<Value>(&raw).err().map_or_else(
                || "arguments must be a JSON object".to_owned(),
                |error| error.to_string(),
            );
            let observation = format!("invalid arguments: {detail}");

            let _ = writeln!(io::stderr(), "[tool] {name} {raw} -> error: {observation}");

            results.push(ContentItem::ToolResult {
                tool_call_id,
                name,
                status: ToolStatus::Error,
                content: vec![observation],
            });
        }

        // The results are a second agent event in the same step, so the next
        // request carries them as `tool`-role messages.
        context.append(Author::Agent, results);
    }

    trace_line(&mut trace, "run.finished", "status=failed");

    emit(
        io::stderr(),
        &format!("error: tool loop did not finish within {MAX_STEPS} steps"),
        ExitCode::from(1),
    )
}

/// A trace line never fails the run: a broken stderr has nowhere to report the
/// failure anyway. `Trace` itself still keeps the sequence contiguous.
fn trace_line(trace: &mut Option<Trace<io::Stderr>>, kind: &str, fields: &str) {
    if let Some(trace) = trace {
        let _ = trace.line(kind, fields);
    }
}

fn emit(mut stream: impl Write, line: &str, code: ExitCode) -> ExitCode {
    if writeln!(stream, "{line}")
        .and_then(|()| stream.flush())
        .is_err()
    {
        return ExitCode::from(2);
    }

    code
}
