use std::borrow::Cow;
use std::io::{self, Write};
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use kennel::agent::{Agent, AgentEvent, RunStatus};
use kennel::callbacks::Approval;
use kennel::config::{self, DEFAULT_CONTEXT_THRESHOLD, Overrides};
use kennel::context::{ContentItem, Event, ExecutionContext, MessageRole, ToolStatus};
use kennel::llm::{Chat, LlmClient};
use kennel::mcp;
use kennel::memory::{ContextOptimizer, Policy};
use kennel::rag::{self, ChunkConfig, Hit, Listing};
use kennel::registry::ToolRegistry;
use kennel::replay::ReplayClient;
use kennel::request::LlmRequest;
use kennel::state;
use kennel::tools;
use kennel::tools::final_answer::{FinalAnswer, NAME as FINAL_ANSWER};
use kennel::tools::search_knowledge::SearchKnowledge;
use kennel::trace::Trace;
use rusqlite::Connection;
use serde_json::Value;

const USAGE: &str = "Usage: kennel [OPTIONS]";
const CHECK_PROMPT: &str = "Reply with the single word: ok";

/// A run may ask the provider at most this many times. A model that keeps
/// calling tools without answering is stopped here rather than looping forever;
/// `--max-steps` overrides it for one run.
const MAX_STEPS: u32 = 8;

/// What the agent is told when `--corpus` attaches a knowledge base.
///
/// Citation enforcement is this instruction and the mocks in
/// `tests/search_knowledge.rs`, nothing more: an uncited answer is a run that
/// succeeded without a source, and a post-run check that failed it would be a
/// second contract the tool result already makes possible to satisfy — every
/// citation the model can copy is one the tool returned.
const KNOWLEDGE_INSTRUCTION: &str = "You have a knowledge base through the search_knowledge tool. \
Use it for questions it may answer. Cite the exact citations it returns in square brackets, for \
example [document#2]. Never cite a source the tool did not return.";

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
        /// Boxed because it is the largest field in the enum; the rest of the
        /// variant stays direct, matching the parser's shape.
        overrides: Box<Overrides>,
        trace: bool,
        max_steps: u32,
        mcp: Option<McpSpec>,
        /// The JSON Schema file that makes the answer structured.
        output: Option<String>,
        /// The recorded provider responses to replay instead of calling one.
        replay: Option<String>,
        /// The knowledge base this run may search through `search_knowledge`.
        corpus: Option<String>,
        /// The tools the operator must approve before each call.
        approve: Vec<String>,
        /// How much of the log each request carries.
        context: Policy,
        /// The estimated request size below which `context` is not applied.
        context_threshold: u32,
        /// The model a summary strategy calls.
        context_model: Option<String>,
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
    CorpusAdd {
        path: String,
        name: String,
        config: ChunkConfig,
        /// `--embedding-model`, the only flag that overrides the config's
        /// embedding model.
        embedding_model: Option<String>,
    },
    CorpusList,
    CorpusRemove(String),
    Search {
        query: String,
        corpus: String,
        k: usize,
        min_score: f32,
        mode: SearchMode,
    },
}

/// Which retrieval path `kennel search` takes.
///
/// `Auto` is the cosine path, with the keyword path as a fallback for the one case
/// it answers better: a vector-ready corpus that produced no hit at or above the
/// threshold. A corpus with nothing to rank — no pinned model or no vector — stays
/// the no-op it was at T-v04-02 rather than becoming a keyword answer, because the
/// fallback exists for a near miss, not to change what an idle corpus means.
/// `Keyword` is the term-coverage path alone: any corpus, no config, no request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SearchMode {
    Auto,
    Keyword,
}

/// The MCP server one run is given. `name` defaults to the command's derived
/// name, so `--name` is only needed when two servers would collide.
struct McpSpec {
    command: String,
    name: Option<String>,
}

/// The optional wiring a run may be given beyond its prompt and provider.
///
/// They travel together because they are one decision — what this run is
/// attached to — and one value keeps [`ask`]'s signature readable rather than a
/// positional parameter each.
struct RunAttachments<'a> {
    /// The JSON Schema file that makes the answer structured.
    output: Option<&'a str>,
    /// The recorded provider responses to replay instead of calling one.
    replay: Option<&'a str>,
    /// The knowledge base `search_knowledge` reads.
    corpus: Option<&'a str>,
    /// The tools the operator approves at stdin before each call.
    approve: &'a [String],
    /// How much of the log each request carries.
    context: Policy,
    /// The estimated request size below which `context` is not applied.
    context_threshold: u32,
    /// The model a summary strategy calls.
    context_model: Option<String>,
}

/// The two context knobs a run hands the optimizer.
///
/// They travel together because they are one decision — when a strategy applies
/// and which model summarizes — and one value keeps the provider build's return
/// readable.
struct ContextSettings {
    threshold: u32,
    model: Option<String>,
}

/// The provider one run talks to, live or recorded.
///
/// `ask` holds this rather than a concrete client, so it has no live-vs-replay
/// branch of its own: the loop sees one [`Chat`] either way.
enum RunProvider {
    Live { client: LlmClient, model: String },
    Replay { client: ReplayClient, model: String },
}

impl RunProvider {
    /// Resolves the provider before anything is sent, and with it the two context
    /// knobs the optimizer reads.
    ///
    /// A replay fixture skips the config entirely — no key, no base URL, no
    /// model — and its model is the fixed `"replay"`, since the recorded
    /// responses ignore the request model. `--model` and `--base-url` are
    /// therefore accepted but ignored with `--replay`; the context threshold and
    /// model fall back to the CLI's own values because there is no config to
    /// resolve them from.
    ///
    /// The exit codes are the CLI's existing ones: a config or fixture failure
    /// is a usage error (2), while a live client that cannot be built is a
    /// failed call (1).
    fn build(
        replay: Option<&str>,
        overrides: Overrides,
        fallback: ContextSettings,
    ) -> Result<(Self, ContextSettings), (ExitCode, String)> {
        if let Some(path) = replay {
            let client =
                ReplayClient::from_path(path).map_err(|error| (ExitCode::from(2), error))?;

            return Ok((
                RunProvider::Replay {
                    client,
                    model: "replay".to_owned(),
                },
                fallback,
            ));
        }

        let config =
            config::resolve(overrides).map_err(|error| (ExitCode::from(2), error.to_string()))?;
        let client =
            LlmClient::new(&config).map_err(|error| (ExitCode::from(1), error.to_string()))?;
        let settings = ContextSettings {
            threshold: config.context_threshold,
            model: Some(config.context_model.clone()),
        };

        Ok((
            RunProvider::Live {
                client,
                model: config.model,
            },
            settings,
        ))
    }

    fn chat(&self) -> &dyn Chat {
        match self {
            RunProvider::Live { client, .. } => client,
            RunProvider::Replay { client, .. } => client,
        }
    }

    fn model(&self) -> &str {
        match self {
            RunProvider::Live { model, .. } => model,
            RunProvider::Replay { model, .. } => model,
        }
    }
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
            max_steps,
            mcp,
            output,
            replay,
            corpus,
            approve,
            context,
            context_threshold,
            context_model,
        } => ask(
            &prompt,
            *overrides,
            trace,
            max_steps,
            mcp,
            RunAttachments {
                output: output.as_deref(),
                replay: replay.as_deref(),
                corpus: corpus.as_deref(),
                approve: &approve,
                context,
                context_threshold,
                context_model,
            },
        ),
        Command::ToolSchema(name) => tool_schema(&name),
        Command::ToolRun { name, args, mcp } => tool_run(&name, &args, mcp),
        Command::ToolsList => tools_list(),
        Command::McpList { command, name } => mcp_list(&command, name.as_deref()),
        Command::ContextShow(path) => context_show(&path),
        Command::CorpusAdd {
            path,
            name,
            config,
            embedding_model,
        } => corpus_add(&path, &name, config, embedding_model),
        Command::CorpusList => corpus_list(),
        Command::CorpusRemove(name) => corpus_remove(&name),
        Command::Search {
            query,
            corpus,
            k,
            min_score,
            mode,
        } => search(&query, &corpus, k, min_score, mode),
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
        Some("corpus") => parse_corpus(&args[1..]),
        Some("search") => parse_search(&args[1..]),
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
/// `--max-steps` takes one positive count; `--output` takes the path of a JSON
/// Schema file, whose value is required; `--name` only makes sense with
/// `--mcp`, so it alone is a usage error.
///
/// `--replay <file>` also takes a required value: the path of a recorded
/// provider-response fixture. It replaces the live provider for the run, so
/// `--model` and `--base-url` are accepted but ignored, and no config or key is
/// needed.
///
/// `--corpus <name>` attaches a knowledge base for the run: the `search_knowledge`
/// tool is registered and the agent is instructed to cite its results. Its value is
/// required and non-blank, and it is refused together with `--replay`, which by
/// contract resolves no config and reaches no network.
///
/// `--approve <tool[,tool…]>` gates the named tools behind a prompt on stdin and
/// may repeat; the values accumulate. Each value is a comma-separated list, and
/// an empty entry anywhere in it — a blank value, a leading or trailing comma —
/// is a usage error rather than a gate that silently covers nothing. A name no
/// tool carries is not checked against the registry: it simply never prompts.
///
/// `--context <policy>` selects how much of the log each request carries:
/// `off` (the default), `sliding:N`, `compact`, `summarize` or
/// `hierarchical:N`. A missing value and a policy the grammar rejects are both
/// usage errors. The two policies that need a summary are refused together with
/// `--replay`, which by contract has no live provider to summarize with.
///
/// `--context-threshold <u32>` is the estimated request size below which the
/// policy is not applied; `0` is valid and makes it apply on every request. A
/// missing value, a non-numeric one or one that overflows `u32` is a usage
/// error. `--context-model <model>` is the model a summary strategy calls; its
/// value is required and non-blank.
fn parse_ask(args: &[String]) -> Command {
    let mut overrides = Overrides::default();
    let mut words: Vec<&str> = Vec::new();
    let mut trace = false;
    let mut max_steps = MAX_STEPS;
    let mut mcp_command: Option<String> = None;
    let mut mcp_name: Option<String> = None;
    let mut output: Option<String> = None;
    let mut replay: Option<String> = None;
    let mut corpus: Option<String> = None;
    let mut approve: Vec<String> = Vec::new();
    let mut context = Policy::Off;
    let mut context_threshold = DEFAULT_CONTEXT_THRESHOLD;
    let mut context_model: Option<String> = None;
    let mut rest = args.iter();

    while let Some(arg) = rest.next() {
        if arg == "--trace" {
            trace = true;
            continue;
        }

        let slot = match arg.as_str() {
            "--model" => &mut overrides.model,
            "--base-url" => &mut overrides.base_url,
            "--max-steps" => {
                match rest.next().and_then(|value| value.parse::<u32>().ok()) {
                    Some(value) if value > 0 => max_steps = value,
                    _ => return Command::Usage,
                }
                continue;
            }
            "--mcp" => {
                match rest.next() {
                    Some(value) => mcp_command = Some(value.clone()),
                    None => return Command::Usage,
                }
                continue;
            }
            "--output" => {
                match rest.next() {
                    Some(value) => output = Some(value.clone()),
                    None => return Command::Usage,
                }
                continue;
            }
            "--replay" => {
                match rest.next() {
                    Some(value) => replay = Some(value.clone()),
                    None => return Command::Usage,
                }
                continue;
            }
            "--corpus" => {
                match rest.next().filter(|value| !value.trim().is_empty()) {
                    Some(value) => corpus = Some(value.clone()),
                    None => return Command::Usage,
                }
                continue;
            }
            "--context" => {
                let value = match rest.next() {
                    Some(value) => value,
                    None => return Command::Usage,
                };

                context = match Policy::parse(value) {
                    Ok(policy) => policy,
                    Err(_) => return Command::Usage,
                };

                continue;
            }
            "--context-threshold" => {
                match rest.next().and_then(|value| value.parse::<u32>().ok()) {
                    Some(value) => {
                        context_threshold = value;
                        overrides.context_threshold = Some(value);
                    }
                    None => return Command::Usage,
                }
                continue;
            }
            "--context-model" => {
                match rest.next().filter(|value| !value.trim().is_empty()) {
                    Some(value) => {
                        context_model = Some(value.clone());
                        overrides.context_model = Some(value.clone());
                    }
                    None => return Command::Usage,
                }
                continue;
            }
            "--approve" => {
                let value = match rest.next() {
                    Some(value) => value,
                    None => return Command::Usage,
                };

                for name in value.split(',') {
                    let name = name.trim();

                    if name.is_empty() {
                        return Command::Usage;
                    }

                    approve.push(name.to_owned());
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

    // Replay is no-config, no-key and no-network by contract; attaching a corpus
    // would need a key to embed the query, so the pair is refused rather than
    // half-honoured.
    if replay.is_some() && corpus.is_some() {
        return Command::Usage;
    }

    // A summary policy needs a live provider for its own call; replay has none,
    // so the pair is refused rather than silently running without the summary.
    if replay.is_some() && context.needs_summary() {
        return Command::Usage;
    }

    let mcp = match (mcp_command, mcp_name) {
        (Some(command), name) => Some(McpSpec { command, name }),
        (None, None) => None,
        (None, Some(_)) => return Command::Usage,
    };

    Command::Ask {
        prompt,
        overrides: Box::new(overrides),
        trace,
        max_steps,
        mcp,
        output,
        replay,
        corpus,
        approve,
        context,
        context_threshold,
        context_model,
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

/// `corpus add <dir|file> [flags]`, `corpus list` and `corpus remove <name>`.
///
/// The three subcommands are separate shapes: `list` takes nothing and `remove`
/// takes exactly one name, so a stray flag is a usage error rather than
/// something to ignore. An empty name is refused for `remove` for the same
/// reason `add` refuses one: it would reach the state file as a knowledge base
/// nothing can cite.
fn parse_corpus(args: &[String]) -> Command {
    match args {
        [subcommand, rest @ ..] if subcommand == "add" => parse_corpus_add(rest),
        [subcommand] if subcommand == "list" => Command::CorpusList,
        [subcommand, name] if subcommand == "remove" && !name.trim().is_empty() => {
            Command::CorpusRemove(name.clone())
        }
        _ => Command::Usage,
    }
}

/// Flags may sit on either side of the path, matching `ask` and `tool run`;
/// repeated flags overwrite. `--name` is required, and the chunk window is
/// validated here so `--size 0` or an overlap that is not smaller than the size
/// is a usage error before the state file is touched. An empty name is refused
/// for the same reason: it would be a knowledge base nothing can cite.
/// `--embedding-model` is the only flag that reaches the embedding model.
fn parse_corpus_add(args: &[String]) -> Command {
    let mut path: Option<String> = None;
    let mut name: Option<String> = None;
    let mut embedding_model: Option<String> = None;
    let mut size = rag::DEFAULT_SIZE;
    let mut overlap = rag::DEFAULT_OVERLAP;
    let mut rest = args.iter();

    while let Some(arg) = rest.next() {
        match arg.as_str() {
            "--name" => match rest.next() {
                Some(value) => name = Some(value.clone()),
                None => return Command::Usage,
            },
            "--embedding-model" => match rest.next() {
                Some(value) => embedding_model = Some(value.clone()),
                None => return Command::Usage,
            },
            "--size" => match rest.next().and_then(|value| value.parse::<u32>().ok()) {
                Some(value) if value > 0 => size = value as usize,
                _ => return Command::Usage,
            },
            "--overlap" => match rest.next().and_then(|value| value.parse::<u32>().ok()) {
                Some(value) => overlap = value as usize,
                None => return Command::Usage,
            },
            other if other.starts_with('-') => return Command::Usage,
            other if path.is_none() => path = Some(other.to_owned()),
            _ => return Command::Usage,
        }
    }

    let (Some(path), Some(name)) = (path, name) else {
        return Command::Usage;
    };

    if name.trim().is_empty() {
        return Command::Usage;
    }

    let Ok(config) = ChunkConfig::new(size, overlap) else {
        return Command::Usage;
    };

    Command::CorpusAdd {
        path,
        name,
        config,
        embedding_model,
    }
}

/// `search "<query>" --corpus <name> [--k N] [--min-score F] [--mode auto|keyword]`.
///
/// The query is every non-flag word, so an unquoted query works as well as a
/// quoted one and flags may sit on either side of it, matching `ask`. `--corpus`
/// is required because there is no default corpus. `--k` is a positive integer
/// and `--min-score` a float in `0.0..=1.0`: a bad value is a usage error before
/// the state file or the provider is touched, and an empty query is refused
/// rather than embedded. A blank `--corpus` value is refused for the same reason
/// `corpus add` refuses a blank `--name`: it would be a knowledge base nothing can
/// cite. `--mode` takes exactly `auto` (the default) or `keyword`; anything else,
/// including a missing value, is a usage error.
fn parse_search(args: &[String]) -> Command {
    let mut words: Vec<&str> = Vec::new();
    let mut corpus: Option<String> = None;
    let mut k = rag::DEFAULT_K;
    let mut min_score = rag::DEFAULT_MIN_SCORE;
    let mut mode = SearchMode::Auto;
    let mut rest = args.iter();

    while let Some(arg) = rest.next() {
        match arg.as_str() {
            "--corpus" => match rest.next() {
                Some(value) => corpus = Some(value.clone()),
                None => return Command::Usage,
            },
            "--k" => match rest.next().and_then(|value| value.parse::<usize>().ok()) {
                Some(value) if value > 0 => k = value,
                _ => return Command::Usage,
            },
            "--min-score" => match rest.next().and_then(|value| value.parse::<f32>().ok()) {
                Some(value) if (0.0..=1.0).contains(&value) => min_score = value,
                _ => return Command::Usage,
            },
            "--mode" => match rest.next().map(String::as_str) {
                Some("auto") => mode = SearchMode::Auto,
                Some("keyword") => mode = SearchMode::Keyword,
                _ => return Command::Usage,
            },
            other if other.starts_with('-') => return Command::Usage,
            other => words.push(other),
        }
    }

    let Some(corpus) = corpus.filter(|corpus| !corpus.trim().is_empty()) else {
        return Command::Usage;
    };

    let query = words.join(" ");

    if query.trim().is_empty() {
        return Command::Usage;
    }

    Command::Search {
        query,
        corpus,
        k,
        min_score,
        mode,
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
        // An empty result is "nothing to print", not an empty line: an empty
        // file and an empty directory both answer with no output at all, the
        // same way `tools list` answers with none.
        Ok(result) if result.is_empty() => ExitCode::SUCCESS,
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

/// `corpus add <dir|file> --name <kb>`: one line reporting what this run
/// ingested. The counts are the run's, not the corpus's total, so re-adding an
/// unchanged directory prints the same line and replaces the same chunks.
///
/// Ingesting now needs the provider: every chunk is embedded, so a missing key or
/// base URL is a config error (exit 2) before the state file is opened, and a
/// provider failure is one `error:` line and exit 1 with the corpus unchanged.
/// `--embedding-model` is the flag that overrides the resolved model; the printed
/// line stays the shape it had before embeddings existed.
fn corpus_add(
    path: &str,
    name: &str,
    chunk: ChunkConfig,
    embedding_model: Option<String>,
) -> ExitCode {
    let overrides = Overrides {
        embedding_model,
        ..Overrides::default()
    };
    let embedder = match embedder_for(overrides) {
        Ok(embedder) => embedder,
        Err(code) => return code,
    };

    // The target is stat'd before the state file is opened: a path that cannot be
    // read is exit 1 and must not create an empty state file just to report it.
    // `rag::add` checks it again, so the library keeps its own guarantee.
    if let Err(source) = std::fs::metadata(Path::new(path)) {
        let error = rag::RagError::Read {
            path: Path::new(path).to_owned(),
            source,
        };

        return emit(io::stderr(), &format!("error: {error}"), ExitCode::from(1));
    }

    let connection = match state::open() {
        Ok(connection) => connection,
        Err(error) => return emit(io::stderr(), &format!("error: {error}"), ExitCode::from(1)),
    };

    match rag::add(&connection, &embedder, Path::new(path), name, chunk) {
        Ok(ingest) => emit(
            io::stdout(),
            &format!(
                "{name}: {} documents, {} chunks (size={} overlap={})",
                ingest.documents, ingest.chunks, chunk.size, chunk.overlap
            ),
            ExitCode::SUCCESS,
        ),
        Err(error) => emit(io::stderr(), &format!("error: {error}"), ExitCode::from(1)),
    }
}

/// Opens the state file only when it is already there.
///
/// `Ok(None)` means the file does not exist yet, and the caller decides what that
/// means: an empty corpus for `corpus list`, a missing knowledge base for
/// `corpus remove` and `search`. Every other failure has already been printed and
/// is carried as the exit code, so the three read-only commands share one
/// prologue — and none of them creates a state file just to report that nothing
/// exists.
fn open_state_if_present() -> Result<Option<Connection>, ExitCode> {
    let path = match state::path() {
        Ok(path) => path,
        Err(error) => {
            return Err(emit(
                io::stderr(),
                &format!("error: {error}"),
                ExitCode::from(1),
            ));
        }
    };

    match std::fs::metadata(&path) {
        Ok(_) => {}
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(emit(
                io::stderr(),
                &format!("error: cannot read {}: {error}", path.display()),
                ExitCode::from(1),
            ));
        }
    }

    match state::open() {
        Ok(connection) => Ok(Some(connection)),
        Err(error) => Err(emit(
            io::stderr(),
            &format!("error: {error}"),
            ExitCode::from(1),
        )),
    }
}

/// Resolves the embedding provider for the two commands that need one.
///
/// `Ok` carries a client ready to embed; a config failure is exit 2 and a client
/// that cannot be built is exit 1, and each has already been printed. `corpus add`
/// and `search` share this prologue so the exit-code policy has one home — and
/// neither caller re-decides which failure gets which code.
fn embedder_for(overrides: Overrides) -> Result<rag::Embedder, ExitCode> {
    let config = match config::resolve_embeddings(overrides) {
        Ok(config) => config,
        Err(error) => {
            return Err(emit(
                io::stderr(),
                &format!("error: {error}"),
                ExitCode::from(2),
            ));
        }
    };

    match rag::Embedder::new(&config) {
        Ok(embedder) => Ok(embedder),
        Err(error) => Err(emit(
            io::stderr(),
            &format!("error: {error}"),
            ExitCode::from(1),
        )),
    }
}

/// `corpus list`: one aligned line per knowledge base, sorted by name. A state
/// file that does not exist yet is an empty corpus, so this reads it only when
/// it is there and never creates one to report that nothing exists.
fn corpus_list() -> ExitCode {
    let connection = match open_state_if_present() {
        Ok(Some(connection)) => connection,
        Ok(None) => return ExitCode::SUCCESS,
        Err(code) => return code,
    };

    let listings = match rag::list(&connection) {
        Ok(listings) => listings,
        Err(error) => return emit(io::stderr(), &format!("error: {error}"), ExitCode::from(1)),
    };

    let rendered = render_listings(&listings);

    if rendered.is_empty() {
        return ExitCode::SUCCESS;
    }

    emit(io::stdout(), &rendered, ExitCode::SUCCESS)
}

/// One aligned line per knowledge base, in the order given. The columns are
/// padded in characters rather than bytes, so the rows line up whatever the
/// names contain; an empty slice renders nothing.
fn render_listings(listings: &[Listing]) -> String {
    let name_width = max_width(listings, |listing| Cow::Borrowed(listing.name.as_str()));
    let root_width = max_width(listings, |listing| Cow::Borrowed(listing.root.as_str()));
    let documents_width = max_width(listings, |listing| {
        Cow::Owned(format!("{} documents", listing.documents))
    });

    let lines: Vec<String> = listings
        .iter()
        .map(|listing| {
            let documents = format!("{} documents", listing.documents);

            format!(
                "{:<name_width$}  {:<root_width$}  {documents:<documents_width$}  {} chunks",
                listing.name, listing.root, listing.chunks
            )
        })
        .collect();

    lines.join("\n")
}

/// The widest cell in a column, in characters rather than bytes, so the padding
/// the rows use lines up whatever the names contain.
fn max_width<'a>(listings: &'a [Listing], project: impl Fn(&'a Listing) -> Cow<'a, str>) -> usize {
    listings
        .iter()
        .map(|listing| project(listing).chars().count())
        .max()
        .unwrap_or(0)
}

/// `corpus remove <name>`: deletes the knowledge base, its documents and their
/// chunks in one cascade and reports what went with it. A name that is not
/// there is an error, not a silent success — and, like `corpus list`, a state
/// file that does not exist yet is read only when it is there, so the command
/// never creates one just to report that nothing exists.
fn corpus_remove(name: &str) -> ExitCode {
    let connection = match open_state_if_present() {
        Ok(Some(connection)) => connection,
        Ok(None) => return missing_knowledge_base(name),
        Err(code) => return code,
    };

    match rag::remove(&connection, name) {
        Ok(removal) => emit(
            io::stdout(),
            &format!(
                "removed {name} ({} documents, {} chunks)",
                removal.documents, removal.chunks
            ),
            ExitCode::SUCCESS,
        ),
        Err(error) => emit(io::stderr(), &format!("error: {error}"), ExitCode::from(1)),
    }
}

/// `search "<query>" --corpus <name> [--mode auto|keyword]`: the top-k chunks of
/// one knowledge base, one line each.
///
/// `auto`, the default, is the cosine path: the query is embedded with the model
/// the corpus was ingested with, so the config's default only matters for a corpus
/// that has none yet. [`rag::search::readiness`] answers, from the state file
/// alone, whether there is anything to rank and with which model: no state file and
/// no such name are a missing knowledge base, matching `corpus remove`, and no
/// pinned model or no embedded chunk is no hits. Only a ready corpus resolves the
/// config (a missing key or base URL is exit 2, like `ask`) and builds the
/// embedder, so a no-key machine is never asked to resolve config for a question
/// the state file already answers; having answered it, this hands the ready corpus
/// to the shared auto rule, [`rag::search::search_ready`].
///
/// `keyword` is the term-coverage path alone, on any corpus: no config is
/// resolved, no key is needed and no request is made, so a corpus ingested before
/// embeddings existed can be queried offline. Both modes share `--k`,
/// `--min-score`, the comparator and [`render_hits`], so one query contract
/// decides both. No hits is a successful answer that prints nothing at all.
fn search(query: &str, name: &str, k: usize, min_score: f32, mode: SearchMode) -> ExitCode {
    let connection = match open_state_if_present() {
        Ok(Some(connection)) => connection,
        Ok(None) => return missing_knowledge_base(name),
        Err(code) => return code,
    };

    if mode == SearchMode::Keyword {
        return match rag::keyword::search(&connection, name, query, k, min_score) {
            Ok(hits) => emit_hits(&hits),
            Err(error) => emit(io::stderr(), &format!("error: {error}"), ExitCode::from(1)),
        };
    }

    let readiness = match rag::search::readiness(&connection, name) {
        Ok(readiness) => readiness,
        Err(error) => return emit(io::stderr(), &format!("error: {error}"), ExitCode::from(1)),
    };

    match &readiness {
        rag::search::Readiness::Missing => return missing_knowledge_base(name),
        rag::search::Readiness::Idle => return ExitCode::SUCCESS,
        rag::search::Readiness::Ready(_) => {}
    }

    let embedder = match embedder_for(Overrides::default()) {
        Ok(embedder) => embedder,
        Err(code) => return code,
    };

    match rag::search::search_ready(
        &connection,
        &embedder,
        name,
        &readiness,
        query,
        k,
        min_score,
    ) {
        Ok(hits) => emit_hits(&hits),
        Err(error) => emit(io::stderr(), &format!("error: {error}"), ExitCode::from(1)),
    }
}

/// The one rendering rule for both search modes: one line per hit, and nothing at
/// all when there is none.
fn emit_hits(hits: &[Hit]) -> ExitCode {
    let rendered = render_hits(hits);

    if rendered.is_empty() {
        return ExitCode::SUCCESS;
    }

    emit(io::stdout(), &rendered, ExitCode::SUCCESS)
}

/// The one answer for a name the state file does not hold, shared by the "no state
/// file" and "no such knowledge base" paths so both read as `corpus remove`.
fn missing_knowledge_base(name: &str) -> ExitCode {
    let missing = rag::RagError::MissingKnowledgeBase {
        name: name.to_owned(),
    };

    emit(
        io::stderr(),
        &format!("error: {missing}"),
        ExitCode::from(1),
    )
}

/// One line per hit: the score to two decimals, the citation padded to the
/// widest one in characters, then the snippet. An empty slice renders nothing, so
/// a query with no hit prints no line rather than a blank one.
fn render_hits(hits: &[Hit]) -> String {
    let width = hits
        .iter()
        .map(|hit| citation(hit).chars().count())
        .max()
        .unwrap_or(0);

    let lines: Vec<String> = hits
        .iter()
        .map(|hit| {
            format!(
                "{:.2}  {:<width$}  {}",
                hit.score,
                citation(hit),
                hit.snippet
            )
        })
        .collect();

    lines.join("\n")
}

fn citation(hit: &Hit) -> String {
    format!("{}#{}", hit.document, hit.ordinal)
}

fn config_check(overrides: Overrides) -> ExitCode {
    match config::resolve(overrides) {
        Ok(config) => {
            let report = format!(
                "base_url  {}\nmodel     {}\nembedding {}\ncontext   {}\nthreshold {}\napi_key   set (redacted)\nsource    {}",
                config.base_url,
                config.model,
                config.embedding_model,
                config.context_model,
                config.context_threshold,
                config.api_key_source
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

/// Reads the `--output` schema and compiles it once, before any provider call.
/// The file must exist, hold one JSON document and compile as a JSON Schema;
/// each failure is one `error: …` line the CLI exits 2 with.
fn load_output_schema(path: &str) -> Result<FinalAnswer, String> {
    let source =
        std::fs::read_to_string(path).map_err(|error| format!("cannot read {path}: {error}"))?;
    let schema: Value =
        serde_json::from_str(&source).map_err(|error| format!("invalid schema {path}: {error}"))?;

    FinalAnswer::new(schema).map_err(|error| format!("invalid schema {path}: {error}"))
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

/// `kennel ask` is a thin caller of [`Agent`]: it resolves the provider, builds
/// the registry, runs the loop and renders the events the loop reports.
///
/// The trace is step-grouped and lives on stderr; stdout carries the answer
/// (or the cap's partial text), the summed usage and the terminal
/// `status=… steps=…` line. Without `--trace` each call still prints its
/// `[tool]` line, which the trace replaces with `tool.call`/`tool.result`.
///
/// `--output <schema.json>` turns the answer into structured output: the schema
/// becomes a `final_answer` tool registered alongside the built-ins, the agent
/// forces that tool and the run ends on its successful call (T-v03-06). The
/// schema is read and compiled before the provider is contacted, so a bad file
/// is a usage error rather than a failed request.
///
/// `--replay <file>` replaces the live provider with [`ReplayClient`]: the
/// fixture is read and validated first, then the same loop runs the same tools
/// with no config, key or network. A bad fixture is one `error:` line and exit
/// 2, before any tool is built (T-v03-07).
///
/// `--corpus <name>` attaches a knowledge base: `search_knowledge` is registered
/// for this run and the agent is told to cite what it returns (T-v04-04). A name
/// the state file does not hold is [`missing_knowledge_base`]'s one line and exit
/// 1, raised before the first chat request; an idle corpus registers the tool,
/// which then answers `no hits` without a request. The corpus is attached with
/// the run's `--base-url`, so the flag reaches both the chat and the embedding
/// endpoint.
///
/// `--approve <tool>` installs the operator gate only when the list is not
/// empty: a gated run's callbacks are [`Approval`], which caps as well, and a
/// listed tool additionally stops at stdin before it executes (T-v04-06). An
/// ungated run keeps the agent's default [`kennel::callbacks::TruncateResults`],
/// so every run caps an oversized observation whether or not it prompts. A
/// denial is an observation, not a failed run: the model reads
/// `denied by operator` and the loop continues.
///
/// `--context <policy>` selects how much of the log each request carries
/// (T-v05-01), and `--context-threshold` the estimate below which it is not
/// applied. Under `--trace` every request reports one plain
/// `context: strategy=… applied=… kept=… dropped=… tokens_est=… threshold=…`
/// line followed by its `provider.request` line; without `--trace` stderr
/// carries only the tool lines it always did.
fn ask(
    prompt: &str,
    overrides: Overrides,
    traced: bool,
    max_steps: u32,
    mcp: Option<McpSpec>,
    attachments: RunAttachments<'_>,
) -> ExitCode {
    let RunAttachments {
        output,
        replay,
        corpus,
        approve,
        context,
        context_threshold,
        context_model,
    } = attachments;

    // The embedding client reads the same base URL the chat client does, and
    // `RunProvider::build` consumes the overrides; the clone is what lets a
    // `--base-url` flag reach `/embeddings` as well.
    let embedding_base_url = overrides.base_url.clone();

    let (provider, context_settings) = match RunProvider::build(
        replay,
        overrides,
        ContextSettings {
            threshold: context_threshold,
            model: context_model.clone(),
        },
    ) {
        Ok(built) => built,
        Err((code, error)) => return emit(io::stderr(), &format!("error: {error}"), code),
    };

    let output_tool = match output {
        Some(path) => match load_output_schema(path) {
            Ok(tool) => Some(tool),
            Err(error) => return emit(io::stderr(), &format!("error: {error}"), ExitCode::from(2)),
        },
        None => None,
    };
    let structured = output_tool.is_some();

    let mut trace = traced.then(|| Trace::new(io::stderr()));

    let mut registry = match build_registry(mcp) {
        Ok(registry) => registry,
        Err(error) => return emit(io::stderr(), &format!("error: {error}"), ExitCode::from(1)),
    };

    // The name is a constant and MCP tools are namespaced, so this cannot
    // collide with a built-in; a failure here would be a programming error the
    // registry reports rather than hides.
    if let Some(tool) = output_tool
        && let Err(error) = registry.register(Box::new(tool))
    {
        return emit(io::stderr(), &format!("error: {error}"), ExitCode::from(1));
    }

    let mut instructions = Vec::new();

    if let Some(name) = corpus {
        let connection = match open_state_if_present() {
            Ok(Some(connection)) => connection,
            Ok(None) => return missing_knowledge_base(name),
            Err(code) => return code,
        };

        // The name is checked before the embedder is built, so a corpus that is
        // not there is named without a config question first. An idle corpus is
        // not an error: the tool answers `no hits` when it is called.
        match rag::search::readiness(&connection, name) {
            Ok(rag::search::Readiness::Missing) => return missing_knowledge_base(name),
            Ok(rag::search::Readiness::Idle | rag::search::Readiness::Ready(_)) => {}
            Err(error) => {
                return emit(io::stderr(), &format!("error: {error}"), ExitCode::from(1));
            }
        }

        let embedder = match embedder_for(Overrides {
            base_url: embedding_base_url,
            ..Overrides::default()
        }) {
            Ok(embedder) => embedder,
            Err(code) => return code,
        };

        if let Err(error) =
            registry.register(Box::new(SearchKnowledge::new(connection, embedder, name)))
        {
            return emit(io::stderr(), &format!("error: {error}"), ExitCode::from(1));
        }

        instructions.push(KNOWLEDGE_INSTRUCTION.to_owned());
    }

    let mut agent = Agent::new("agent", instructions, provider.model(), registry, max_steps)
        .with_before_llm(Box::new(ContextOptimizer::new(
            context,
            context_settings.threshold,
            context_settings.model,
        )));

    // Only an actual gate replaces the default pair: `Approval` caps a result
    // too, but a run that gates nothing keeps `TruncateResults` and the same cap
    // either way.
    if !approve.is_empty() {
        agent = agent.with_callbacks(Box::new(Approval::new(approve.iter().cloned())));
    }

    if structured {
        agent = agent.with_output_tool(FINAL_ANSWER);
    }

    let mut on_event = |event: AgentEvent<'_>| match event {
        // The context report is a plain line, not a trace line: it answers what
        // the request did to the log before the request's own line arrives. Both
        // are stderr-only, and neither prints without `--trace`.
        AgentEvent::ProviderRequest {
            step,
            report,
            tokens_est,
            messages,
        } => {
            if traced {
                let mut stderr = io::stderr();

                let _ = writeln!(
                    stderr,
                    "context: strategy={} applied={} kept={} dropped={} \
                     tokens_est={tokens_est} threshold={}",
                    report.strategy, report.applied, report.kept, report.dropped, report.threshold
                );
                let _ = stderr.flush();

                trace_line(
                    &mut trace,
                    &format!("step={step} event=provider.request messages={messages}"),
                );
            }
        }
        // A tool-call turn is represented by the call and result lines that
        // follow it; only the turn that ended the run is worth a line of its
        // own.
        AgentEvent::ProviderResponse {
            step, final_answer, ..
        } => {
            if final_answer {
                trace_line(
                    &mut trace,
                    &format!("step={step} event=provider.response final=true"),
                );
            }
        }
        AgentEvent::ToolCall { step, name, args } => {
            trace_line(
                &mut trace,
                &format!("step={step} event=tool.call tool={name} args={args}"),
            );
        }
        // The call and its outcome are stderr-only; stdout stays the answer,
        // its usage and the terminal status. A broken stderr does not fail the
        // run, matching the trace.
        AgentEvent::ToolResult {
            step,
            name,
            args,
            status,
            observation,
        } => {
            if traced {
                let line = match status {
                    ToolStatus::Success => {
                        format!("step={step} event=tool.result ok=true output={observation:?}")
                    }
                    ToolStatus::Error => {
                        let error = observation.strip_prefix("error: ").unwrap_or(observation);

                        format!("step={step} event=tool.result ok=false error={error:?}")
                    }
                };

                trace_line(&mut trace, &line);
            } else {
                let _ = writeln!(io::stderr(), "[tool] {name} {args} -> {observation}");
            }
        }
        AgentEvent::RunFinished { .. } => {}
    };

    let outcome = agent.run(provider.chat(), prompt, &mut on_event);

    // A provider failure is one `error:` line; the terminal status below says
    // how the run ended. A tool failure never reaches this branch (FR-204).
    if let Some(error) = &outcome.error {
        let _ = emit(io::stderr(), &format!("error: {error}"), ExitCode::from(1));
    }

    let mut lines = Vec::new();

    if let Some(answer) = outcome
        .output
        .as_deref()
        .or(outcome.partial_output.as_deref())
    {
        lines.push(format!("answer: {}", answer.trim_end_matches('\n')));
    }

    let total = outcome.usage.prompt_tokens + outcome.usage.completion_tokens;

    if total > 0 {
        lines.push(format!(
            "tokens: prompt={} completion={} total={total}",
            outcome.usage.prompt_tokens, outcome.usage.completion_tokens,
        ));
    }

    lines.push(format!(
        "status={} steps={}",
        outcome.status,
        outcome.context.current_step()
    ));

    let code = match outcome.status {
        RunStatus::Ok => ExitCode::SUCCESS,
        RunStatus::MaxSteps | RunStatus::Failed => ExitCode::from(1),
    };

    emit(io::stdout(), &lines.join("\n"), code)
}

/// A trace line never fails the run: a broken stderr has nowhere to report the
/// failure anyway.
fn trace_line(trace: &mut Option<Trace<io::Stderr>>, fields: &str) {
    if let Some(trace) = trace {
        let _ = trace.line(fields);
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

#[cfg(test)]
mod tests {
    use super::*;

    fn listing(name: &str, root: &str, documents: i64, chunks: i64) -> Listing {
        Listing {
            name: name.to_owned(),
            root: root.to_owned(),
            documents,
            chunks,
        }
    }

    /// The documents column is padded to its widest cell, so a one-digit count
    /// lines up with a three-digit one.
    #[test]
    fn render_listings_aligns_document_counts_of_different_widths() {
        let listings = vec![
            listing("alpha", "corpus", 1, 2),
            listing("beta", "corpus/more", 123, 4),
        ];

        assert_eq!(
            render_listings(&listings),
            "alpha  corpus       1 documents    2 chunks\n\
             beta   corpus/more  123 documents  4 chunks"
        );
    }

    /// Padding is counted in characters, so a multi-byte name and root still
    /// line the columns up.
    #[test]
    fn render_listings_aligns_multi_byte_names_and_roots() {
        let listings = vec![
            listing("münchen", "資料", 1, 5),
            listing("oslo", "data", 1, 7),
        ];

        assert_eq!(
            render_listings(&listings),
            "münchen  資料    1 documents  5 chunks\n\
             oslo     data  1 documents  7 chunks"
        );
    }

    #[test]
    fn render_listings_of_an_empty_slice_is_empty() {
        assert_eq!(render_listings(&[]), "");
    }

    fn hit(score: f32, document: &str, ordinal: i64, snippet: &str) -> Hit {
        Hit {
            score,
            document: document.to_owned(),
            ordinal,
            snippet: snippet.to_owned(),
        }
    }

    /// The citation column is padded to its widest cell, so a short citation
    /// lines its snippet up with a long one, and the order given is kept.
    #[test]
    fn render_hits_aligns_citations_of_different_widths() {
        let hits = vec![
            hit(0.9, "moon.md", 2, "The perigee is 356,500 km"),
            hit(0.42, "planets.csv", 20, "Mars is the fourth planet"),
        ];

        assert_eq!(
            render_hits(&hits),
            "0.90  moon.md#2       The perigee is 356,500 km\n\
             0.42  planets.csv#20  Mars is the fourth planet"
        );
    }

    /// Padding is counted in characters, so a multi-byte document name still
    /// lines the snippets up.
    #[test]
    fn render_hits_aligns_multi_byte_documents() {
        let hits = vec![
            hit(1.0, "mémoire.md", 1, "premier"),
            hit(0.5, "notes.md", 1, "second"),
        ];

        assert_eq!(
            render_hits(&hits),
            "1.00  mémoire.md#1  premier\n\
             0.50  notes.md#1    second"
        );
    }

    /// The snippet arrives already collapsed and truncated by the search layer,
    /// so the renderer only places it.
    #[test]
    fn render_hits_prints_an_already_truncated_snippet_verbatim() {
        let hits = vec![hit(0.83, "moon.md", 1, "The Moon orbits Earth…")];

        assert_eq!(
            render_hits(&hits),
            "0.83  moon.md#1  The Moon orbits Earth…"
        );
    }

    #[test]
    fn render_hits_of_an_empty_slice_is_empty() {
        assert_eq!(render_hits(&[]), "");
    }
}
