use std::io::{self, Write};
use std::process::ExitCode;
use std::time::Instant;

use kennel::config::{self, Overrides};
use kennel::llm::LlmClient;

const USAGE: &str = "Usage: kennel [OPTIONS]";
const CHECK_PROMPT: &str = "Reply with the single word: ok";

enum Command {
    Version,
    Help,
    Usage,
    ConfigCheck(Overrides),
    ProviderCheck,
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
        Command::ProviderCheck => provider_check(),
    }
}

fn parse(args: impl Iterator<Item = String>) -> Command {
    let args: Vec<String> = args.collect();

    match args.first().map(String::as_str) {
        Some("--version" | "-V") if args.len() == 1 => Command::Version,
        Some("--help" | "-h") if args.len() == 1 => Command::Help,
        Some("config") => parse_config(&args[1..]),
        Some("provider") => parse_provider(&args[1..]),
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

fn parse_provider(args: &[String]) -> Command {
    match args {
        [subcommand] if subcommand == "check" => Command::ProviderCheck,
        _ => Command::Usage,
    }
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

fn provider_check() -> ExitCode {
    let config = match config::resolve(Overrides::default()) {
        Ok(config) => config,
        Err(error) => return emit(io::stderr(), &format!("error: {error}"), ExitCode::from(2)),
    };

    let client = match LlmClient::new(&config) {
        Ok(client) => client,
        Err(error) => return emit(io::stderr(), &format!("error: {error}"), ExitCode::from(1)),
    };

    let started = Instant::now();
    let response = match client.chat(CHECK_PROMPT) {
        Ok(response) => response,
        Err(error) => return emit(io::stderr(), &format!("error: {error}"), ExitCode::from(1)),
    };
    let latency_ms = started.elapsed().as_millis();

    let report = format!(
        "model={} status=ok prompt_tokens={} completion_tokens={} latency_ms={latency_ms}",
        config.model, response.usage.prompt_tokens, response.usage.completion_tokens
    );

    emit(io::stdout(), &report, ExitCode::SUCCESS)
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
