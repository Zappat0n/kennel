use std::io::{self, Write};
use std::process::ExitCode;

const USAGE: &str = "Usage: kennel [OPTIONS]";

enum Command {
    Version,
    Help,
    Usage,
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
    }
}

fn parse(mut args: impl Iterator<Item = String>) -> Command {
    let first = args.next();
    let rest = args.next();

    match (first.as_deref(), rest) {
        (Some("--version" | "-V"), None) => Command::Version,
        (Some("--help" | "-h"), None) => Command::Help,
        _ => Command::Usage,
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
