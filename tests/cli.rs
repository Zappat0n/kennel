//! End-to-end checks of the `kennel` binary's argument handling.

use std::process::Command;

fn kennel() -> Command {
    Command::new(env!("CARGO_BIN_EXE_kennel"))
}

#[test]
fn version_prints_name_and_version() {
    let output = kennel()
        .arg("--version")
        .output()
        .expect("failed to run kennel --version");

    assert!(
        output.status.success(),
        "--version exited with {}",
        output.status
    );

    let stdout = String::from_utf8(output.stdout).expect("--version stdout is not UTF-8");
    assert!(
        stdout.starts_with("kennel "),
        "--version stdout does not start with `kennel `: {stdout:?}"
    );
    assert_eq!(stdout.trim_end(), "kennel 0.1.0");
}

#[test]
fn help_prints_usage() {
    let output = kennel()
        .arg("--help")
        .output()
        .expect("failed to run kennel --help");

    assert!(
        output.status.success(),
        "--help exited with {}",
        output.status
    );

    let stdout = String::from_utf8(output.stdout).expect("--help stdout is not UTF-8");
    assert!(
        stdout.contains("Usage"),
        "--help stdout does not mention `Usage`: {stdout:?}"
    );
}

#[test]
fn no_arguments_prints_usage_to_stderr_and_exits_2() {
    let output = kennel()
        .output()
        .expect("failed to run kennel with no arguments");

    assert_eq!(output.status.code(), Some(2), "exit code is not 2");
    assert!(
        output.stdout.is_empty(),
        "stdout is not empty: {:?}",
        output.stdout
    );

    let stderr = String::from_utf8(output.stderr).expect("stderr is not UTF-8");
    assert!(
        stderr.contains("Usage"),
        "stderr does not mention `Usage`: {stderr:?}"
    );
}
