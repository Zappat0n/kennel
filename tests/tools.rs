//! Checks of the `calculator` tool: the derived schema, the parser and the CLI.
//!
//! The schema line is the proof from `docs/tasks.md` T-v02-01, byte for byte:
//! key order matters, which is why `serde_json` keeps insertion order.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::process::{Command, Output};

use kennel::tool::{Tool, ToolError};
use kennel::tools::calculator::Calculator;
use serde_json::json;

/// The proof line, with no trailing newline.
const SCHEMA_LINE: &str = concat!(
    r#"{"type":"function","function":{"name":"calculator","description":"Evaluate an arithmetic expression","#,
    r#""parameters":{"type":"object","properties":{"expression":{"type":"string"}},"required":["expression"]}}}"#
);

fn run(expression: &str) -> Result<String, ToolError> {
    Calculator.run(&json!({ "expression": expression }))
}

fn evaluation_error(expression: &str) -> String {
    match run(expression) {
        Err(ToolError::Evaluation { message }) => message,
        other => panic!("expected an evaluation error for {expression:?}, got {other:?}"),
    }
}

fn kennel(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_kennel"))
        .args(args)
        .output()
        .expect("failed to run the kennel binary")
}

fn stdout(output: &Output) -> String {
    String::from_utf8(output.stdout.clone()).expect("stdout is not UTF-8")
}

fn stderr(output: &Output) -> String {
    String::from_utf8(output.stderr.clone()).expect("stderr is not UTF-8")
}

#[test]
fn the_definition_is_a_snapshot() {
    insta::assert_json_snapshot!(Calculator.definition());
}

#[test]
fn the_schema_command_prints_the_proof_line_byte_for_byte() {
    let output = kennel(&["tool", "schema", "calculator"]);

    assert!(output.status.success(), "exit: {}", output.status);
    assert_eq!(stdout(&output), format!("{SCHEMA_LINE}\n"));
    assert_eq!(stderr(&output), "");
}

#[test]
fn the_table_evaluates_in_order_of_precedence() {
    let table = [
        ("2+3*4", "14"),
        ("(2+3)*4", "20"),
        ("-5+2", "-3"),
        ("10/4", "2.5"),
        ("0.5+0.25", "0.75"),
        ("  7  ", "7"),
        ("1234*5678", "7006652"),
    ];

    for (expression, expected) in table {
        assert_eq!(
            run(expression).expect(expression),
            expected,
            "expression {expression:?}"
        );
    }
}

#[test]
fn each_malformed_expression_has_its_own_message() {
    assert_eq!(evaluation_error(""), "empty expression");
    assert_eq!(evaluation_error("   "), "empty expression");
    assert_eq!(evaluation_error("1+"), "unexpected end of expression");
    assert_eq!(evaluation_error("(1"), "unclosed parenthesis");
    assert_eq!(evaluation_error("1/0"), "division by zero");
    assert_eq!(evaluation_error("1..2"), "unexpected character '.'");
    assert_eq!(evaluation_error("１+２"), "unexpected character '１'");
    assert_eq!(evaluation_error(&"9".repeat(400)), "result is not finite");

    let nested = format!("{}1{}", "(".repeat(200), ")".repeat(200));
    assert_eq!(evaluation_error(&nested), "expression is too deeply nested");
}

#[test]
fn a_missing_argument_field_is_a_typed_invalid_arguments_error() {
    match Calculator.run(&json!({})) {
        Err(ToolError::InvalidArguments { message }) => {
            assert!(message.contains("expression"), "message: {message}");
        }
        other => panic!("expected an invalid-arguments error, got {other:?}"),
    }
}

#[test]
fn hostile_input_never_panics() {
    let long_open = "(".repeat(10_000);
    let long_digits = "9".repeat(10_000);
    let inputs = [
        "",
        "  ",
        ".",
        "1..2",
        "1/0",
        "()",
        "((1)",
        "-",
        "- - -",
        "1e309",
        "１+２",
        "1 2",
        "\u{0}",
        "$",
        long_open.as_str(),
        long_digits.as_str(),
    ];

    for input in inputs {
        let outcome = catch_unwind(AssertUnwindSafe(|| run(input)));
        assert!(outcome.is_ok(), "panicked on {input:?}");
    }
}

#[test]
fn the_run_command_prints_the_result() {
    let output = kennel(&[
        "tool",
        "run",
        "calculator",
        "--args",
        r#"{"expression":"1234*5678"}"#,
    ]);

    assert!(output.status.success(), "exit: {}", output.status);
    assert_eq!(stdout(&output), "7006652\n");
    assert_eq!(stderr(&output), "");
}

#[test]
fn a_division_by_zero_exits_1_with_one_error_line() {
    let output = kennel(&[
        "tool",
        "run",
        "calculator",
        "--args",
        r#"{"expression":"1/0"}"#,
    ]);

    assert_eq!(output.status.code(), Some(1), "exit: {}", output.status);
    assert!(output.stdout.is_empty(), "stdout: {:?}", stdout(&output));
    assert_eq!(stderr(&output), "error: division by zero\n");
}

#[test]
fn malformed_json_and_a_missing_field_are_invalid_arguments() {
    for args in [r#"{not json"#, "{}"] {
        let output = kennel(&["tool", "run", "calculator", "--args", args]);

        assert_eq!(output.status.code(), Some(1), "args {args:?}");
        assert!(output.stdout.is_empty(), "stdout: {:?}", stdout(&output));
        assert!(
            stderr(&output).starts_with("error: invalid arguments: "),
            "stderr: {:?}",
            stderr(&output)
        );
    }
}

#[test]
fn an_unknown_tool_exits_1_on_both_subcommands() {
    let cases: [&[&str]; 2] = [
        &["tool", "schema", "nope"],
        &["tool", "run", "nope", "--args", "{}"],
    ];

    for args in cases {
        let output = kennel(args);

        assert_eq!(output.status.code(), Some(1), "args {args:?}");
        assert!(output.stdout.is_empty(), "stdout: {:?}", stdout(&output));
        assert_eq!(stderr(&output), "error: unknown tool `nope`\n");
    }
}

#[test]
fn a_missing_name_or_args_is_a_usage_error() {
    let cases: [&[&str]; 5] = [
        &["tool"],
        &["tool", "schema"],
        &["tool", "run"],
        &["tool", "run", "calculator"],
        &["tool", "run", "calculator", "--args"],
    ];

    for args in cases {
        let output = kennel(args);

        assert_eq!(output.status.code(), Some(2), "args {args:?}");
        assert!(output.stdout.is_empty(), "stdout: {:?}", stdout(&output));
        assert!(
            stderr(&output).contains("Usage"),
            "stderr: {:?}",
            stderr(&output)
        );
    }
}
