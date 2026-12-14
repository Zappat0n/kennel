//! Checks of the `calculator` tool and of the registry that dispatches it.
//!
//! The schema line is the proof from `docs/tasks.md` T-v02-01, byte for byte:
//! key order matters, which is why `serde_json` keeps insertion order. The
//! registry tests use a local stub so a registration is not a calculator call.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::process::{Command, Output};

use kennel::context::ExecutionContext;
use kennel::registry::ToolRegistry;
use kennel::tool::{Tool, ToolError};
use kennel::tools::calculator::Calculator;
use serde_json::{Value, json};

/// The proof line, with no trailing newline.
const SCHEMA_LINE: &str = concat!(
    r#"{"type":"function","function":{"name":"calculator","description":"Evaluate an arithmetic expression","#,
    r#""parameters":{"type":"object","properties":{"expression":{"type":"string"}},"required":["expression"]}}}"#
);

fn run(expression: &str) -> Result<String, ToolError> {
    Calculator.run(
        &ExecutionContext::new("test"),
        &json!({ "expression": expression }),
    )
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

/// A tool that only proves a name was registered and can be reached.
struct Stub {
    name: &'static str,
    description: &'static str,
    result: &'static str,
}

impl Tool for Stub {
    fn name(&self) -> &str {
        self.name
    }

    fn description(&self) -> &str {
        self.description
    }

    fn definition(&self) -> Value {
        json!({
            "type": "function",
            "function": { "name": self.name, "description": self.description },
        })
    }

    fn run(&self, _ctx: &ExecutionContext, _args: &Value) -> Result<String, ToolError> {
        Ok(self.result.to_owned())
    }
}

/// The real calculator plus one stub, registered in that order from the start,
/// so every allowlist test starts from the same two registrations.
fn registry_with_allowlist(names: &[&str]) -> ToolRegistry {
    let mut registry = ToolRegistry::with_allowlist(names.iter().copied());

    registry
        .register(Box::new(Calculator))
        .expect("calculator registers");
    registry
        .register(Box::new(Stub {
            name: "echo",
            description: "Echo the input",
            result: "echoed",
        }))
        .expect("echo registers");

    registry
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
    match Calculator.run(&ExecutionContext::new("test"), &json!({})) {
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
        assert_eq!(
            stderr(&output),
            "error: tool 'nope' is not registered (available: calculator, current_time, delete_file, http_fetch, list_files, read_file, unzip_file)\n"
        );
    }
}

#[test]
fn the_proof_unknown_tool_line_is_exact() {
    let output = kennel(&["tool", "run", "unknown", "--args", "{}"]);

    assert_eq!(output.status.code(), Some(1), "exit: {}", output.status);
    assert!(output.stdout.is_empty(), "stdout: {:?}", stdout(&output));
    assert_eq!(
        stderr(&output),
        "error: tool 'unknown' is not registered (available: calculator, current_time, delete_file, http_fetch, list_files, read_file, unzip_file)\n"
    );
}

#[test]
fn the_tools_list_command_prints_the_seven_aligned_lines() {
    let output = kennel(&["tools", "list"]);

    assert!(output.status.success(), "exit: {}", output.status);
    assert_eq!(
        stdout(&output),
        concat!(
            "calculator    Evaluate an arithmetic expression\n",
            "current_time  Current time in an IANA timezone\n",
            "delete_file   Delete a file under the file root (example tool: nothing is deleted)\n",
            "http_fetch    Fetch an https URL and report its status, content type and size\n",
            "list_files    List the entries of a directory under the file root\n",
            "read_file     Read a UTF-8 text file under the file root with line numbers\n",
            "unzip_file    Extract a zip archive under the file root\n",
        )
    );
    assert_eq!(stderr(&output), "");
}

#[test]
fn a_missing_name_or_args_is_a_usage_error() {
    let cases: [&[&str]; 7] = [
        &["tool"],
        &["tool", "schema"],
        &["tool", "run"],
        &["tool", "run", "calculator"],
        &["tool", "run", "calculator", "--args"],
        &["tools"],
        &["tools", "register"],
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

#[test]
fn a_duplicate_registration_is_rejected_and_the_first_tool_kept() {
    let mut registry = ToolRegistry::new();

    registry
        .register(Box::new(Stub {
            name: "alpha",
            description: "first",
            result: "first result",
        }))
        .expect("the first registration succeeds");

    match registry.register(Box::new(Stub {
        name: "alpha",
        description: "second",
        result: "second result",
    })) {
        Err(ToolError::Duplicate { name }) => assert_eq!(name, "alpha"),
        other => panic!("expected a duplicate error, got {other:?}"),
    }

    assert_eq!(registry.len(), 1);
    assert_eq!(
        registry
            .run("alpha", &ExecutionContext::new("test"), &json!({}))
            .expect("the first tool still runs"),
        "first result"
    );

    assert_eq!(
        ToolError::Duplicate {
            name: "alpha".to_owned()
        }
        .to_string(),
        "a tool named 'alpha' is already registered"
    );
}

#[test]
fn an_empty_or_whitespace_name_is_rejected() {
    let mut registry = ToolRegistry::new();

    for name in ["", " ", "   ", "\t\n"] {
        match registry.register(Box::new(Stub {
            name,
            description: "blank",
            result: "",
        })) {
            Err(ToolError::InvalidName { name: rejected }) => assert_eq!(rejected, name),
            other => panic!("expected an invalid-name error for {name:?}, got {other:?}"),
        }
    }

    assert!(registry.is_empty());
    assert_eq!(registry.len(), 0);
    assert_eq!(
        ToolError::InvalidName {
            name: " ".to_owned()
        }
        .to_string(),
        "tool name cannot be empty"
    );
}

#[test]
fn the_allowlist_decides_what_is_resolvable() {
    let registry = registry_with_allowlist(&["calculator"]);

    assert!(registry.get("calculator").is_ok());

    match registry.get("echo").err().expect("echo is filtered out") {
        ToolError::NotAllowed { name } => assert_eq!(name, "echo"),
        other => panic!("expected a not-allowed error, got {other}"),
    }

    match registry
        .get("never-registered")
        .err()
        .expect("an unregistered name never resolves")
    {
        ToolError::UnknownTool { name, .. } => assert_eq!(name, "never-registered"),
        other => panic!("expected an unknown-tool error, got {other}"),
    }

    assert!(
        registry
            .run("echo", &ExecutionContext::new("test"), &json!({}))
            .is_err(),
        "echo is registered but not callable"
    );
    assert_eq!(
        ToolError::NotAllowed {
            name: "echo".to_owned()
        }
        .to_string(),
        "tool 'echo' is not allowed for this run"
    );
}

#[test]
fn an_empty_allowlist_leaves_nothing_callable() {
    let registry = registry_with_allowlist(&[]);

    for name in ["calculator", "echo"] {
        match registry.get(name).err().expect("nothing is callable") {
            ToolError::NotAllowed { name: rejected } => assert_eq!(rejected, name),
            other => panic!("expected a not-allowed error for {name}, got {other}"),
        }
    }

    assert!(registry.list().is_empty());
    assert!(registry.definitions().is_empty());
    assert!(
        registry
            .run(
                "calculator",
                &ExecutionContext::new("test"),
                &json!({ "expression": "1+1" })
            )
            .is_err()
    );

    // The registrations still exist; only the callable surface is empty.
    assert_eq!(registry.len(), 2);
    assert!(!registry.is_empty());
}

#[test]
fn an_unknown_tool_lists_the_registered_names_in_sorted_order() {
    let mut registry = ToolRegistry::new();

    for name in ["zulu", "alpha"] {
        registry
            .register(Box::new(Stub {
                name,
                description: name,
                result: name,
            }))
            .expect("registers");
    }

    match registry.get("nope").err().expect("nope is not registered") {
        ToolError::UnknownTool { name, available } => {
            assert_eq!(name, "nope");
            assert_eq!(available, ["alpha", "zulu"]);
        }
        other => panic!("expected an unknown-tool error, got {other}"),
    }

    assert_eq!(
        ToolError::UnknownTool {
            name: "nope".to_owned(),
            available: vec!["alpha".to_owned(), "zulu".to_owned()],
        }
        .to_string(),
        "tool 'nope' is not registered (available: alpha, zulu)"
    );

    assert_eq!(
        ToolError::UnknownTool {
            name: "nope".to_owned(),
            available: Vec::new(),
        }
        .to_string(),
        "tool 'nope' is not registered (available: none)"
    );
}

#[test]
fn list_and_definitions_show_only_the_allowlist_in_name_order() {
    let registry = registry_with_allowlist(&["echo", "calculator"]);

    assert_eq!(
        registry.list(),
        [
            ("calculator", "Evaluate an arithmetic expression"),
            ("echo", "Echo the input"),
        ]
    );

    let names: Vec<String> = registry
        .definitions()
        .into_iter()
        .map(|definition| {
            definition["function"]["name"]
                .as_str()
                .unwrap_or_default()
                .to_owned()
        })
        .collect();

    assert_eq!(names, ["calculator", "echo"]);
}
