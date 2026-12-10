//! T-v03-02: one `Tool` trait, one registry, one `run`, and the context that
//! every implementor receives.
//!
//! The local probe proves the context reaches a tool; the MCP proxy is the
//! committed stub at `tests/fixtures/mcp/stub.py`, so the whole file runs
//! offline — no `npx`, no network, no key. The stub is reached by absolute path
//! because each child runs in a temp directory.

use std::path::Path;
use std::process::{Command, Output};

use kennel::context::ExecutionContext;
use kennel::mcp;
use kennel::registry::ToolRegistry;
use kennel::tool::{Tool, ToolError};
use serde_json::{Value, json};

/// A tool whose whole job is to report what the context carries: the run id and
/// one state key the caller seeded. It ignores `args`.
struct ContextProbe;

impl Tool for ContextProbe {
    fn name(&self) -> &str {
        "context_probe"
    }

    fn description(&self) -> &str {
        "Report the run id and the seeded state"
    }

    fn definition(&self) -> Value {
        json!({
            "type": "function",
            "function": {
                "name": self.name(),
                "description": self.description(),
                "parameters": {"type": "object", "properties": {}},
            },
        })
    }

    fn run(&self, ctx: &ExecutionContext, _args: &Value) -> Result<String, ToolError> {
        assert!(!ctx.run_id().is_empty(), "a tool must receive a run id");

        let who = ctx
            .state()
            .get("who")
            .and_then(Value::as_str)
            .unwrap_or("<unset>");

        Ok(format!("run_id={} who={who}", ctx.run_id()))
    }
}

/// `python3 <absolute stub path>`, quoted because the manifest directory may
/// contain spaces.
fn stub() -> String {
    format!(
        "python3 \"{}/tests/fixtures/mcp/stub.py\"",
        env!("CARGO_MANIFEST_DIR")
    )
}

/// A registry holding the local probe and every stub tool, built in name order
/// so a `BTreeMap` and a `Vec` agree.
fn mixed_registry() -> ToolRegistry {
    let mut registry = ToolRegistry::new();

    registry
        .register(Box::new(ContextProbe))
        .expect("the local probe registers");

    for proxy in mcp::connect_tools(&stub(), None).expect("the stub server connects") {
        registry
            .register(Box::new(proxy))
            .expect("a stub tool registers");
    }

    registry
}

fn seeded_context() -> ExecutionContext {
    let mut context = ExecutionContext::new("run-t-v03-02");
    context.set_state("who", json!("tester"));

    context
}

fn kennel(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_kennel"))
        .current_dir(dir)
        .env_remove("KENNEL_API_KEY")
        .env_remove("KENNEL_BASE_URL")
        .env_remove("KENNEL_MODEL")
        .env_remove("KENNEL_MCP_TIMEOUT_MS")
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

/// The task's first mock: a local tool receives the run id and a seeded state
/// key, and says so in its own output.
#[test]
fn a_local_tool_receives_the_run_id_and_the_seeded_state() {
    let registry = mixed_registry();
    let context = seeded_context();

    let output = registry
        .run("context_probe", &context, &json!({}))
        .expect("the probe runs");

    assert!(
        output.contains("run_id=run-t-v03-02"),
        "the tool did not see the run id: {output:?}"
    );
    assert!(
        output.contains("who=tester"),
        "the tool did not see the seeded state: {output:?}"
    );
}

/// The task's second mock: an MCP proxy invoked through `registry.run` with a
/// context. Same signature, same call site as the local probe.
#[test]
fn an_mcp_proxy_runs_through_the_registry_with_a_context() {
    let registry = mixed_registry();

    let output = registry
        .run("mcp:stub:add", &seeded_context(), &json!({"a": 2, "b": 3}))
        .expect("the stub's add tool runs");

    assert_eq!(output, "5");
}

/// The task's third mock: one local and one MCP tool, both called through the
/// same `registry.run` expression with the same `&ExecutionContext`. Nothing in
/// the loop knows which kind a name is.
#[test]
fn a_local_and_an_mcp_tool_resolve_through_one_call_site() {
    let registry = mixed_registry();
    let context = seeded_context();

    let cases = [
        ("context_probe", json!({}), "who=tester"),
        ("mcp:stub:add", json!({"a": 2, "b": 3}), "5"),
    ];

    for (name, args, expected) in cases {
        let output = registry
            .run(name, &context, &args)
            .unwrap_or_else(|error| panic!("{name} did not run: {error}"));

        assert!(
            output.contains(expected),
            "{name} returned {output:?}, which does not contain {expected:?}"
        );
    }
}

/// `tool run --mcp …` builds the same registry `ask` builds and passes an empty
/// context: the run id is fresh, the log is empty.
#[test]
fn the_tool_run_command_calls_an_mcp_tool() {
    let dir = tempfile::tempdir().expect("failed to create a temp directory");

    let output = kennel(
        dir.path(),
        &[
            "tool",
            "run",
            "--mcp",
            &stub(),
            "--args",
            r#"{"a":2,"b":3}"#,
            "mcp:stub:add",
        ],
    );

    assert!(output.status.success(), "exit: {}", output.status);
    assert_eq!(stdout(&output), "5\n");
    assert_eq!(stderr(&output), "");
}

/// An explicit `--name` namespaces the tool exactly as `ask` does.
#[test]
fn the_tool_run_command_accepts_an_explicit_server_name() {
    let dir = tempfile::tempdir().expect("failed to create a temp directory");

    let output = kennel(
        dir.path(),
        &[
            "tool",
            "run",
            "--mcp",
            &stub(),
            "--name",
            "custom",
            "--args",
            r#"{"a":2,"b":3}"#,
            "mcp:custom:add",
        ],
    );

    assert!(output.status.success(), "exit: {}", output.status);
    assert_eq!(stdout(&output), "5\n");
}

/// A `--mcp` with no value is a usage error, not a server named `--args`.
#[test]
fn a_missing_mcp_value_is_a_usage_error() {
    let dir = tempfile::tempdir().expect("failed to create a temp directory");

    let cases: [&[&str]; 3] = [
        &["tool", "run", "--mcp"],
        &["tool", "run", "mcp:stub:add", "--args", "{}", "--mcp"],
        &[
            "tool",
            "run",
            "--name",
            "custom",
            "--args",
            "{}",
            "calculator",
        ],
    ];

    for args in cases {
        let output = kennel(dir.path(), args);

        assert_eq!(output.status.code(), Some(2), "args {args:?}");
        assert!(output.stdout.is_empty(), "stdout: {:?}", stdout(&output));
        assert!(
            stderr(&output).contains("Usage"),
            "args {args:?} stderr: {:?}",
            stderr(&output)
        );
    }
}

/// The calculator proof line is unchanged by the signature: the context is
/// passed and ignored.
#[test]
fn the_local_proof_line_still_prints_four() {
    let dir = tempfile::tempdir().expect("failed to create a temp directory");

    let output = kennel(
        dir.path(),
        &[
            "tool",
            "run",
            "calculator",
            "--args",
            r#"{"expression":"2+2"}"#,
        ],
    );

    assert!(output.status.success(), "exit: {}", output.status);
    assert_eq!(stdout(&output), "4\n");
    assert_eq!(stderr(&output), "");
}
