//! The MCP client: one child process reached over newline-delimited JSON-RPC.
//!
//! Every message is one JSON object on one line; there is no `Content-Length`
//! framing. The handshake is `initialize`, then the `notifications/initialized`
//! notification, then `tools/list` and `tools/call`. Both facts were read from
//! the real `@modelcontextprotocol/server-everything` before this module was
//! written, and the stub in `tests/fixtures/mcp/stub.py` speaks the same shape.
//!
//! A call has its own timeout: the reader runs on its own thread and the caller
//! waits on a channel, so a server that never answers cannot block the process.
//! The child is started in its own process group and the whole group is killed
//! in [`McpClient::drop`], so no `mcp list` or `ask` leaves a zombie behind —
//! including a grandchild the shell forked instead of `exec`ing.

use std::cell::RefCell;
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::rc::Rc;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::thread;
use std::time::Duration;
#[cfg(target_os = "linux")]
use std::time::Instant;

use serde::Deserialize;
use serde_json::{Value, json};

use crate::context::ExecutionContext;
use crate::tool::{Tool, ToolError};

/// The protocol version this client offers. The server's answer governs; a
/// server that names a different version is accepted, because the spec lets the
/// server choose, not the client.
pub const PROTOCOL_VERSION: &str = "2025-06-18";

/// Per-call timeout when the environment does not override it.
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(30);

/// Milliseconds, read once at connect time so the tests can use 500.
pub const TIMEOUT_ENV: &str = "KENNEL_MCP_TIMEOUT_MS";

/// How long [`reap_group`] waits for a killed grandchild to finish exiting.
#[cfg(target_os = "linux")]
const REAP_TIMEOUT: Duration = Duration::from_millis(500);

/// Poll interval inside [`reap_group`]; a `SIGKILL`ed process exits in
/// microseconds, so this is only a backstop against a process stuck in the
/// kernel.
#[cfg(target_os = "linux")]
const REAP_INTERVAL: Duration = Duration::from_millis(1);

#[derive(Debug, PartialEq, Eq)]
pub enum McpError {
    Spawn(String),
    Exited,
    Timeout,
    Protocol(String),
    Rpc(String),
    /// The server answered the call with `isError: true`; the message is the
    /// joined `content[]` text, because that is where the server put it.
    Tool(String),
}

impl std::fmt::Display for McpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            McpError::Spawn(message) => write!(f, "failed to start MCP server: {message}"),
            McpError::Exited => f.write_str("server exited"),
            McpError::Timeout => f.write_str("server timed out"),
            McpError::Protocol(message) => write!(f, "protocol error: {message}"),
            McpError::Rpc(message) => write!(f, "rpc error: {message}"),
            // The server's own failure text, as it wrote it. The run's `[tool]`
            // line supplies the `error:` prefix.
            McpError::Tool(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for McpError {}

/// One tool as the server described it. `input_schema` is the server's object,
/// kept as a [`Value`] and never rebuilt from a Rust type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McpTool {
    pub name: String,
    pub description: String,
    pub input_schema: Value,
}

impl McpTool {
    /// The wire definition. `parameters` is the server's `inputSchema` byte for
    /// byte, including keys no `schemars` derive would emit.
    pub fn definition(&self, wire_name: &str) -> Value {
        json!({
            "type": "function",
            "function": {
                "name": wire_name,
                "description": self.description,
                "parameters": self.input_schema,
            },
        })
    }
}

#[derive(Deserialize)]
struct WireTool {
    name: String,
    #[serde(default)]
    description: String,
    #[serde(rename = "inputSchema", default = "default_schema")]
    input_schema: Value,
}

fn default_schema() -> Value {
    json!({"type": "object", "properties": {}})
}

/// What the reader thread hands back. `Eof` and `Failed` are separate so the
/// caller can say "the server exited" rather than "the pipe broke".
enum ReaderEvent {
    Line(String),
    Eof,
    Failed(String),
}

pub struct McpClient {
    /// `None` once the server has been terminated, so a second kill path (a
    /// read timeout followed by `drop`) cannot signal a recycled pid.
    child: Option<Child>,
    stdin: ChildStdin,
    lines: Receiver<ReaderEvent>,
    next_id: u64,
    name: String,
    timeout: Duration,
}

impl McpClient {
    /// Spawns `/bin/sh -c "<command>"` in its own process group and runs the
    /// handshake.
    ///
    /// stderr is `/dev/null`: nothing the server logs reaches the terminal, and
    /// an unread pipe can never fill and stall the server. A failed handshake
    /// drops the client, which reaps the child before the error is returned.
    pub fn connect(command: &str, name: &str) -> Result<Self, McpError> {
        if name.trim().is_empty() {
            return Err(McpError::Spawn(
                "the server name is empty; pass --name".to_owned(),
            ));
        }

        // Before the spawn: the setting governs what happens to descendants
        // whose parent dies, and that can happen at any point after this.
        become_subreaper();

        let mut child = shell_command(command)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|error| McpError::Spawn(error.to_string()))?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| McpError::Spawn("the child has no stdin".to_owned()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| McpError::Spawn("the child has no stdout".to_owned()))?;

        let mut client = Self {
            child: Some(child),
            stdin,
            lines: spawn_reader(stdout),
            next_id: 0,
            name: name.to_owned(),
            timeout: timeout_from_env(),
        };

        client.handshake()?;

        Ok(client)
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// `tools/list` after the handshake. A missing `tools` array is an empty
    /// list: a server with nothing to offer is not a protocol failure.
    pub fn list_tools(&mut self) -> Result<Vec<McpTool>, McpError> {
        let result = self.request("tools/list", json!({}))?;
        let tools = result
            .get("tools")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();

        tools
            .into_iter()
            .map(|tool| {
                serde_json::from_value::<WireTool>(tool)
                    .map(|tool| McpTool {
                        name: tool.name,
                        description: tool.description,
                        input_schema: tool.input_schema,
                    })
                    .map_err(|error| McpError::Protocol(error.to_string()))
            })
            .collect()
    }

    /// `tools/call`. The text entries of `content[]` are joined with newlines;
    /// `isError: true` turns the joined text into [`McpError::Tool`].
    pub fn call_tool(&mut self, name: &str, args: &Value) -> Result<String, McpError> {
        let result = self.request("tools/call", json!({"name": name, "arguments": args}))?;
        let text = join_text(&result);

        if result
            .get("isError")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            return Err(McpError::Tool(text));
        }

        Ok(text)
    }

    fn handshake(&mut self) -> Result<(), McpError> {
        let params = json!({
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {
                "name": "kennel",
                "version": env!("CARGO_PKG_VERSION"),
            },
        });

        let result = self.request("initialize", params)?;

        // The version the server names is the one that governs. Any non-empty
        // version is accepted; only a missing one is a protocol failure, and
        // then the child is reaped by `Drop` on the way out.
        let named = result
            .get("protocolVersion")
            .and_then(Value::as_str)
            .is_some_and(|version| !version.is_empty());

        if !named {
            return Err(McpError::Protocol(
                "the initialize response carries no protocolVersion".to_owned(),
            ));
        }

        self.notify("notifications/initialized")
    }

    /// One request and the response whose `id` matches it. Notifications and
    /// responses to other ids are skipped: a server may announce a tool-list
    /// change at any time, and that is not this call's answer.
    fn request(&mut self, method: &str, params: Value) -> Result<Value, McpError> {
        self.next_id += 1;
        let id = self.next_id;

        self.send(&json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        }))?;

        loop {
            let line = self.next_line()?;
            let message: Value = serde_json::from_str(&line).map_err(|error| {
                McpError::Protocol(format!("the server wrote a non-JSON line: {error}"))
            })?;

            if message.get("id").and_then(Value::as_u64) != Some(id) {
                continue;
            }

            if let Some(error) = message.get("error") {
                return Err(McpError::Rpc(rpc_message(error)));
            }

            return Ok(message.get("result").cloned().unwrap_or(Value::Null));
        }
    }

    fn notify(&mut self, method: &str) -> Result<(), McpError> {
        self.send(&json!({"jsonrpc": "2.0", "method": method}))
    }

    fn send(&mut self, message: &Value) -> Result<(), McpError> {
        let mut line = serde_json::to_string(message)
            .map_err(|error| McpError::Protocol(error.to_string()))?;
        line.push('\n');

        self.stdin
            .write_all(line.as_bytes())
            .and_then(|()| self.stdin.flush())
            // A closed pipe means the child is gone, which is what `Exited`
            // says; a spawn failure happened earlier and has its own variant.
            .map_err(|_| McpError::Exited)
    }

    /// Waits at most `timeout` for one line. On a timeout the server's process
    /// group is killed and reaped here rather than at drop, so a caller that
    /// catches the error and keeps the client cannot read stale output from a
    /// server that is still running.
    fn next_line(&mut self) -> Result<String, McpError> {
        match self.lines.recv_timeout(self.timeout) {
            Ok(ReaderEvent::Line(line)) => Ok(line),
            Ok(ReaderEvent::Eof) => Err(McpError::Exited),
            Ok(ReaderEvent::Failed(message)) => Err(McpError::Protocol(message)),
            Err(RecvTimeoutError::Timeout) => {
                terminate(&mut self.child);
                Err(McpError::Timeout)
            }
            Err(RecvTimeoutError::Disconnected) => Err(McpError::Exited),
        }
    }
}

impl Drop for McpClient {
    /// Kills and waits: a `mcp list` or `ask` that returns must not leave the
    /// server running, and an unreaped child is a zombie.
    fn drop(&mut self) {
        terminate(&mut self.child);
    }
}

/// `/bin/sh -c "<command>"`, in a process group of its own.
///
/// `process_group(0)` makes the shell's pid its group id, which is what lets
/// [`terminate`] kill a command the shell forked rather than `exec`ed: dash
/// forks when the command starts with an environment assignment, so killing
/// only the shell would leave the real server running as an orphan.
fn shell_command(command: &str) -> Command {
    let mut shell = Command::new("/bin/sh");
    shell.arg("-c").arg(command);

    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;

        shell.process_group(0);
    }

    shell
}

/// Kills everything the server started, then reaps the shell and any command
/// the shell forked.
///
/// A negative pid means "this process group" to `kill(2)`, and the group is the
/// one [`shell_command`] created, so the signal cannot reach a group kennel did
/// not start. Taking the child leaves `None` behind, so the second kill path
/// (timeout, then drop) does nothing instead of signalling a recycled pid.
fn terminate(child: &mut Option<Child>) {
    let Some(mut child) = child.take() else {
        return;
    };

    let group = child.id() as i32;

    // SAFETY: `kill(2)` is called with a group id kennel created by spawning
    // the shell with `process_group(0)`; the signal is `SIGKILL` and no memory
    // is shared with the callee.
    #[cfg(unix)]
    unsafe {
        libc::kill(-group, libc::SIGKILL);
    }

    let _ = child.kill();
    let _ = child.wait();

    // A forked command is an orphan, not a child, so `wait` above cannot reap
    // it; on Linux it was reparented to kennel by `become_subreaper`, and until
    // it is reaped `kill -0` still reports it as running.
    #[cfg(target_os = "linux")]
    reap_group(group);
}

/// Makes kennel the reaper for descendants whose parent dies.
///
/// Without it an orphaned grandchild is reparented to PID 1, which may not reap
/// it: the process is dead but survives as a zombie, and `kill -0 <pid>`
/// succeeds on a zombie. Linux only — elsewhere the system reaps adopted
/// children promptly.
///
/// Consequence: any future descendant of kennel that outlives its parent
/// arrives here as a child and must be waited on. Today the only child is the
/// MCP server's shell.
#[cfg(target_os = "linux")]
fn become_subreaper() {
    // SAFETY: `prctl(PR_SET_CHILD_SUBREAPER, …)` takes one integer flag and
    // three ignored scalar arguments; it touches no memory of ours.
    unsafe {
        libc::prctl(libc::PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0);
    }
}

#[cfg(not(target_os = "linux"))]
fn become_subreaper() {}

/// Reaps every child left in `pgid`, up to [`REAP_TIMEOUT`].
///
/// `waitpid` with a negative pid waits on that process group only, so a child
/// kennel did not start is never stolen. `ECHILD` means the group is empty and
/// a `0` means something in it is still exiting, which is bounded by `SIGKILL`.
#[cfg(target_os = "linux")]
fn reap_group(pgid: i32) {
    let deadline = Instant::now() + REAP_TIMEOUT;

    loop {
        // SAFETY: `waitpid` is called with a negative pid for a group kennel
        // created; a null status pointer discards the exit status.
        let reaped = unsafe { libc::waitpid(-pgid, std::ptr::null_mut(), libc::WNOHANG) };

        if reaped < 0 {
            return;
        }

        if reaped == 0 {
            if Instant::now() >= deadline {
                return;
            }

            thread::sleep(REAP_INTERVAL);
        }
    }
}

fn spawn_reader(stdout: ChildStdout) -> Receiver<ReaderEvent> {
    let (sender, receiver) = mpsc::channel();

    thread::spawn(move || {
        let mut reader = BufReader::new(stdout);

        loop {
            let mut line = String::new();

            match reader.read_line(&mut line) {
                Ok(0) => {
                    let _ = sender.send(ReaderEvent::Eof);
                    return;
                }
                Ok(_) => {
                    let line = line.trim_end_matches(['\r', '\n']);

                    if line.trim().is_empty() {
                        continue;
                    }

                    if sender.send(ReaderEvent::Line(line.to_owned())).is_err() {
                        return;
                    }
                }
                Err(error) => {
                    let _ = sender.send(ReaderEvent::Failed(error.to_string()));
                    return;
                }
            }
        }
    });

    receiver
}

fn rpc_message(error: &Value) -> String {
    let message = error
        .get("message")
        .and_then(Value::as_str)
        .unwrap_or("the server returned an error without a message");

    match error.get("code").and_then(Value::as_i64) {
        Some(code) => format!("{message} (code {code})"),
        None => message.to_owned(),
    }
}

fn join_text(result: &Value) -> String {
    result
        .get("content")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter(|item| item.get("type").and_then(Value::as_str) == Some("text"))
                .filter_map(|item| item.get("text").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join("\n")
        })
        .unwrap_or_default()
}

fn timeout_from_env() -> Duration {
    match std::env::var(TIMEOUT_ENV) {
        Ok(value) => match value.trim().parse::<u64>() {
            Ok(milliseconds) if milliseconds > 0 => Duration::from_millis(milliseconds),
            _ => DEFAULT_TIMEOUT,
        },
        Err(_) => DEFAULT_TIMEOUT,
    }
}

/// The wire name: `mcp:<server>:<tool>`.
pub fn namespace(server: &str, tool: &str) -> String {
    format!("mcp:{server}:{tool}")
}

/// The server name when `--name` is absent: the last whitespace-separated token
/// of the command line, its basename, without a `@scope/`, a leading `server-`
/// or a `.py`/`.js`/`.mjs` extension.
///
/// `npx -y @modelcontextprotocol/server-everything` → `everything`;
/// `python3 tests/fixtures/mcp/stub.py` → `stub`.
pub fn derive_name(command: &str) -> String {
    let last = command.split_whitespace().last().unwrap_or_default();
    // A quoted path (`"…/stub.py"`) is one token; the quotes are the shell's,
    // not part of the name.
    let last = last.trim_matches(|character| character == '"' || character == '\'');

    // `@scope/name`: the scope is packaging, not identity.
    let unscoped = last
        .strip_prefix('@')
        .and_then(|rest| rest.split_once('/'))
        .map_or(last, |(_, name)| name);

    let base = unscoped.rsplit('/').next().unwrap_or(unscoped);
    let without_prefix = base.strip_prefix("server-").unwrap_or(base);

    for extension in [".py", ".js", ".mjs"] {
        if let Some(stem) = without_prefix.strip_suffix(extension)
            && !stem.is_empty()
        {
            return stem.to_owned();
        }
    }

    without_prefix.to_owned()
}

/// Connects, lists, and wraps every tool in a proxy. The proxies and the client
/// share one `Rc`, so the child lives exactly as long as the registry holds
/// them.
pub fn connect_tools(command: &str, name: Option<&str>) -> Result<Vec<McpToolProxy>, McpError> {
    let derived = derive_name(command);
    let server = name.unwrap_or(&derived);

    let mut client = McpClient::connect(command, server)?;
    let tools = client.list_tools()?;
    let client = Rc::new(RefCell::new(client));

    Ok(tools
        .into_iter()
        .map(|tool| McpToolProxy::new(Rc::clone(&client), tool))
        .collect())
}

/// A server tool behind the [`Tool`] trait, sharing the server's connection.
pub struct McpToolProxy {
    client: Rc<RefCell<McpClient>>,
    name: String,
    tool_name: String,
    description: String,
    definition: Value,
}

impl McpToolProxy {
    pub fn new(client: Rc<RefCell<McpClient>>, tool: McpTool) -> Self {
        let name = namespace(client.borrow().name(), &tool.name);
        let definition = tool.definition(&name);

        Self {
            client,
            name,
            tool_name: tool.name,
            description: tool.description,
            definition,
        }
    }
}

impl Tool for McpToolProxy {
    fn name(&self) -> &str {
        &self.name
    }

    fn description(&self) -> &str {
        &self.description
    }

    fn definition(&self) -> Value {
        self.definition.clone()
    }

    /// A failed call is an observation, not a crash (FR-204), so every
    /// [`McpError`] becomes [`ToolError::Evaluation`]. The message is the
    /// error's own text (`server exited`, `server timed out`, …); the run's
    /// `[tool]` line already adds its `error:` prefix, so a second one would
    /// only read `error: tool error: …`.
    ///
    /// The context is accepted and ignored: the MCP protocol has no slot for a
    /// run id or a state map. The signature is the same as a local tool's,
    /// which is the point — the registry never branches on kind.
    fn run(&self, _ctx: &ExecutionContext, args: &Value) -> Result<String, ToolError> {
        self.client
            .borrow_mut()
            .call_tool(&self.tool_name, args)
            .map_err(|error| ToolError::Evaluation {
                message: error.to_string(),
            })
    }
}
