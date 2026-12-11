# ADR 0004 — Hand-written MCP client, no `rmcp`

- **Status:** Accepted
- **Date:** 2026-12-10

## Context

FR-403 requires an MCP client for stdio **and** HTTP servers. The stack table originally named `rmcp`, the official Rust SDK for the Model Context Protocol (`modelcontextprotocol/rust-sdk`, crate `rmcp`, Apache-2.0).

Since that table was written, Kennel became a blocking CLI: the provider client is `reqwest::blocking`, tools are synchronous, and the bounded tool loop runs on the main thread with no async runtime. `rmcp` is built on tokio; adopting it would introduce a runtime and reshape the provider client and the loop, not just one module.

The first transport is stdio: newline-delimited JSON-RPC 2.0, a handshake, `tools/list`, `tools/call`. It is a small surface, and it is now proven against a real server (`@modelcontextprotocol/server-everything`) and against the in-repo stub.

## Decision

Implement MCP directly in `src/mcp.rs`, with no `rmcp` dependency:

- newline-delimited JSON-RPC 2.0 over stdio, `initialize` → `notifications/initialized` → `tools/list` → `tools/call`;
- a per-call timeout enforced by a reader thread plus `recv_timeout`, with the server's process group killed and reaped on drop;
- the server's `inputSchema` passed through unmodified;
- tools namespaced `mcp:<server>:<tool>` and registered through the same `Tool`/`ToolRegistry` path as built-ins.

**Planned supersession:** T-v08-09 replaces this client with `rmcp` for both stdio and HTTP. v0.8 brings tokio with the platform, so the async cost that made `rmcp` unattractive here disappears at exactly the point the HTTP transport is needed. This ADR governs v0.2–v0.7 only.

## Consequences

Positive:

- No async runtime for a blocking CLI; the one dependency added for the client is `libc`, for the process-group kill and reap. The binary stays one process with a small dependency set.
- The protocol is visible, testable, and matches the project's from-scratch approach.
- Stdio is a small, well-understood surface, already validated against a real server.

Negative:

- We own protocol bugs and version tracking. A server that changes its framing or version handling is our problem, not an upstream fix.
- The teardown guarantee stops at the server's process group. `/bin/sh` forks for a command with an environment-assignment prefix (dash does; bash `exec`s), so the client puts the shell in its own group and kills and reaps the group, which covers that fork: on Linux the client is a subreaper (`PR_SET_CHILD_SUBREAPER`), so the orphaned command is reparented to it and waited on rather than left as a zombie that `kill -0` still reports as running. A server that detaches itself with `setsid` (or double-forks into a new session) leaves the group and survives; catching that needs a supervisor, not a client.
- HTTP is not hand-written: T-v08-09 replaces the client with `rmcp`, so the hand-written transport has a defined retirement point.
- `rmcp` also provides an MCP **server**; if Kennel ever needs to expose one, that would be built separately or the decision revisited.

## Rejected alternatives

- **Adopt `rmcp` now.** Rejected: async/tokio would reshape the provider client and the tool loop for the sake of one module, and the stdio surface it would replace is small. Revisit at T-v08-09.
- **Shell out to an existing MCP CLI.** Rejected: no typed control, another process to supervise, and no clean integration with the registry, namespacing or the in-run error-as-observation path.
- **HTTP-only client.** Rejected: FR-403 requires stdio, and stdio is the transport a local server actually uses.
- **Keep the hand-written stdio client and add `rmcp` only for HTTP.** Rejected: two clients, two error models and two handshakes for one protocol. T-v08-09 replaces both.
