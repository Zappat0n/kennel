# ADR 0003 — SQLite only

- **Status:** Accepted
- **Date:** 2026-12-09
- **Applies:** the platform store from v0.8; the CLI's local state file from v0.4 uses the same engine and pragmas in a separate file.

## Context

The target is a 2 GB VPS with 1–2 vCPU, one operator, two concurrent runs by default. PRD §6.1 caps the server at ≤ 120 MB RSS idle and ≤ 250 MB with one active run, and forbids Redis, Postgres, Node at runtime, local inference, and unbounded in-memory event buffers.

The workload is write-heavy in small increments: one event per loop step, plus run status, approvals, queue claims and heartbeat writes. Reads are dominated by one screen at a time (a run timeline, a run list, a dashboard), and by the 500 ms SSE tail.

Nothing is implemented yet. The store choice takes effect when the platform is built at v0.8; before that the binary has no platform store. The CLI's local state file from v0.4 (corpus, session and memory state) uses the same SQLite engine and pragmas in its own file, not this store, and carries no runs, agents or users.

## Decision

- **One SQLite database** holds all domain tables (PRD §4). **A separate SQLite file** holds the Loco queue. Two files, one process.
- **Pragmas:** WAL journal mode, `synchronous=NORMAL`, a `busy_timeout`, `foreign_keys=ON`. A bounded connection pool with **one writer**. Exact values and the config surface land in T-v08-04.
- **No Postgres, no Redis, no external queue process.** The queue is Loco's SQLite-backed queue; the cache is the database cache.
- **Writes are short and individual.** No transaction spans a provider or tool call (PRD §7.5), and each event is its own commit.
- **FTS5 is the keyword index**, so the v0.4 keyword fallback moves from the CLI's inverted index to FTS5 when this store exists (T-v08-04).

## Consequences

Positive:

- Boot requires no service but the binary; a clean VM needs no database install, no container orchestrator, and no Redis supervision.
- The event log and the run row are in the same database, so an event append and the status update it belongs to can share one short transaction and stay consistent.
- Backup is file copy plus WAL shipping (Litestream, T-v10-02), not a dump/restore pipeline.
- The whole store is inspectable with `sqlite3` during an incident.

Negative:

- **One writer serializes all writes.** Two concurrent runs interleave at commit granularity; a long write blocks every other writer, including queue claims and approval decisions.
- **No horizontal scaling.** The design assumes one process and one file. A second instance is not a supported deployment and would corrupt the single-writer assumption.
- **Lock contention under load** is the expected failure mode, not an exotic one; it is why the write transactions are kept short and why the queue has its own file.
- Event table growth is bounded only by retention (T-v10-01); disk, not memory, is the resource that runs out first.

The escape hatches, all scheduled for v1.0: archive completed runs to a second SQLite file (T-v10-01), and Litestream WAL shipping for backup and restore drills (T-v10-02). Neither changes the store choice; both move data out of the hot file.

Mitigation set from PRD §10 for the single-writer risk: short transactions, event-per-commit, a separate queue file, `busy_timeout`, and a single server process. Tuning of `busy_timeout` and pool size is deliberately deferred to T-v08-04, which measures on the target VPS class rather than guessing here.

## Rejected alternatives

- **Postgres + Redis.** Rejected: two daemons that each want more memory than the entire idle budget allows, plus backup, upgrade and supervision work, for concurrency this deployment does not have.
- **An embedded KV or queue in a second process** (for example a separate queue daemon over the same files). Rejected: a second process is a second failure domain and a second thing to supervise, and it reintroduces cross-process consistency problems that the single file avoids.
- **A file-based queue** (spool directory, one file per job). Rejected: there is no transactional claim. `queued → running` (FR-208) must be one conditional statement whose affected-row count decides ownership; a rename-based claim cannot also update the run row in the same transaction.
