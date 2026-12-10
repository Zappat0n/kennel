# ADR 0002 — Crate boundaries

- **Status:** Accepted (supersedes the 2026-12-09 version of this decision)
- **Date:** 2026-12-10
- **Applies:** v0.1–v0.7 (one binary) and v0.8 onward (the split).

## Context

The first version of this decision split the project into seven engine crates before a single agent could run. That tree was deleted on 2026-12-10: the crates carried types, a tool registry and an event schema with no command to exercise them. A boundary that is drawn before there is behavior to put on either side of it is a guess, and every guess is a place where unverified code hides.

The constraints that survive are real:

- The agent (provider, tools, loop, retrieval, memory, sandbox, orchestration, eval) must be testable without a server, a database or a network.
- The platform (HTTP, views, auth, workers, models) must be able to change without dragging the agent through a framework upgrade.
- PRD §6.5 keeps a hard rule for the platform era: no module outside `platform` may depend on Loco or SeaORM.

What the first decision got wrong is *when*. It drew the split at v0.1, before any of the types that would live on each side existed.

## Decision

- **One binary crate until the platform lands at v0.8.** One `Cargo.toml`, one `src/`, modules added by the version that introduces them (PRD §7.2). `main` wires the CLI.
- **No module may depend on `platform`.** From the first platform commit, the dependency arrow points one way: `platform` → modules, never back.
- **The split happens at v0.8, by capability, not before.** When the platform is added, the modules that have become the framework move to crates — one per capability that has its own types (`context`, `provider`, `tools`, `agent`, `rag`, `memory`, `sandbox`, `orchestrator`, `eval`). `platform` stays an application.
- **The split follows what exists, not what might exist.** A module gets a crate when a second consumer needs it or when a test needs to build it without the platform — not because the architecture diagram looks cleaner.
- **`platform/` owns the migration crate**, at `platform/migration/`, because migrations are a platform concern and SeaORM is a platform dependency.
- **`config` stays with whatever consumes it.** It starts as a module; it does not become a crate until two crates need the same resolved configuration.

## Consequences

Positive:

- The first seven versions compile and test as one unit, so there is no cross-crate manifest edit for every change and no placeholder crate with an empty `lib.rs` pretending to be architecture.
- The module rules that matter (no `platform` dependency, no Loco in agent code) are the rules that survive the split unchanged; only their enforcement changes from review to a build check.
- The split, when it happens, is driven by measured coupling: the modules that already have clean interfaces are the ones that become crates.
- A deferred release leaves a module unused, not an empty crate on the dependency graph.

Negative:

- **One crate means one compile unit.** Changes to `eval` recompile the agent. Tolerable at this size; the split at v0.8 is the answer if it stops being tolerable.
- **Nothing mechanically prevents `use platform::…` inside `agent` before the split.** The rule is review plus a test that the modules build without the platform feature; a mechanical check needs two crates to compare.
- **The split is a real cost when it comes**: moving modules, fixing visibility, splitting tests. Paying it once, at v0.8, with types that already exist, is cheaper than paying it at v0.1 with types that were guesses.
- **The release order does not fix the module graph** — memory needs loop types, orchestration needs tools — so the modules are *created* in version order but their internal dependency direction is always downward: context ← tools ← agent ← {rag, memory, planning, sandbox} ← orchestrator ← eval.

## Rejected alternatives

The 2026-12-09 decision rejected four alternatives. Each is re-evaluated against this plan:

- **One crate with feature flags.** Still rejected, and now unnecessary: there is nothing to flag until the platform exists. At v0.8 the split is by capability, so a feature flag would only re-create the coupling the split removes.
- **One crate per release version.** Still rejected. The release order is driven by what is runnable at each step, not by what belongs together, so the seams land in the wrong place: memory and retrieval need the loop types, and orchestration needs the tools. The modules follow the versions; the crates, when they exist, follow capability.
- **A direct `orchestrator → tools` edge.** Still rejected, and now moot before v0.8: with one crate there is no edge to draw, and at v0.8 the orchestrator needs the `Tool` trait, which lives in `tools`/`context`. The rule that no capability module depends on a sibling is kept as a review rule and becomes a build rule at the split.
- **Separate repositories or services.** Rejected for the same reason as before: cross-repo versioning, CI and release coordination are operational overhead a one-operator, single-binary, 2 GB deployment cannot absorb, and in-process calls are what let one binary own the log and the queue.

## Superseded reasoning

The 2026-12-09 text named seven crates (`kennel-core`, `kennel-llm`, `kennel-tools`, `kennel-rag`, `kennel-sandbox`, `kennel-orchestrator`, `kennel-eval`) and described the arrows between them as a contract. No such crates exist and none will exist before v0.8. That text is kept here only as the record of what was rejected; it is not a description of the tree.
