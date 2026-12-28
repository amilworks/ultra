# Deep Agents runtime agent contract

Apply these instructions to files under `backend/deepagents_runtime/`, together
with the repository [working agreement](../../AGENTS.md).

## Load before editing

- Read the [Go/NATS skill](../../.agents/skills/go-nats-development/SKILL.md) for `nats_worker.py`, `run/events.py`, leases, cancellation, subjects, envelopes, sequencing, retry/ACK behavior, or any Go↔Python contract. Follow only its relevant reference routes.
- Use the [verification guide](../../.agents/guidance/verification.md) to choose checks. A multi-file change alone does not require an extra skill, formal plan, or exhaustive suite.
- Skills in this directory's `skills/` ship with the product. Treat them as runtime assets, not instructions for configuring Codex.

## Authority and invariants

- Python executes leased work; it does not become product, run-status, scheduling, budget, or JetStream-topology authority.
- Every run event producer must use the run’s one shared `RunEventSequencer`. `event_id` remains the end-to-end idempotency key. Do not introduce a second counter or derive ordering from arrival time.
- Preserve delayed NAKs, explicit retry classes, reconnect supervision, lease-token fencing, and cancellation settlement. Persist resumable work and publish terminal evidence before ACK; delete the checkpoint only after the broker confirms ACK. Retain it if ACK is uncertain.
- Go owns the stream and run-event ingest reconciliation. A queue worker waits for the stream and owns only its own pull consumer. Do not grant agent tools or diagnostic helpers arbitrary topology mutation.
- Keep model prose outside authority. Typed plans, tool inputs/results, artifacts, host-written receipts, policy decisions, and durable events carry authority.
- Sandbox paths and resource locators are hostile input. Preserve no-follow traversal, run/user ownership, bounded reads/writes, immutable inputs, and cleanup after durable publication.
- Preserve NGFF limits in [metadata.py](src/ultra_deepagents/ngff/metadata.py), [chunks.py](src/ultra_deepagents/ngff/chunks.py), [reader.py](src/ultra_deepagents/ngff/reader.py) and [render.py](src/ultra_deepagents/ngff/render.py): metadata bytes/depth, decoded chunk bytes, chunk-file counts, full-plane reads, and aggregate render memory. Small tiles can still decode whole chunks; use [guard regressions](tests/test_ngff_hardening.py) when changing these paths.
- Never emit credentials, cookies, DSNs, provider request bodies, host paths, restricted resource metadata, or raw evidence locators into traces or model-visible payloads.
- Token deltas are ephemeral. Durable trace events remain bounded and structural; large results become artifacts.

## Sources of truth

- Runtime package: `src/ultra_deepagents/`.
- One chat run: `src/ultra_deepagents/run/job.py` has it from its first step to its last event, and the docstring of `run/__init__.py` says which module does which part. The docstrings of `agent/__init__.py` and `imaging/__init__.py` do the same for what the agent gets and for images.
- Every request to the control plane goes through `src/ultra_deepagents/control_plane.py`. What a run's own code can change is read and written through `run_folders.py`.
- Queue workers: `src/ultra_deepagents/worker/` (loop, lease, heartbeat, process) for all of them; `nats_worker.py`, `run_control.py` and `run_events.py` for chat runs.
- Run event construction/shape: `src/ultra_deepagents/run/events.py`; Go consumers live under `backend/controlplane/internal/runcontrol` and `internal/domain`.
- Configuration: `src/ultra_deepagents/settings.py` plus matching Go/deployment environment consumers.
- Programs for developers: `tools/`. The live make targets ask a running stack with `tools/live_trace/`.
- Tests: `tests/`. Locked environment: this directory’s `pyproject.toml` and `uv.lock`.
- In `pyproject.toml`, `dependencies` is what every process needs. A package that one process needs goes into its extra: `agent` for the chat worker, `imaging`, or `ngff`. `tests/test_dependencies.py` starts each process without the packages of the others.
- Regenerate `requirements.worker.lock` with root `make deepagents-worker-lock`; [the recipe](../../Makefile) uses `pyproject.toml`, `uv.lock`, `requirements.worker-build.txt`, and `requirements.worker-constraints.txt`.

## Change protocol

1. Find the producer, durable consumer, frontend projection, and replay test for every shared field.
2. State lease, retry, idempotency, sequencing, budget, and cancellation behavior before editing a worker path.
3. Cover the failure modes the change affects: duplicates, response loss, reconnect, stale leases, shutdown, malformed payloads, oversized outputs, or cross-run isolation. Do not add the entire matrix to an unrelated local change.
4. Keep production paths real. A stub engine, fake model, memory checkpointer, or mocked transport cannot qualify the corresponding production behavior.
5. For scientific output, bind source identity, selectors, units, policy/runtime version, and exact output bytes; plausible prose or rendering is not verification.

## Commands

Run root Make targets from the repository root:

- Full runtime: `make deepagents-test`.
- Worker transport/lease/redelivery: `make deepagents-worker-test`.
- Agent routing/quality: `make deepagents-autonomy-test`.
- Configured-model smoke: `make deepagents-smoke` (makes a real model request).
- Cross-system: `make autonomy-gate`.

For a focused test from this directory, use:

`uv run --frozen --python 3.11 --extra dev python -m pytest <exact paths or node ids>`

`tests/conftest.py` keeps every test on this machine and out of the repository: `docker` is a stand-in without a daemon, other hosts are refused, and relative paths lead to the test's temporary folder. A test that needs the real Docker has the marker `tier2_chaos` and takes the `docker` fixture.

What several test files replace has one stand-in, so look there before you write one: the agent, its model, its checkpointer and a whole run in `tests/fake_agent.py`; NATS, the control plane and Docker as a worker meets them in `tests/worker_stand_ins.py`; the call of a tool and the servers that it asks in `tests/tool_harness.py`; the clock in `tests/virtual_time.py`; the native decoder in `tests/imaging_stand_ins.py`. What only one file needs stays in that file.

Confirm current node IDs before invoking them. Ruff and mypy come from this project’s `dev` extra, but their settings are in the root `pyproject.toml`: run them from the repository root, for example with `make lint` and `make type-check`.
