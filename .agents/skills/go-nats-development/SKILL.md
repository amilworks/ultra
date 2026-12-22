---
name: go-nats-development
description: Develop or review Ultra's Go control plane and Go/Python NATS contracts, including HTTP/store/schema changes, run-event ordering, leases, recovery, cancellation, retries, and stuck-run diagnosis.
---

# Go and NATS development

For scheduled work, inherit the [Ultra run’s model and reasoning effort](../../guidance/codex.md#scheduled-runs).

Use current implementation and tests as authority. These references preserve
non-obvious architecture and incident lessons; historical line numbers, defaults,
and bug reports need confirmation before use. Read only the relevant references.

## Route the task

- HTTP, authentication, tables, queries, or configuration:
  [architecture](references/architecture.md).
- Eventbus, ingest, stream/consumer reconciliation, dispatch, or NATS outage:
  [NATS/JetStream](references/nats-jetstream.md).
- Subjects, envelopes, event kinds, message IDs, partitioning, lease endpoints, or
  another Go/Python boundary: [worker contract](references/worker-contract.md).
- Retry, reconnect, shutdown, recovery, or ACK failure paths:
  [incident lessons](references/lessons.md).
- Choose checks with the [verification guide](../../../.agents/guidance/verification.md).

Follow the user's requested outcome. Prepare and verify ordinary local changes
without inventing new approval gates. Production topology or data operations need
the corresponding authorization; a skill's presence does not grant it.

## Invariants that matter

- PostgreSQL is the archive; JetStream is transport. Production `SplitBus` sends
  jobs/cancels to NATS and fans ingested run events out locally for SSE. Trace
  both sides before altering this wiring.
- Per-partition `MaxAckPending=1` serializes ingest. One unresolved event blocks
  that partition. Give each failure class an explicit policy: transient errors
  retain the event and retry until recovery/shutdown; deterministic/unknown
  failures use their bounded disposition; predecessor gaps use bounded wait and
  the existing bypass. Never `Term()` a transient storage/fanout failure.
- Go ingest retries use `InProgress()`, not NAK. It resets AckWait without
  consuming MaxDeliver, so application policy must control retries. Python
  transient NAKs carry a delay; shutdown delay must outlast outstanding pulls.
- `event_id` is the end-to-end idempotency key. Duplicate ingest replays side
  effects from the stored record, so those side effects must be idempotent.
  Resolve duplicates before mutable liveness/validation can change their meaning.
- Readers use store-assigned `sequence_number`. All Python run-event producers
  share one `RunEventSequencer`; preserve its resume floor and publish ordering.
- Go and Python must agree on FNV-1a-32 over UTF-8, partition count and environment
  precedence, subject names, wire fields, and message IDs. Partition changes need
  coordinated producer/consumer rollout and parity tests.
- Preserve Go's unlimited reconnect policy and logged lifecycle. Wait for drain
  completion before closing. Python reconnection and shutdown need explicit
  supervision, including checkpoint retention on uncertain ACK.
- Persist resumable work and terminal publication before ACK. Delete resumable
  checkpoint state only after the ACK is confirmed; a failed ACK retains it.
- Whole-schema application must be idempotent and cheap. Gate one-time backfills
  on catalog state, preserve transaction/lock order, and keep memory/PostgreSQL
  semantics aligned.
- Lease expiry alone does not prove worker death. Preserve recent-progress
  vetoes, token fencing, authoritative conflict handling, and database-time
  semantics.
- Go owns stream retention policy and event-ingest consumers. Existing Python
  startup code ensures its stream and reconciles its job consumer; diagnostics
  and agent tools must not acquire arbitrary topology administration.
- Extend stream update-merge and consumer config matchers when adding settings.
  Preserve operator retention limits and `MaxAge >= Duplicates`. Treat current
  tuning as a baseline; change it only with workload evidence and matching tests.

## Work and verification

Find the affected producer, durable consumer, projection, and tests before
editing a shared contract. Inspect what a test actually proves:
`TestJobJSONMatchesPythonWorkerEnvelope` checks Go JSON keys; its name alone
does not establish Go/Python parser parity. Shared fixtures should be exercised
by both implementations when changing the wire contract.

Use table-driven Go tests where appropriate and the real router for HTTP
behavior. Run Go commands inside `backend/controlplane`. Check formatting on
changed Go files, focused tests during iteration, then `go vet ./...` and the
relevant broader gate for substantive Go changes.

- `make control-test`: unit tests; infrastructure-dependent tests may skip.
- `make control-integration`: PostgreSQL/NATS gate with a curated selection.
  Inspect the selection and run newly affected tests explicitly when omitted.
- `make control-soak`: deterministic run-control soak.
- `make control-generate`: regenerate OpenAPI and sqlc after changing sources.
- `make autonomy-gate`: cross-system qualification when the change warrants it.

Use isolated test services. A test's unique stream name does not make every
integration suite safe against production or a shared data store. Report actual
coverage and skipped prerequisites; do not call unit evidence production proof.

## Common changes

- Endpoint: owner/worker auth boundary → handler/router → store capability →
  OpenAPI → generation → consumer normalization and behavior tests.
- Table/query: idempotent schema → schema verification/migration mirror → sqlc →
  both store implementations → caller and PostgreSQL tests.
- Transport: inspect both languages, reconciliation and replay behavior; exercise
  the relevant ordering, duplicate, outage, and recovery cases.
- Historical debt: reproduce against current code before treating a dated note
  as an open bug. Keep unrelated repairs outside the task unless requested.
