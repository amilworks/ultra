# Go and Python worker contract

Use the current producer, parser, and behavioral tests to establish the contract.
This reference is a navigation aid; do not infer cross-language parity from a
test name or copy historical envelope fields without reading their consumers.

## Authorities

- Go: `internal/eventbus/bus.go` and `nats.go`, `internal/runcontrol/service.go`,
  `internal/domain`, `internal/config/config.go`, and store append queries.
- Python: `src/ultra_deepagents/worker/` (shared by all queue workers),
  `nats_worker.py`, `run_control.py`, `run_events.py`, `run/job.py`, `run/events.py`,
  `schemas.py`, and `settings.py`.
- Go paths are relative to `backend/controlplane`; Python paths to
  `backend/deepagents_runtime`.

## Subjects, partitions, and configuration

| Contract | Go | Python |
| --- | --- | --- |
| NATS URL | `ULTRA_CONTROL_NATS_URL` | `ULTRA_NATS_URL`, then control variable |
| Stream | `ULTRA_CONTROL_NATS_STREAM` | `ULTRA_NATS_STREAM`, then control variable |
| Jobs | `ULTRA_CONTROL_NATS_JOBS_SUBJECT` | `ULTRA_NATS_JOBS_SUBJECT`, then control variable |
| Events base | `ULTRA_CONTROL_NATS_EVENTS_SUBJECT` | `ULTRA_NATS_EVENTS_SUBJECT`, then control variable |
| Partitions | `ULTRA_NATS_EVENT_PARTITIONS`, then `ULTRA_CONTROL_NATS_EVENT_PARTITIONS` | Same precedence |
| Cancel | `ULTRA_CONTROL_NATS_CANCEL_SUBJECT` | `ULTRA_NATS_CANCEL_SUBJECT`, then control variable |
| Worker durable | `ULTRA_CONTROL_NATS_WORKER_DURABLE`, only to show the queue to admins | `ULTRA_CONTROL_NATS_WORKER_DURABLE` |

Run-event subjects are `<events>.p.<fnv1a32(run_id) % N>`. Both languages hash
UTF-8 bytes with FNV-1a-32. Verify default, clamping, and invalid-value behavior on
both sides when changing configuration, not just the happy path. Partition count
changes require a coordinated rollout: an unconsumed partition strands events.

Go owns the stream and the event-ingest consumers. `WorkerLoop` waits for the
stream, and creates or updates only its own pull consumer. That is no permission
for diagnostic helpers or agent tools to alter shared topology.

## Jobs and message identity

Trace `CreateRun` / `jobForRun` / `PublishJob` into
`RunJobEnvelope.from_dict` and its context conversion. For each changed field,
check spelling, optional/empty/null semantics, defaults, metadata, and which
consumer actually uses it. HTTP sources and frontend normalization may also be
part of the change.

`jobForRun` builds the first job of a run and every repeated one from the stored run.
A new input is therefore stored by `buildRunMetadata`, and its key is listed in
`reservedMetadataKeys`, so that only the typed request field can set it.

The first job holds the chat as the request sent it, a repeated one takes it from the
thread. The thread also keeps what the person has removed from the chat since; the run
names those messages (`removed_messages`), and `conversation` leaves them out.

A chat that is too long for one message stays out of the job, which then says
`messages_omitted`. The worker asks for the messages with `GET /v2/runs/{run_id}/job`
once it has the lease. Until it has them the agent does not start: with an empty chat
it would take the goal for all that was said. A worker from before this field does
exactly that, so update the workers before the control plane.

`earlier_files` has the name and the kind of each file on the messages before, the newest
first (`original_name` and `resource_kind`, as in `resource_descriptors`). The run cannot
open these files. The worker reads from them which tools and helpers a follow-up needs.
A server from before this field sends none, and the words of the chat decide alone.

Dispatch IDs distinguish deliberate requeues from a duplicate publish:

- Jobs: `job:<run_id>[:<dispatch_id>]`.
- Events: `event:<event_id>`; inspect the fallback for events missing an ID.
- Cancellations, image jobs and training jobs have their own deterministic formats
  in the Go publisher. Change their producers and consumers together.

`TestJobJSONMatchesPythonWorkerEnvelope` checks selected Go-marshaled fields.
Add independently consumed Go/Python fixtures when changing a contract that
requires parser or hash parity; that test alone cannot prove it.

## Claim, lease, and cancellation behavior

Inspect the status check, in-process duplicate guard, run lock, control-plane
lease, pre-compute status recheck, heartbeat, and cancellation monitor as one
workflow. A status result must come from the authorized endpoint; an anonymous
404 is not proof that a run is gone.

Preserve token-match renewal, database-time semantics, recent-progress recovery
vetoes, and authoritative lease-conflict handling. A transient unavailable lease
service is different from a confirmed fencing conflict. Never substitute an old
lease for a failed renewal. Confirm the configured policy for leaseless work.

A run or a training job can have two messages: recovery sends a new one while the
first may still be redelivered. The lease decides which delivery does the work: a
worker that is refused the lease must not start the job. The training worker then
acknowledges the message: recovery sends the job again if the holder of the lease dies.

Whatever a training worker reports (status, progress, results) counts only with the
token of the lease on the job, in `X-Ultra-Training-Lease`. A lease that has run out
still counts until another worker takes the job.

Cancellation includes durable control-plane state and a core-NATS notification.
The notification can be missed by an offline worker, so status checks on resume
and during execution remain necessary. Keep terminal-kind sets and shared
idempotent cancellation event IDs aligned.

## Event sequencing and replay

On ingest, the Python wire field `sequence` is the producer counter, decoded
by Go as `SourceSequence`. On reads, `sequence` is the store-assigned order
and `source_sequence` retains the producer counter. Inspect JSON tags and the
resume code together before changing either meaning.

- One `RunEventSequencer` per run owns all streamed and lifecycle events.
- An event of the control plane has no producer counter: `SourceSequence` stays
  zero, NULL in PostgreSQL. Only `run.accepted` holds 1, so the worker's own
  count starts at 2.
- Preserve its resume floor and publish lock; no second heartbeat/event counter.
- Readers order by store sequence, so bounded predecessor bypass can retain an
  event without pretending the producer gap was filled.
- Duplicate lookup precedes mutable liveness gates; replay side effects from
  stored evidence and keep them idempotent.
- Usage deduplication must survive both job redelivery and checkpoint resume.
- Keep terminal event kinds, run-status vocabulary, and SQL live/terminal
  predicates aligned; late events cannot reopen a terminal run.

## Retry, ACK, and checkpoint completion

A Python worker answers each delivery with `Ack`, `Retry(delay)` or
`Drop(reason)`, so transient NAKs carry a delay. The shutdown delay exceeds the
outstanding pull request's max wait so the dying worker cannot consume its own
redelivery. The old immediate-NAK exceptions are fixed; do not reintroduce them.

Persist resumable work, settle terminal publication, then confirm the broker
ACK. Delete checkpoint state only after confirmation: `Ack(after=...)` tells the
next step whether the server confirmed it, and without a confirmation terminal
paths retain and flush the checkpoint. A lost ACK must not force an expensive run
to restart without its resumable state.

Go ingest uses `InProgress` with explicit error classes. Transient errors
retain events until recovery or shutdown; deterministic/unknown errors and
predecessor gaps have distinct bounded dispositions. See
[incident lessons](lessons.md) before changing those paths.

## Verification

For the fields changed, exercise applicable subject/environment parity, envelope
parsing, sequence meaning, deterministic IDs, terminal sets, lease headers,
duplicates, and response-loss behavior. Run focused Go and Python tests; use real
PostgreSQL/NATS for claims about durability, ordering, or reconnection. Inspect
which tests ran rather than accepting a suite that skipped the needed cases.
