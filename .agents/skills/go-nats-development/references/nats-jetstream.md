# NATS / JetStream on the Go control plane

Core JetStream logic lives in `internal/eventbus/nats.go`; interfaces and
envelopes in `bus.go`; in-proc bus in `memory.go`; `split.go` holds `SplitBus`.
Library: `nats-io/nats.go v1.52.0` using the LEGACY JetStream API
(`conn.JetStream()` → `nats.JetStreamContext`), NOT the newer `jetstream` package —
match current call sites. Resolve symbols and current constants before relying on a
default named here.

## Production wiring topology (load-bearing — internalize this)

`app.New` with `ULTRA_CONTROL_NATS_URL` set builds
`bus = SplitBus(jobs: NATSBus, events: MemoryBus)`:

- Go publishes **run, image and training jobs, cancels** to JetStream.
- Go **never publishes run events to NATS** in production. `SplitBus.PublishRunEvent`
  goes to the local MemoryBus (4096-buffered, drop-on-full per subscriber), which
  feeds SSE **after** Postgres ingest. The ONLY NATS run-event producer is the
  Python worker. Do not change this without revisiting dedup/ordering end to end.
- Runtime summary strings: `DispatchMode/JobTransport = "nats_jetstream"`,
  `EventTransport = "nats_jetstream_to_local_fanout"`.
- No NATS URL → MemoryBus everywhere and no worker: runs stay queued (tests, API-only development).

## Stream

One stream, default `ULTRA_RUNS`. Subjects: `ultra.runs.jobs`, `ultra.runs.events`
(legacy base), `ultra.runs.events.p.*` (partition wildcard), `ultra.runs.cancel`,
`ultra.data_agent.jobs` (image jobs), `ultra.training.jobs`. FileStorage;
`Duplicates` 24h; `MaxAge` default 72h; `MaxBytes` default 8 GiB;
Replicas/Retention/Discard left at server defaults (R1, LimitsPolicy,
DiscardOld). Rationale: **Postgres is the
archive; the stream is transport** — retention only needs to exceed control-plane
downtime. The server sets `MaxBytes` aside when the stream is created, so its
`max_file_store` must be larger.

Go is the ensure-on-boot owner: `ensureNATSStream` does AddStream;
on name-already-in-use/subject-overlap → StreamInfo → merge → UpdateStream. Merge
rules (each one a past incident):

- Subjects: **union** of existing + requested.
- Duplicates: widen-only. MaxAge/MaxBytes: **tighten-only** — never loosen an
  operator-tuned limit.
- MaxAge is clamped ≥ the 24h duplicates window, or the server rejects the config
  and **boot bricks**.
- A new StreamConfig field must be explicitly carried through this merge or it
  silently no-ops on already-deployed streams (this is exactly how the stream once
  grew unbounded to 372MB despite retention "being configured").

Python workers wait for the stream and never create or change it (worker/loop.py).

## Publishers

Single pattern: synchronous `b.js.Publish(subject, data, nats.Context(ctx),
nats.MsgId(...))` via `NATSBus.publish`. There is NO PublishAsync
anywhere in the Go tree — keep it that way unless you also build ack accounting
(the historical async two-counter accounting bug is why).

Deterministic `Nats-Msg-Id` per payload type (24h broker dedup window):

| Payload | Msg-Id |
|---|---|
| Job | `job:<run_id>` or `job:<run_id>:<dispatch_id>` |
| Image job | `image-job:<job_id>` |
| Training job | `training-job:<job_id>[:<dispatch_id>]` |
| Run event | `event:<event_id>` |
| Cancel | `cancel:<run_id>[:<reason>]` |

Requeues mint a fresh `domain.NewID("dispatch")` so deliberate requeues survive
dedup while double-publishes of the same dispatch dedupe. Keep these formats in
lock-step with the Python worker (see worker-contract.md §Msg-Ids).

A call to NATS waits at most `natsAnswerTimeout` (10 s), less when the caller has less
time. A message without an answer may still be stored: the client keeps it and sends it
when the connection is back. So a run whose first message was not confirmed stays queued,
and the recovery loop sends it two minutes later; a training job fails, and its caller
is told.

A message must fit the server's `max_payload` (8 MB, `deploy/nats/nats-server.conf`).
Above it `publish` returns `ErrMessageTooLarge`, and the job of a run goes out again
without its messages (see worker-contract.md). A job that is too large even then ends
the run at once with a text for the person: HTTP answers 413, and the recovery loop
does not send the job again.

## Consumers

**Run-event ingest (Go-owned):** per-partition durable PUSH consumers,
`ultra-control-event-ingest-p-<n>` filtering `ultra.runs.events.p.<n>`, plus one
legacy durable on the base subject. Config: DeliverAll,
AckExplicit, **AckWait 60s, MaxDeliver 20, MaxAckPending 1**, ReplayInstant,
DeliverGroup = consumer name (queue-subscribe → exactly one replica receives).
`MaxAckPending=1` IS the strict per-run ordering guarantee across replicas.
Deliver subjects: `<events>.deliver.<consumer>` with `. * >` sanitized to `-`.

Boot reconcile `reconcileRunEventConsumer`: ConsumerInfo → Add if
missing; if config differs per `runEventConsumerConfigMatches` (compares 10 fields)
→ UpdateConsumer, fallback Delete+Add. **If you change any consumer config field,
update the matcher too** or reconcile silently no-ops / thrashes.

**Job consumers (Python-owned, pull):** durable `ultra-deepagents-worker`
(ack_wait 300s, max_deliver 5, max_ack_pending = worker concurrency 64). Go's
`ConsumerTargets` are diagnostics-only labels surfaced via `QueueDiagnostics` in
the admin overview.

## The ingest pipeline, stage by stage

Wiring: `natsBus.SubscribeAllRunEvents(ctx, runService.IngestRunEvent)` in app.go.

1. **Callback** `ingestRunEvent`: one subscription per partition (+1 legacy), and
   the NATS client calls each from its own goroutine, one message at a time. Decode
   JSON once. Malformed → log subject and size, never the content, and `msg.Ack()`
   (drop poison — a NAK here would redeliver forever).
2. **Retry loop** in the same callback: on handler error, classify via
   `classifyRunEventIngestError` (app.go) and apply a retry budget.
   Retries use `msg.InProgress()` + 5s spacing — **never `msg.Nak()`**. `+WPI`
   resets AckWait without consuming MaxDeliver, so the client-side budget is the
   ONLY bound:
   - **Transient** (`ErrRunEventFanoutUnavailable`, `store.IsTransientIngestError`:
     PG 08/57/53, 40001/40P01, net errors, timeouts, closed pool) → retry forever.
     Terminating would lose the event; with MaxAckPending=1 nothing else moves
     during an outage anyway.
   - **PredecessorPending** → bounded wait (24 attempts×5s, OR event-age check so a
     redelivered old event doesn't re-wait) → then set `bypassGate=true`, reset
     budget, re-run handler under `domain.WithRunEventGateBypass(ctx)`. Store with
     a gap instead of losing the event.
   - **Deterministic** (PG 22/42/54/23) → 24 retries (~2min) then `msg.Term()`.
   - **Unknown** → 720 retries (~1h) then Term.
   Term (+TERM) acks and stops redelivery, freeing the MaxAckPending=1 slot so one
   poison event can't starve the partition — but it is PERMANENT loss; only after
   budget exhaustion on non-transient classes.
   - **Shutdown**: ctx done → the subscriptions drain. The handler's own ctx ends
     only a drain timeout later, so the event in hand is stored and acked; `Close`
     waits for it. If the handler fails now, return WITHOUT consuming budget; the
     unacked message redelivers after AckWait and event-id dedup makes it safe.
   Retry logging: first failure, then every 12th attempt (~1/min).
3. **Service** `IngestRunEvent` (runcontrol/service.go): predecessor gate → append.
   No batching — one event per store round trip; the consumer is serial per
   partition, so ingest latency IS partition throughput.
4. **Predecessor gate** `ensureRunEventSourcePredecessor`:
   skipped when bypassed / SourceSequence ≤ 1 / already stored. Missing predecessor
   on a LIVE run → `ErrRunEventPredecessorPending`; terminal/missing run → fall
   through (a dead run will never send the predecessor — never wedge waiting on it).
5. **Append** in `IngestRunEvent`: per-event-id striped mutex (128) →
   single-statement `AppendRunEventIfRunActive`: dedupe-or-append-or-drop
   atomically. Duplicate check by event_id happens BEFORE the live-run gate
   (a mutated redelivery can never win; terminal-event duplicates still replay
   side effects). `sequence_number` allocated from `control_run_event_sequences`
   with row lock + `GREATEST(counter, MAX(sequence_number))` self-heal; lock order
   is counter-row → events-table everywhere (declared in schema in that order;
   deviation = deadlock). `UNIQUE(run_id, sequence_number)` is the final guard,
   collision retried ≤3.
6. **Conflict backstop** `resolveIngestConflict`: event_id PK race → re-read, treat
   as duplicate; `(run_id, source_sequence)` claimed by a DIFFERENT event → log +
   drop (ack) — defense against uncoordinated producer counters. Every conflict
   resolves to a definite outcome; never retry a deterministic conflict on a
   MaxAckPending=1 consumer.
7. **Outcomes**: Appended → `applyRunEventSideEffects` → fanout (local MemoryBus).
   Duplicate → REPLAY side effects + fanout from the stored record (a crash between
   append and side effects is covered by redelivery — so side effects MUST be
   idempotent). Dropped → silent ack. Fanout failure wraps
   `ErrRunEventFanoutUnavailable` → transient → whole ingest retried safely.

Side effects by kind (`applyRunEventSideEffects`): `run.started`/`run.heartbeat` → status
running (heartbeat rate-limited); `run.token_usage` → ledger deduped on
`usage_event_id`; `run.completed` → CompleteRun + finalize usage + thread title;
`run.failed`/`run.canceled` → status; `artifact.created` → CreateArtifact;
everything else stored + fanned out only. Terminal kinds:
`run.completed|run.failed|run.canceled`. After terminal, the append SQL DROPS all
late events — worker skip/cancel paths rely on that.

## Connection lifecycle

Options (`NewNATSBus`): **`MaxReconnects(-1)`** (the default 60 attempts ≈ 2min
would permanently CLOSE the connection and silently stop dispatch+ingest until
restart), ReconnectWait 2s, DrainTimeout 5s, Disconnect/Reconnect/Error/Closed
handlers all slog. Initial connect still fails fast at boot (misconfig should
surface at deploy, not hide). Close: `Drain()`, wait for the
ClosedHandler-signalled channel up to DrainTimeout+1s, then force Close. Never
Drain-then-immediately-Close — it aborts the drain.

`NATSBus.SubscribeRunEvents` (core-NATS tap, unused in prod wiring) carries the
send-on-closed-channel guard: mutex + closed flag around both send and close,
because `Unsubscribe()` does NOT wait for in-flight callbacks — without the guard a
disconnect race panics the whole process. Copy this pattern for any channel a NATS
callback sends into.

## Cancellation

`CancelRun` stores the idempotent `run.canceled` event + status FIRST, then
`PublishCancel`. Workers consume cancels via plain core-NATS subscribe (every
worker sees every cancel, no replay for offline workers — the worker's control-
status checks cover that case). Cancel event_id `evt_<run>_canceled` is deliberately
IDENTICAL on both the control plane and the worker, so whichever lands second
dedups.

## Diagnostics & debugging stuck runs

- Admin overview surfaces `QueueDiagnostics` (StreamInfo/ConsumerInfo per partition
  target). A wedged partition shows NumAckPending=1 with climbing NumRedelivered.
- Find a run's partition: FNV-1a-32(run_id) % 64. Its consumer is
  `ultra-control-event-ingest-p-<n>`.
- Ingest retry logs are throttled (first + ~1/min) — absence of log spam does not
  mean absence of retry loop.
- Ingest parallelism is strictly one goroutine per partition. The legacy base-subject
  durable is still subscribed for old producers.

## Testing NATS changes

Unit: `go test ./internal/eventbus` (NATS tests self-skip without
`ULTRA_CONTROL_TEST_NATS_URL`). Local server: `docker run --rm -p 4222:4222
nats:2-alpine -js`. Tests create unique per-test streams
(`ULTRA_TEST_..._<UnixNano>`) and DeleteStream on cleanup. Use a test server;
unique names alone do not authorize tests against shared or production topology.

Behavior tests that pin the invariants — extend these when you change behavior
(in `internal/eventbus`):

| Invariant | Test |
|---|---|
| Order of a run across replicas | `TestNATSRunEventConsumerPreservesSameRunOrderAcrossControlPlaneSubscribers` |
| Order of a run within its partition | `TestNATSBusPartitionedIngestPreservesPerRunOrder` |
| The producer's numbers stay | `TestNATSBusRunEventIngestPreservesProducerSequence` |
| A hot partition does not block a cold run | `TestNATSRunEventConsumerDoesNotLetFullHotPartitionBlockColdRun` |
| A poison event does not stop its partition | `TestNATSBusPartitionResumesAfterPoisonEvent` |
| Transient errors never terminate an event | `TestNATSBusTransientIngestErrorNeverTerminates` |
| A missing predecessor is bypassed | `TestNATSBusPredecessorPendingBypassesGateAfterBudget` |
| Repeated publishes are one message | `TestNATSBusDeduplicatesPublishRetriesByDeterministicMessageID` |
| Boot brings a consumer up to its settings | `TestNATSRunEventConsumerReconcilesExistingUnsafeDefaults` |
| Several control planes share the consumers | `TestNATSRunEventConsumerSupportsMultipleControlPlaneSubscribers` |
| The event in hand is finished at a stop | `TestNATSRunEventInHandIsFinishedWhenTheSubscriberStops` |
