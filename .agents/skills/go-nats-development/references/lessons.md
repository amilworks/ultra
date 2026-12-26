# Incident-derived lessons (failure mode → guard → rule)

Every lesson here is a production incident or a verified near-miss. When changing
any failure path (retries, reconnects, shutdown, recovery, acking), check your
change against this list — the most expensive bugs in this system were all
reintroductions of known failures. These are historical lessons, not an open-bug
queue or a requirement to expand a task. Line numbers date from 2026-07-04;
resolve current identifiers and guards before applying a lesson. Go paths are relative to
`backend/controlplane/internal/` (so `eventbus/nats.go` means
`internal/eventbus/nats.go`, `app.go` means `internal/app/app.go`, `schema.sql`
and `ingest_errors.go` live in `internal/store/`, `imageservice_viewer.go` in
`internal/httpapi/`); Python paths are relative to
`backend/deepagents_runtime/src/ultra_deepagents/`.

## L1 — Two-counter producer bug (the founding incident: partition wedged 7h)

The worker's runner sequencer and heartbeat publisher drew source_sequence from
SEPARATE counters → colliding `(run_id, source_sequence)` → ErrConflict on ingest →
handler retried via `msg.InProgress()` forever (+WPI never increments MaxDeliver) →
partition wedged. Live impact: 4 wedged partitions, one run stuck 7h.
**Guards:** producer — single shared `RunEventSequencer` (heartbeats call
`run_sequencer.next_sequence()`, nats_worker.py:848; resume floor seeded before
heartbeats matter). Consumer backstop — `resolveIngestConflict`
(runcontrol/service.go) resolves an ErrConflict to a definite outcome
(duplicate-replay or log+drop) whenever the stored conflicting row is visible; an
unresolvable conflict propagates into the BOUNDED retry budget (L2) — never an
unbounded retry loop.
**Rule:** every new event producer draws from the one per-run sequencer; every
ingest conflict resolves to ack/drop/duplicate — never retry a deterministic
conflict on a MaxAckPending=1 consumer.

## L2 — InProgress retry loops are unbounded unless YOU bound them

`+WPI` resets AckWait without acking and never counts toward MaxDeliver — an
InProgress-based retry loop has NO server-side bound (comment
eventbus/nats.go:433-446).
**Guard:** error-class budgets in `runEventIngestWorker` (nats.go:569-650):
transient = forever; deterministic = 24×5s then Term; unknown = 720×5s (~1h) then
Term; predecessor-pending = ~2min then gate BYPASS (not Term). Classifier wired in
app.go:309,331-346; PG classes in store/ingest_errors.go.
**Rule:** give each InProgress/retry path an explicit disposition and shutdown
behavior. Non-transient classes need a budget; transient retention retries until
recovery or shutdown. Never Term a transient class (Term = permanent loss; Postgres is the
archive). A nil classifier silently gives everything the 1h unknown budget.

## L3 — Missing predecessor: bypass, don't Term, don't wait forever

If source_sequence-1 never arrives (producer gap, dropped collision), blocking
wedges the partition; Term loses the event.
**Guard:** bounded wait → `bypassGate=true` → handler re-run under
`domain.WithRunEventGateBypass(ctx)` (nats.go:600-617; domain/runeventgate.go).
Gate also short-circuits when the run is terminal/missing — a dead run will never
send the predecessor (`ensureRunEventSourcePredecessor`). Wait-elapsed honors
event-timestamp age so a redelivered old event doesn't re-wait.
**Rule:** store-with-gap beats lose. Any new ordering constraint needs BOTH a
terminal-run short-circuit and a bounded-wait bypass. (Gaps are harmless because
readers order by store-assigned sequence_number.)

## L4 — NATS client defaults silently kill you after ~2min of outage

Default MaxReconnects=60 permanently CLOSES the connection → dispatch + ingest
silently stop until process restart.
**Guard:** `nats.MaxReconnects(-1)` + ReconnectWait 2s + logged
Disconnect/Reconnect/Error/Closed handlers (nats.go:99-129). Initial connect still
fails fast (misconfig surfaces at boot). Python mirror: `_RECOVERABLE_NATS_ERRORS`
supervision loop in nats_worker.py. Inspect sibling workers' current supervision
before copying a loop; historical missing guards may already be fixed.
**Rule:** preserve unlimited reconnects and logged lifecycle on Go connections;
use the Python client's actual configuration/supervision contract on that side.

## L5 — Shutdown must not consume retry budget or Term events

During teardown, cancelled contexts make every handler call fail; counting those
against budgets would Term real events on every deploy.
**Guard:** `if ctx.Err() != nil { return }` BEFORE budget accounting
(nats.go:588-590); unacked messages redeliver after AckWait; event-id dedup makes
replay safe.
**Rule:** check ctx.Err() before any give-up/Term decision.

## L6 — Drain-then-immediate-Close aborts the drain

**Guard:** `Close()` drains, then WAITS on the closed channel (set by
ClosedHandler) with DrainTimeout+1s fallback (nats.go:891-908).
**Rule:** after Drain(), wait for the closed signal.

## L7 — Send-on-closed-channel panic crashes the whole process

NATS callbacks run on the client dispatcher goroutine; `Unsubscribe()` does NOT
wait for in-flight callbacks. A message dispatched during disconnect raced
`close(ch)` → panic → entire control plane down.
**Guard:** mutex + `closed` flag around both send and close in
`SubscribeRunEvents` (nats.go:910-968).
**Rule:** never close a channel a NATS callback sends into without a flag+mutex
handshake.

## L8 — Retention added to config is a silent no-op for existing streams

ULTRA_RUNS grew unbounded (372MB, heading for disk exhaustion — which halts ALL of
JetStream) because the stream-update path started from `info.Config` and only
carried Subjects+Duplicates; the new MaxAge/MaxBytes never applied.
**Guard:** tighten-only retention merge in `ensureNATSStream` (nats.go:221-240);
MaxAge clamped ≥ 24h duplicates window or the server rejects the config and boot
bricks (nats.go:159-164). Defaults 72h/8GiB.
**Rule:** any new StreamConfig field must be explicitly carried through the
update-merge; keep MaxAge ≥ Duplicates; never loosen operator-tuned limits.

## L9 — Recovery at t=0 requeues every live run on every deploy

Right after CP restart, every lease looks expired and every heartbeat stale (both
need the CP up to refresh).
**Guard:** first recovery pass delayed ≥2min (app.go:355-372; in-code default —
no env var exists for it).
**Rule:** recovery judgments require the judged party to have had time to
re-assert. Never run lease recovery immediately at boot.

## L10 — Expired lease ≠ dead worker; progress events are the veto

A worker mid-renewal against a briefly unreachable CP looks expired; requeueing
creates dual writers and wastes GPU-hours.
**Guards** (service.go RecoverExpiredRunLeases ~608-762): the requeue branches
for runs that reached a worker (leaseless zombie, stale-heartbeat, expired lease)
are each vetoed by `runHasRecentWorkerProgress` (last 32 events, ≤2min); the
zombie branch additionally requires ≥15min since dispatch (long silent GPU phases
still emit heartbeats). The stale-QUEUED-run redispatch branch has NO progress
veto — it assumes the job never reached a worker. Token-match renewal REVIVES an
expired lease; recovery's `ClearRunLease` → renewal 409 → worker stops
(split-brain ≤1 heartbeat). `RequeueRun` clears the lease AFTER successful publish.
**Rule:** never requeue on lease expiry alone; never reject renewal solely because
expires_at passed; ClearRunLease-then-409 is the ONLY kill signal a worker trusts.

## L11 — Ingest side effects re-run on duplicates: they must be idempotent

`IngestRunEvent` appends with a single-statement dedupe-or-append; a crash between
append and side effects is covered by redelivery, so duplicates deliberately RE-RUN
`applyRunEventSideEffects` + fanout from the STORED record (a mutated redelivery
can never win — duplicate check precedes the live-run gate).
**Guard:** per-run sequence allocator locks counter-row first, events-table second;
DDL declared in the same order; GREATEST-against-MAX self-heal.
**Rule:** all ingest side effects idempotent; keep lock ordering
counter-row → events-table everywhere.

## L12 — schema.sql re-runs on every deploy: idempotent AND cheap

An unconditional DROP INDEX + rebuild ran under ACCESS EXCLUSIVE on every deploy;
an unconditional backfill UPDATE would full-scan every time.
**Guard:** one-time work gated on catalog state via `DO $$` column-absence check
(schema.sql:151-169); partial unique indexes with IF NOT EXISTS; whole apply
serialized by pg_advisory_xact_lock (parallel test packages deadlocked without it).
**Rule:** everything in schema.sql runs on every deploy against a live DB — gate
expensive one-time work on catalog state; never drop/recreate unconditionally.

## L13 — Poison messages: ack undecodable, Term unprocessable

**Guard:** JSON unmarshal failure → immediate ack (nats.go:522-526); deterministic
failure → bounded retry then Term with loud slog.Error; retry logging throttled
(first + ~1/min).
**Rule:** never NAK an undecodable message (infinite redelivery); never let one
bad event starve a MaxAckPending=1 partition.

## L14 — Consumer/partition config drift

**Guard:** `reconcileRunEventConsumer` compares 10 fields, UpdateConsumer,
fallback delete+recreate. Partition count read via the SAME env chain on both
sides (`ULTRA_NATS_EVENT_PARTITIONS` first — Go config.go:109-112, Python
config.py:411-412).
**Rule:** consumer tuning changes are reconcile-safe IF you also update
`runEventConsumerConfigMatches`; partition-count changes require a coordinated
producer+consumer deploy — a mismatch silently strands events on unconsumed
subjects.

## L15 — NAKs for transient conditions always carry a delay

An immediate nak on EventPublishError burned MaxDeliver in seconds during a NATS
blip.
**Guard:** `_nak_message(message, delay_seconds=...)` (nats_worker.py:1105-1111).
**Rule:** transient NAK = delayed NAK, always. (The last residual violation —
the initial-status-check skip-publish failure — was fixed in PR #87 alongside
the shutdown-requeue NAK; see L18 for why the shutdown case needs its delay
even where MaxDeliver burn is not a concern.)

## L16 — Never mask a failed lease renewal

`return renewed or lease` silently fell back to the stale lease object → worker
believed it held a lease it had lost.
**Guard:** nats_worker.py:430 — failed renewal returns None, visibly. Worker keeps
computing on lease-service-unavailable; aborts ONLY on 409.
**Rule:** never coalesce a failed renewal into the old lease.
Check the current caller before deciding whether this historical failure remains.

## L17 — Ops: the NATS :4222 allowlist is a deploy-time trap

The edge firewall once omitted worker nodes, so a reboot could silently disconnect
part of the fleet from NATS.
**Rule:** adding a worker node requires adding it to the 4222 allowlist; the fleet
watchdog (5min systemd timer) alerts on NATS reachability.

## L18 — A dying worker's immediate NAK redelivers to itself (ghost checkout)

Found by the tier-2 chaos harness (tests/longhorizon/test_tier2_chaos_nats.py),
fixed in PR #87. On shutdown the worker NAK'd its in-flight job with no delay
while its own pull subscription still had an outstanding pull request (max-wait
2s). JetStream redelivered the message straight into the dying worker's buffer;
the delivery died with the connection, and the run stayed checked out to that
ghost until AckWait expired — 5 minutes at production settings — turning every
graceful deploy with an in-flight run into a 5-minute stall. The undelivered
buffered message also hung Drain() for its full 30s timeout on every such
shutdown.
**Guard:** `_SHUTDOWN_NAK_DELAY_SECONDS = _JOB_FETCH_MAX_WAIT_SECONDS + 1.0`
(nats_worker.py) — the shutdown NAK schedules redelivery beyond the worker's
own last possible pull request, so it lands on a live worker. Measured:
teardown 30s → 0.0s.
**Rule:** a NAK from a worker that is about to stop consuming must delay past
that worker's own pull max-wait. "Delayed NAK" is not only about MaxDeliver
burn (L15); an immediate NAK can be a self-redelivery.

## Historical tuning baseline

These values are incident-informed defaults, not a proof of optimality. Confirm
current constants and deployment overrides. Changes require workload evidence,
contract parity, and the corresponding tests.

AckWait 60s / MaxDeliver 20 / MaxAckPending 1 (nats.go:81-83); 64 partitions;
retry budgets 24 and 720 × 5s (nats.go:445-446); recovery interval 30s;
heartbeat-stale 2min / zombie 15min / redispatch 2min (service.go:176-188);
training jobs 15min without a worker, 3 starts, 7 days (training_recovery.go);
duplicates window 24h.

## Checkpoint completion and sibling workers

The historical delete-before-ACK bug is fixed in the current worker: terminal
handling confirms `_ack_message` before `_delete_checkpointer_thread`, retaining
and flushing state when ACK fails. Preserve this ordering.

When changing a sibling worker, inspect its current reconnect supervision,
delayed NAKs, lease renewal, checkpoint retention, and atomic output publication.
Reproduce a suspected defect before classifying it as open; old incident notes
are not evidence that the current implementation still has it.
