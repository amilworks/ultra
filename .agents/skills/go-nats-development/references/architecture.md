# Control plane architecture & conventions

Module `github.com/amilworks/bisque-ultra/backend/controlplane`, Go 1.25.0.
Deps: chi/v5, pgx/v5, nats.go v1.52.0, workos-go/v8, x/sync (singleflight), kin-openapi
(tests only). Pure Go, `CGO_ENABLED=0`.

Resolve symbols in current code before relying on a default or on a claim about what is
absent. Package manifests and executable tests override version snapshots here.

## Package map & dependency direction

```
cmd/ultra-control          → app, config          (main.go; subcommands: serve [default], migrate, scan-uploads)
internal/app               → config, domain, eventbus, httpapi, resources, runcontrol, store
internal/httpapi           → domain, eventbus, resources, runcontrol, store, chi
internal/resources         → domain, store
internal/runcontrol        → domain, eventbus, store
internal/store (+store/sqlc generated) → domain, pgx
internal/eventbus          → domain only
internal/domain            → stdlib only
internal/openapi           → tests only: the contract checks of api/openapi.yaml
```

ALL wiring/DI happens in `internal/app`. `New(cfg)`: store selection (Postgres if
`cfg.DatabaseURL` set, else memory), bus selection (NATS → `SplitBus`, else MemoryBus),
`runcontrol.NewServiceWithOptions`, WorkOS auth, then `httpapi.NewRouter(ServerDeps{...})`.
`Start(ctx)`: fence backfill, NATS ingest subscribe, and the periodic work (note expiry,
fence repair, run and training-job recovery, retention GC, delta-TTL GC). Periodic work goes through
`loops.every` (background.go), never through a ticker of its own: a pass that fails or
panics is logged and the next one runs. `Close` waits for all of it and then closes what
`New` opened, the last thing first; `New` does the same when a later step fails.
`main.go` sets a JSON `slog` default so package-level `slog.Info/Warn/Error(msg, "k", v)`
is the logging convention everywhere — no logger injection, no metrics library.

## HTTP layer

- Router: chi, built in `NewRouter` (router.go). ONE outer middleware:
  `recoverPanics` (middleware.go — panic → structured slog + JSON 500;
  re-panics `http.ErrAbortHandler`). No logging/request-id middleware.
- Who may call a route stands in its line: `users.Get(...)`, `workers.Post(...)`,
  `adminsAndWorkers.Post(...)`. Each group checks its callers with `deps.allow(...)`
  (access.go); `public` checks nobody. A new route also goes into `whoMayCall` in
  access_test.go, whose tests walk the router as a stranger, a user, an admin and a worker,
  and into `api/openapi.yaml`, where `security` names the same callers.
- Handler shape: `func (deps ServerDeps) handleX(w http.ResponseWriter, r *http.Request)`
  — value receiver on ServerDeps; first line `if !deps.ready(w) { return }` (503 when
  store/runs not configured). Path params: `chi.URLParam(r, "run_id")`, already decoded
  by `decodePathParameters`; one that contains a slash is refused before the handler (400).
- Decode: `decodeJSON(w, r, &target)` — MaxBytesReader 16MiB, rejects trailing JSON,
  413/400 written for you, returns bool; `decodeOptionalJSON` where a body is optional.
  A test refuses handlers that read `r.Body` themselves.
- Errors: `writeError(w, status, err)` → `{"error": "..."}`;
  `writeStoreError(w, err)` maps `store.ErrNotFound`→404, `store.ErrConflict`→409, else 500.
  Success: `writeJSON(w, http.StatusOK, v)`.
- Pagination: offset/limit lists use `parseLimit`/`clampLimit`/`parseOffset` and return
  `count, total_count, limit, offset, has_more`. Run events use opaque keyset cursors
  (cursor.go — base64url `"s:"+seq`; malformed cursor degrades to start, NEVER 400;
  `next_cursor`/`has_more` only on full forward pages; max page 1000).
- SSE: `writeSSE(w, event, payload)` (sse.go). `streamRunEvents` treats bus events only
  as WAKE-UPS and always re-reads the store for delivery — preserves cross-replica
  ordering. Heartbeat 15s, catch-up poll 1s. HTTP server Read/Write timeouts are 0
  (SSE-friendly); ReadHeaderTimeout 10s, IdleTimeout 120s. A stop ends the open streams
  (`ServerDeps.StreamsEnd`) and clients reconnect with their cursor; any other request
  gets 10s to finish. A new long-lived handler must watch `StreamsEnd` too.
- Perf idioms already in the codebase — reuse, don't reinvent: `singleflight.Group`
  for shared expensive snapshots, bounded LRU caches for image/tile responses, pooled
  512KiB copy buffers for uploads.

## Auth model

`allow` finds the caller once, before the handler, which reads it from the request:
`principalFromRequest(r)` → `requestPrincipal{UserID, OrgID, Role}`, whose data the request
may reach, and `callerFromRequest(r).worker`, whether a worker asks. Priority: worker token
→ WorkOS cookie → dev headers/cookie → `"local-user"`.

- **Worker token**: `X-Ultra-Worker-Token` or `Authorization: Bearer` vs
  `ULTRA_CONTROL_WORKER_TOKEN`, constant-time compare. A request that carries one is a
  worker's and nobody else's: a wrong token is ALWAYS 401, never falls through to user
  scoping, and so is a valid one on a route that is not for workers. A worker names the
  account it works for in `X-Ultra-User-Id`; the BisQue, upload and Notes routes take the
  owner of the run in `X-Ultra-Run-Id` instead and need its live lease. Without a
  configured token the routes for workers are open to users.
- **WorkOS** (prod, `ULTRA_CONTROL_AUTH_PROVIDER=workos`): sealed cookie
  `ultra_workos_session` (7d) + PKCE state cookie (10m); refresh via singleflight +
  1-minute sha256-keyed grace cache (WorkOS rotates single-use refresh tokens);
  refresh deliberately detached from request ctx; `invalid_grant` → cookie cleared.
  First login auto-creates a `control_users` row (researcher/active).
  `ULTRA_CONTROL_ADMIN_EMAILS` allowlist is FINAL authority on admin role.
- **Dev** (default): `X-Ultra-User-Id`/`X-Ultra-Org-Id`/`X-Ultra-Role` headers or
  `ultra_dev_auth` cookie. `Config.Validate()` refuses dev auth in production unless
  explicitly overridden.
- **Ownership lives in the STORE, not handlers**: every user-facing read goes through
  a `...ForUser` store method taking `principal.UserID` (SQL joins on owner, or share
  grants). Convention: add BOTH the unscoped method (worker path) and the `ForUser`
  variant, pick by who asks (`runForWorkerOrUser` is the model).
- Model-safe projection: worker-facing resource responses omit StorageURI/StoragePath
  so the agent never sees host paths.

## Store layer

- Two full implementations, `PostgresStore` and `MemoryStore`, with a file per subject for
  each: `runs_postgres.go` and `runs_memory.go`, and so on. **Every new store feature is
  implemented on BOTH.** Each consumer names what it calls:
  `runcontrol.Store`, `resources.Store`, and `httpapi.Store` (`internal/httpapi/stores.go`,
  made of small interfaces by subject). A new method goes into the interface of its
  subject; the compiler then asks both stores for it, and handlers call `deps.Store.X`.
- sqlc: schema `internal/store/schema.sql`, queries `internal/store/queries.sql`,
  output `internal/store/sqlc` (committed). Regenerate with `make control-generate`
  (sqlc v1.31.1 pinned via `go run ...@version`). Query naming
  `-- name: X :one|:many|:exec`; tenant variants suffixed `ForUser`/`ForOwner`.
- A query that stands alone goes through sqlc: `s.queries.X(...)`, `:batchone` for many
  rows in one trip. Queries that share a part are hand-written with the part as a
  constant: the columns of a table (`resourceColumns` + `scanResource`), who may read
  (`resourceOwnedSQL`, `resourceSharedSQL`), the filter of the file lists. Read lists with
  `queryRecords`; name the arguments with `pgx.StrictNamedArgs`, which refuses a missing one.
- Transactions: `s.inTx(ctx, func(tx pgx.Tx) error { ... })` begins, commits, rolls back
  and translates the error; the function hands its results out through captured variables.
  Inside it: `s.queries.WithTx(tx)`, and `SELECT ... FOR UPDATE` for row locks.
- **Migrations: `schema.sql` is the only source of truth.** `ultra-control migrate`
  → `ApplyPostgresSchema` executes the ENTIRE embedded schema.sql under
  `pg_advisory_xact_lock(hashtext('ultra_control_schema_apply'))` (parallel appliers
  deadlocked without it) and records `store.SchemaVersion` in `control_schema_version`.
  Raise that number with every change of the file (a test compares the two).
  `VerifyPostgresSchema` refuses to serve on a lower version and accepts a higher one,
  so an earlier release starts again after a rollback. A database without a recorded
  version is checked against the `requiredPostgresControlTables` list, with a warning.
- Table naming `control_<plural>`. Everything idempotent: `CREATE TABLE IF NOT EXISTS`,
  `CREATE INDEX IF NOT EXISTS`, one-time backfills in `DO $$` blocks gated on
  column absence (see the `source_sequence` block in schema.sql).
- Ingest error classification for NATS retries lives here:
  `store.IsTransientIngestError` (PG classes 08/57/53, 40001/40P01, net.Error,
  timeouts, closed pool) vs `IsDeterministicIngestError` (22/42/54/23) in
  `ingest_errors.go`. New store errors on the ingest path must classify correctly.

## OpenAPI — NOT spec-first

Handlers and routes are 100% hand-written in httpapi. `api/openapi.yaml` is
documentation-as-contract, also written by hand, and enforced by the tests in
`internal/openapi`: it must be a valid document, name exactly the routes of
`NewRouter`, and name every `/v2` path in `frontend/src/lib/api.ts`. Nothing is
generated from it.

## Config

Single `config.Load()` reading env at startup; no files/flags. Prefix
`ULTRA_CONTROL_*` with legacy fallbacks chained (e.g. DatabaseURL ← `RUN_STORE_PATH`).
Durations are `*_SECONDS`/`*_HOURS` integers. An empty variable has its default. A number
or a switch that cannot be read stops the start: `Config.Validate()` (first thing in
`app.New` and `MigratePostgres`) names all of them in one message, and enforces the
production prerequisites. Subsystem-local httpapi knobs (image caches, VLM captioning,
NIfTI decompress, etc.) are package variables next to their use instead,
`config.Setting(name, default, config.Switch)`; `Load` checks these too. Do not parse
`os.Getenv` by hand.

Key defaults: HTTP `127.0.0.1:8000` (container: `0.0.0.0:8000`); stream `ULTRA_RUNS`;
subjects `ultra.runs.jobs` / `ultra.runs.events` / `ultra.runs.cancel` /
`ultra.data_agent.jobs` (image jobs) / `ultra.training.jobs`; ingest consumer
`ultra-control-event-ingest`; worker durable `ultra-deepagents-worker`; partitions 64 (env chain
`ULTRA_NATS_EVENT_PARTITIONS` → `ULTRA_CONTROL_NATS_EVENT_PARTITIONS` — deliberately
mirrors the Python worker so one var keeps both sides agreeing); retention 72h/8GiB;
DB pool max 8; run and training-job recovery on (30s interval); retention GC OFF by default (deletes
data); delta TTL 0 = disabled.

## Domain idioms

- IDs: `domain.NewID("prefix")` → `prefix_<32 hex>`. Time: `domain.Now()` = UTC.
- Run statuses: `queued/running/waiting_for_input/waiting_for_task/succeeded/failed/canceled`;
  terminal check `RunStatus.Finished()`. The terminal set is ALSO written out in SQL
  (`appendRunEventIfRunActiveSQL` in run_events_postgres.go, others in queries.sql) — keep them in sync.
- Errors: wrap with `fmt.Errorf("context: %w", err)`; classify with
  `errors.Is/As` against sentinels (`store.ErrNotFound`, `store.ErrConflict`,
  `runcontrol.ErrRunEventPredecessorPending`, `runcontrol.ErrRunEventFanoutUnavailable`).
- Context values only via typed key structs (`runEventGateBypassKey{}` pattern).
- Concurrency: striped mutexes for idempotency (`[64]sync.Mutex` /
  `[128]sync.Mutex` in runcontrol), singleflight for shared expensive ops.
- Idempotent run creation: `Idempotency-Key` header → `FindRunByIdempotencyKey` under
  striped lock + DB unique index.

## Latency expectations

If your change adds work to a hot path (run create, event ingest, event list),
benchmark ingest changes (`BenchmarkIngestRunEventPostgres` — the consumer is serial
per partition, so events/sec ≈ 1e9/(ns/op)).
