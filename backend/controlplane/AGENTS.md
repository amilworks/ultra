# Go control plane

Read the repository [working agreement](../../AGENTS.md) and the
[Go/NATS skill](../../.agents/skills/go-nats-development/SKILL.md) for changes in
this directory. The skill routes to architecture, transport, and incident details
only when they apply.

- Run Go commands from this module. Root `make control-*` targets delegate here.
- Wiring belongs in `internal/app`; HTTP in `internal/httpapi`; durable behavior in `internal/runcontrol` (runs), `internal/resources` (files) and `internal/store`; transport in `internal/eventbus`.
- A package has one file per subject, such as `runs.go` and `shares.go`. In the store, `runs_postgres.go` and `runs_memory.go` hold the two implementations and `runs.go` what both use. Add new code to the file of its subject.
- Add a route to the group of its callers in `internal/httpapi/router.go`, to `whoMayCall` in the test and to `api/openapi.yaml`. Derive the principal from authenticated context. Use owner-scoped store methods for user paths. An invalid presented worker token must not fall through to user access.
- Keep shared behavior consistent across PostgreSQL and memory implementations. A memory test does not establish PostgreSQL transaction, constraint, or locking behavior.
- SQL lives in two places. A query that stands alone goes into `internal/store/queries.sql`, where sqlc checks it against the schema. Queries that share a part (who may read a file, the filter of a list, the columns of a table) are hand-written, and the shared part is a constant: each such table has one `…Columns` constant and one `scan…` function, used by every query that returns its rows. Do not write a list of columns a second time.
- `internal/store/schema.sql` is applied as a whole. Make DDL repeatable, bound one-time work, raise `store.SchemaVersion` with every change, and keep the sqlc sources consistent.
- Preserve durable-commit-before-ACK, idempotent replay, store sequence ordering, fenced leases, and transient-error retention. Review matching Python producers when changing event fields or transport configuration.
- Regenerate sqlc after editing its sources. Use the [verification guide](../../.agents/guidance/verification.md) to select unit, real PostgreSQL/NATS, and generation checks.

## Code Review Rules

Pay particular attention to tenant scope, database clock/lease semantics,
duplicate-before-liveness handling, lock order, replayed side effects, and tests
that silently skip without PostgreSQL or NATS. Inspect a named contract test's
actual assertions before treating it as cross-language proof.
