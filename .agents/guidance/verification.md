# Choosing development checks

Choose proof from the changed behavior and its failure modes. Run a focused check
while editing, then the relevant subsystem checks before handoff. A documentation
or instruction change needs its own validation, not every product suite.

## Commands and scope

Commands below run at the repository root unless the directory is specified.
The Makefile, package scripts, and CI remain the executable authority.

| Changed surface | Focused check | Broader proof when the behavior warrants it |
| --- | --- | --- |
| Codex instructions or project skills | `make codex-verify` (includes the validator's tests) | Inspect skill routing and references |
| Root Python/tests | `uv run --extra dev python -m pytest <paths>`, or in the runtime environment as PR CI does: `uv run --project backend/deepagents_runtime --locked --extra dev python -m pytest <paths>` | `make test`; `make quality` for affected Python quality |
| Python runtime | In `backend/deepagents_runtime`: `uv run --frozen --python 3.11 --extra dev python -m pytest <paths>` | `make deepagents-test` |
| Worker transport, leases, recovery | `make deepagents-worker-test` and relevant Go packages | Real PostgreSQL/NATS tests plus `make autonomy-gate` |
| Go | In `backend/controlplane`: `go test ./internal/<package>`; formatting check on changed Go files | `make control-test`, `go vet ./...`; real integration for storage/transport semantics |
| OpenAPI/schema/sqlc | `make control-generate`; inspect generated diff | Relevant API/store tests, real PostgreSQL for DDL/transaction changes |
| React/component behavior | In `frontend`: `pnpm test:unit <paths>` | `make frontend-quality` |
| Layout/theme/interaction | Isolated browser fixture, affected states and viewports | `make frontend-test-smoke` |
| App shell, typography, chunking | `pnpm --dir frontend build` and `pnpm --dir frontend bundle:check` | Browser smoke and relevant performance checks |
| Lens engine (`engine/`) and `frontend/src/lens` | In `engine`: `cargo test -p <crate>`; in `frontend`: `pnpm test:unit src/lens` | `make engine-wasm` if it reaches the browser, `make engine-check`, `pnpm --dir frontend verify:lens` |
| Scientific image/viewer/export | Numeric source/selector/units fixtures plus relevant rendered journey | Real decoder/data/GPU qualification where required by the claim |
| Worker dependencies | `make deepagents-worker-lock-check` | `make deepagents-worker-env-check` |

Do not replace failed implementation checks by weakening the assertions. New
tests should establish observable behavior or a meaningful invariant, including
the relevant boundary/failure case. No test is needed solely to repeat wording
or implementation structure in another file.

## Infrastructure and evidence limits

- `make control-test` runs Go tests, but tests requiring PostgreSQL/NATS skip without their test URLs. `make control-integration` uses a curated regex: inspect `backend/controlplane/Makefile` and run affected integration tests explicitly if absent from that selection. A green summary is not proof that a skipped test ran.
- Integration tests must use an isolated test database and transport namespace. Check service ownership before starting or restarting shared local infrastructure.
- `make autonomy-gate` combines runtime, frontend, Go integration, and soak checks. Use it for changes crossing those boundaries, not every localized edit.
- Root Ruff/MyPy tools come from the root development environment. For focused Ruff, use `uv run --extra dev ruff ...` at the root. The runtime's dev environment does not supply the root quality toolchain.
- `make quality` is a local gate; current PR CI does not run all of it. Go CI does not substitute for `go vet` or a formatting check.
- `make deepagents-smoke` calls a configured model endpoint. Live autonomy/delegation/rigor/episodic targets make real runs; use them only for the corresponding authorized qualification.
- The read-only browser smoke covers layout and navigation. It does not prove the full send/stream/reload mutation journey. Qualify that claim with an isolated mutation-capable fixture or an authorized live journey.
- Preserve resumable state on uncertain outcomes. For worker completion: durable terminal publication, confirmed broker ACK, then checkpoint deletion. For browser mutations: authoritative decoded receipt before clearing recovery.

## Handoff

Report the outcome and concise evidence: checks that ran, their result, and any
material unavailable proof. Once the requested behavior and required checks pass,
finish. Repeat or broaden verification only after a relevant change, failure, or
new concern. If a repair makes no progress, investigate a different hypothesis;
do not add an arbitrary number of review passes or silently declare completion.
