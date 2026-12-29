# Contributing to BisQue Ultra

Thanks for contributing! A few lightweight conventions keep the repo tidy and the
history readable.

## Branches & pull requests

- Branch off `main` with a descriptive name: `feat/…`, `fix/…`, `chore/…`, `refactor/…`.
- Use [Conventional Commits](https://www.conventionalcommits.org/) for commit subjects —
  `feat(viewer): …`, `fix(control-plane): …`, `chore(ci): …`.
- Open the PR into `main` and fill out the template. CI must be green before merge.

## Labels

Every issue and PR uses a scoped taxonomy so you can filter by *what · where · how urgent*:

- **`type:`** — exactly one per PR: `feature`, `fix`, `refactor`, `perf`, `docs`, `test`, `chore`.
- **`area:`** — one or more subsystems: `frontend`, `control-plane`, `worker`, `viewer`, `data`,
  `infra`, `agents`. These are **applied automatically** from your changed paths by the labeler
  bot ([`.github/labeler.yml`](.github/labeler.yml)) — adjust if it guesses wrong.
- **`priority:`** — `high` / `medium` / `low`, mainly for triaging open issues.
- **`breaking-change`** — backwards-incompatible API, schema, or contract changes.

Issue forms apply the right `type:` label for you (bug → `type: fix`, feature → `type: feature`).

## Local development

- **Run the stack:** `make up` starts the production-parity stack (see the [README](README.md)).
- **Go control-plane:** `make -C backend/controlplane test`  ·  `go vet ./...`
- **Frontend:**
  - `pnpm --dir frontend test:unit`
  - `pnpm --dir frontend typecheck`
  - `pnpm --dir frontend lint`
- **Python worker:** see `backend/deepagents_runtime/` (`uv` / `pyproject.toml`).
- **Lens engine (Rust):** `make engine-check`  ·  see [how we work on it](engine/docs/working.md).

Please keep changes focused, add tests where it makes sense, and never commit secrets or
generated build artifacts.

One exception: the WebAssembly modules in `frontend/src/lens/engine/wasm/` are built from
`engine/` and committed, so that the frontend and its image can be built without Rust
([why](engine/docs/adr/0009-generated-wasm-is-committed.md)). After a change to the engine,
`make engine-wasm` (`cargo xtask build-wasm` in `engine/`) builds them again. Commit them with
the change; CI builds them too and compares every byte.

**Work of others.** The packages in the page get into the list behind Settings, About, Licenses by
themselves. A license that nobody has looked at yet stops the build. If you copy code, a font, a
picture or a table into the repository, add its owner and its license to that list: `OTHERS` in
`frontend/scripts/licenses.mjs`.
