# 9. The generated WebAssembly is committed

Accepted, 2026-12-22

## Context

The frontend image is built from `frontend/` alone, by a pipeline that has Node and no
Rust. Most people who work on the frontend do not have Rust either.

## Decision

`cargo xtask build-wasm` writes the modules and their bindings to
`frontend/src/lens/engine/wasm/`, and they are committed, like the generated Go and
TypeScript clients. A manifest next to them records the versions of the tools and a hash over
everything that decides what is in them: the sources without their tests, the lock file, the
build settings and the program that builds them. `cargo xtask verify-wasm` compares it with the
present sources without a build. CI also builds the modules again and compares every byte. That
works because the same sources give the same bytes: `xtask` hides the computer's folders and the
name of its platform from the compiler. So far that is proven on one Mac, in several folders. The
first run of CI proves it on Linux.

## Consequences

- `pnpm dev`, `pnpm test:unit` and the production image need no Rust.
- Every change to what the browser gets carries about 1.7 MB (4.4 MB before compression) into
  the history. If that becomes a burden, the files move to a package registry without a change
  to their users.
- Reviewers cannot read a binary. They do not have to: CI compares it with a clean build.
- Two changes to the engine always conflict in `manifest.json`. Whoever merges them runs
  `cargo xtask build-wasm` and commits what it writes.
