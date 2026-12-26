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
works because the same sources give the same bytes on a Mac and on Linux: `xtask` hides the
computer's folders and the name of its platform from the compiler.

The same command writes `licenses.txt` beside the modules: the packages that are in them, Rust's
standard library, and the licences and notices of all, each text once. The page puts it behind the
notices of its own packages and shows both at `/licenses.txt`
(`frontend/scripts/licenses.mjs`). Cargo says what is in the modules. For the standard library the
modules themselves do: they name the source files in which they can stop with an error. A package
that neither Cargo nor Rust's own list knows ends the build.

## Consequences

- `pnpm dev`, `pnpm test:unit` and the production image need no Rust.
- Every change to what the browser gets carries about 1.7 MB (4.4 MB before compression) into
  the history. If that becomes a burden, the files move to a package registry without a change
  to their users.
- Reviewers cannot read a binary. They do not have to: CI compares it with a clean build.
- Two changes to the engine always conflict in `manifest.json`. Whoever merges them runs
  `cargo xtask build-wasm` and commits what it writes.
