# 1. Decide in pure code, act at the edges

Accepted, 2026-12-22

## Context

A streaming renderer is hard to test when loading, timing and drawing are mixed. Today's
viewer decides what to fetch inside React effects and three.js objects, and its bugs show
up as flicker, stale slices and refetches that no test can reproduce.

## Decision

`lens-core`, `lens-data` and `lens-plan` perform no I/O, start no threads and read no
clock. They take events and the time as arguments and return what should be done.
`lens-gpu` and the web crates carry it out. A crate may only use crates above it in the
table in `ARCHITECTURE.md`, checked by `cargo xtask check-layers`.

## Consequences

- Any sequence of events can be written as a test, including a server that answers late,
  twice or never.
- The same code runs natively, in both browser backends and in the command-line tool.
- Some plumbing: decisions travel as data (`Frame`, `BlockRequest`), not as calls.

## Alternatives

*Async Rust in the browser.* Shorter at first, but the order of events is then decided by
the browser's scheduler, and cancelling is implicit.
