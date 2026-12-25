# 15. As much is on its way as the line needs

Accepted, 2026-12-22

## Context

A view may need hundreds of chunks. If all of them are requested at once, they arrive side by
side: on a slow line nothing is complete for seconds, and what becomes urgent meanwhile waits
behind what nobody looks at any more. That may be the next slice, another file, or a request of
the app that has nothing to do with the picture. If too few are requested, a fast line to a
distant server is idle most of the time. Nobody tells us how fast the line is or how far away
the server is.

## Decision

- As much is on its way as arrives in a quarter of a second, and in the time that a request
  takes to the server and back. The [loader](../../crates/lens-plan/src/loading.rs) measures
  both.
- The host says for each block how many samples the server has sent for it, and how long the
  server took to begin. What the browser had kept from an earlier visit does not count as sent.
  Counting it would make every line look like the fastest one.
- Sizes are those of the decoded samples inside the picture. Nothing else is known before an
  answer arrives, and the padding of chunks at the edge hardly takes any room in a compressed
  file. A block that is cut from chunks on their way costs only what these do not bring.
- The next request leaves a moment before the line would be idle, so that its answer begins
  when the last one ends. A block that is cut from many chunks waits until the line is free,
  because its answers would take the line from those that are nearly complete.
- The first parts of a picture do not wait for each other, and little else travels beside them.
  Neighbouring slices and time points are read while nothing else is, until somebody has moved.
  From then on they have a share of their own, and there are more of them the faster somebody
  goes: as many steps as they take in a quarter of a second, but between 6 and 32.

## Consequences

- At 50 Mbit/s, a file with four channels that is opened again shows its picture after 0.15 s,
  and the next file after 0.25 s (1.2 s when what came from the browser's memory was counted).
- `crates/lens-plan/tests/slow_lines.rs` plays whole sessions over simulated lines. A change to
  the loader has to keep them quick, and shows there what it does to the others.
- Dragging through a volume that has its slices 64 to a chunk does not stop where the next
  chunks begin, if the line can carry them at all. With 512³ samples in four channels from a
  server on the same computer, 114 slices of 120 are on screen each second. With always 6 steps
  ahead there were 89, and gaps of 67 ms.
- Chunks that compress very differently make the estimate wrong for a moment. The line is then
  idle, or busy with more than it should be, for as long as one chunk takes.
- A host that says nothing is taken for one next door to its server. The command-line program
  and the tests are such hosts.

## Alternatives

*A fixed number of requests* fits one line and one size of chunk. *Everything at once, with
priorities* leaves the order to servers and proxies, many of which ignore them, and what was
sent for nothing has used the line. *`navigator.connection`* exists in Chromium only, and gives
rounded values about the last minutes instead of the server at hand.
