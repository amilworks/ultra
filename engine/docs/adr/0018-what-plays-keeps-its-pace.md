# 18. What plays is as fine as the line and the memory allow

Accepted, 2026-12-28

## Context

A view that plays shows each step as finely as the pixels ask for. If a slice is too much for the
line, the player waits for it, up to half a second, and that is enough nearly always. A volume is
hundreds of times as much. At 10 steps a second, one with 256³ samples needs 3 Gbit/s for each
channel. So on nearly every line, and with two channels even beside the server, the steps came
without their details, or the player waited for each of them. What was on screen then was the
coarsest level, although the line had brought most of a better one and thrown it away.

Memory has the same limit. If only two steps fit into it, the next ones cannot be loaded ahead.

## Decision

- The view says how long each step is meant to stay on screen (`stepMs`). Only somebody who watches
  has a pace. A video that is saved takes every picture in full, however long that needs, so it says
  that it plays, but not how fast.
- From the finest level on, the [planner](../../crates/lens-plan/src/planner/pace.rs) takes the
  first one with which the steps can follow each other: the line brings one in time, as far as it
  has been measured, and there is room for six of them. A brick with a single value takes no room. How
  many others there are is known from the last steps, or from a coarser level of them.
- A step may take twice as long as it is meant to, but no longer than 400 ms, if it is finer for
  that. One level is eight times the samples. Without this, a line that is a little too slow would
  show an eighth of what it can bring.
- A level that is finer than the one on screen may need only 0.7 of the time and of the memory. No
  line is the same for long, and the picture would change with it.
- A step that comes too late halves the trust in what was measured. It grows again with every step
  that is in time. The little that comes for coarse steps makes a line look slower than it is, so a
  finer level is judged by what it needed when it was left.
- What is in memory needs no line. If all steps are there at a level, they are shown at that level.
  If only some of them are, they are no finer than the others.
- Once all steps are there, the line has nothing to do. Then the next finer level is loaded for all
  of them, if there is room for both, and shown when it is complete. A short series gets sharper from
  round to round.
- Of several pictures, the one that needs most gets coarser first. Those that do not change with the
  steps stay as they are. Some files have each slice in a chunk of its own, and their coarse levels
  in chunks of many. So a level that needs more than the finer one is left out, and if none needs
  less, it is the turn of another picture.
- When it stops, the picture is as fine as ever.

## Consequences

Chromium on an M4 Max, volumes of 16-bit samples in chunks of 64³, asked for 10 steps a second. The
first number is the steps that came in a second, the second one how many of them had all the details
of their level, and the third one that level:

| Volume, channels | Line | before | now |
|---|---|---|---|
| 256 × 256 × 128, 1 | next door | 10, all, 0 | 10, all, 0 |
| | 900 Mbit/s | 6.3, all, 0 | 9.7, all, 1 |
| | 200 Mbit/s | 7.3, none | 9.7, all, 1 |
| 512 × 512 × 256, 1 | next door | 8.3, all, 0 | 10, all, 1 |
| | 900 Mbit/s | 8.3, none | 10, all, 2 |
| | 200 Mbit/s | 7.3, none | 9.7, all, 2 |
| 512 × 512 × 256, 2 | next door | 4.3, all, 0 | 10, all, 1 |
| | 900 Mbit/s | 8.3, none | 9.7, all, 2 |
| | 200 Mbit/s | 7, none | 5, all, 2, or 10, all, 3 |
| 1024 × 1024 × 256, 2 | next door | 8.3, all, 1 | 10, all, 2 |
| | 900 Mbit/s | 8.3, none | 10, all, 3 |
| | 200 Mbit/s | 7.3, none | 9.7, all, 3 |

Where two are given, the line is just between two levels, and each was seen.

- Somebody who needs the finest level in motion makes a video, or lets a short series play for a few
  rounds. The report says that a picture is coarser because it plays, and the interface tells it.
- Volumes that are mostly empty are not shown finer than their size allows while they play. How much
  of the next step is empty is known only when it is there.
- What was on its way when somebody began to watch makes the first step late. After a line has become
  slower, it takes a few steps until the level fits it again, and longer until it gets
  finer. `crates/lens-plan/tests/slow_lines/playing.rs` plays both.

## Alternatives

*Always the asked pace* shows an eighth of the samples on a line that is ten per cent too slow.
*Leaving steps out* hides what somebody watches for. *A choice for the user* asks for something that
the planner knows and the user does not.
