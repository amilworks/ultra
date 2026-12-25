# 14. In a browser, programs are compiled in the background

Accepted, 2026-12-22

## Context

A driver compiles a program when it is first needed. For the volume programs that takes 0.1 to
0.8 s, and once per computer, because drivers keep what they have compiled. wgpu calls
`createRenderPipeline`. Chrome then compiles on the thread of its GPU process that also draws
the page. So the first volume on a new computer stopped not only our picture but the whole
page, although the renderer has a worker of its own: once or twice for 425 to 467 ms on an
M4 Max, and longer on slower machines.

`createRenderPipelineAsync` compiles on other threads, several programs at the same time.
wgpu 31 does not offer it.

## Decision

- `lens-gpu` does not compile by itself. It asks a `Compiler`, whose answer may be "not yet".
  A pass whose programs are not there is not drawn. The last picture stays, and a viewport
  that has never had one reports that it is loading. The time goes by without being counted as
  drawing time.
- The WebGPU module brings a compiler that uses `createRenderPipelineAsync`. wgpu hands out the
  browser's device. This one object gets a `createRenderPipeline` of its own, to which wgpu
  still gives the complete description. It passes the description on, and hands the finished
  program over when wgpu asks for the same pipeline again.
- What is needed now comes first. Programs for later, such as the one for the exact picture,
  begin once something is on screen. Safari 27 compiles one after the other, and would show
  nothing until the last one is there.
- A program for matter or surfaces is made for all channels of the view. One that cannot be shown yet
  takes part without values, so that no program has to be compiled again when it appears.
- All other hosts wait for the driver as before, and compile one program at a time while
  nothing moves.

Measured with programs that no cache knew, 512³ samples of 16 bits, 1280 × 800 pixels:

| | page stands still | first picture | exact picture |
|---|---|---|---|
| waiting | 426 ms, or 426 and 467 ms | about 460 ms | 1,040 to 1,180 ms |
| in the background | never for more than 34 ms | 520 to 578 ms | 734 to 790 ms |

## Consequences

- The page stays alive. In Chrome the exact picture comes 0.1 to 0.2 s later than if all
  programs began at once. In Safari the first volume comes 0.4 s earlier.
- The way in depends on how wgpu 31 is written inside. If a later version calls something
  else, the compiler notices that it was not asked, and programs are waited for as if it did
  not exist. The browser test then says so, because the page stands still again.
- If a program cannot be compiled, the browser's own function is asked once more, so that the
  error arrives where all others do.
- WebGL2 keeps waiting: 0.2 s once for the same volume. wgpu asks for the result as soon as it
  has started compiling.
- Safari 27 compiles in the place where it draws, whatever it is asked for. The page goes on, but
  the picture stands still. That is short only if programs are compiled quickly. Since
  [ADR 17](0017-one-type-of-texture.md) they take half as long, in Chrome too.

## Alternatives

*A change to wgpu* is the right place and should be proposed there. We did not want to
maintain a copy of it until then. *Compiling ahead*, for a volume while a slice is looked at,
would save the wait in Chrome and move it to another moment in Safari and with WebGL2. It is
once per computer and kind of data, so we have not built it. *Simpler programs* until the good
ones are there would mean even more programs.
