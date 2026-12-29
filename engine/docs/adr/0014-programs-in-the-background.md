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
- When a volume is all that is shown and has been at rest for three seconds, the programs of its
  other projections are compiled, one after the other, and first those for what is drawn at once.
  Labels have no others, and for nothing but masks the page offers none. Whatever happens comes
  first. While one is on its way the GPU draws a pixel. Once that has come back before the program,
  the browser is known to compile beside drawing. Where it never does, as in Safari, a gesture has
  to wait for the program that was begun. So there one that takes more than half a second is the
  last one, and so is one that was in somebody's way. A renderer that takes the place of one that
  has stopped begins none, because one of them may have been the reason, nor does one that draws
  with a processor.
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
- Another projection of a volume is there with the next refresh of the screen. Measured on an M4 Max
  with 256 × 256 × 128 samples of 16 bits, 1000 × 700 pixels, and programs that no cache knew:

  | the program is compiled | first picture | exact picture |
  |---|---|---|
  | Chrome, when somebody chooses the projection | 179 to 243 ms | 397 to 619 ms |
  | Chrome, at rest | 1 ms | 138 to 222 ms |
  | Safari 27, when somebody chooses the projection | 355 to 489 ms | 440 to 1,206 ms |
  | Safari 27, at rest | up to 2 ms | up to 351 ms |

  On a weak machine this keeps one processor busy for some seconds while nothing moves, once for
  each kind of data. Meanwhile the volume can be turned as smoothly as ever in Chrome. In Safari the
  picture stands still until the program is there, for up to 0.4 s here, and hardly ever twice. On
  a slower Mac a program may well take more than half a second. Then only one is compiled at rest.
- Safari 27 compiles in the place where it draws, whatever it is asked for. The page goes on, but
  the picture stands still. That is short only if programs are compiled quickly. Since
  [ADR 17](0017-one-type-of-texture.md) they take half as long, in Chrome too.

## Alternatives

*A change to wgpu* would be the right place. Until it has one, we would have to maintain a copy
of wgpu. *Compiling for a volume while a slice is looked at* would gain little: its programs are
compiled while its samples are on their way. *Compiling ahead with WebGL2* would let the page stand
still for a moment that nobody has caused, once for each program. *Simpler programs* until the good
ones are there would mean even more programs.
