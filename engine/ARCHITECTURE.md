# The Lens engine

The Lens engine draws multidimensional scientific images: slices, slabs and volumes of
data that may be far larger than memory, on a phone as well as on a workstation. It is
written in Rust, runs in the browser as WebAssembly and draws with the GPU through wgpu.

It is built on three ideas.

1. **The server sends numbers, the browser makes pictures.** The server never renders,
   windows or colours anything. It serves chunks of data and a description of them. There is
   one exception: the small pictures in the list of files (`httpapi/lens_thumbnail.go`). They
   are there to find a file again, not to read it, and nobody has to download a volume for them.
2. **The picture has a definition.** [`docs/picture.md`](docs/picture.md) says what every
   pixel shows. One renderer implements it plainly, another one fast, and they are
   compared. While something moves or loads, the screen may show a preview. When it rests,
   it shows the defined picture, and the engine says which of the two is on screen.
3. **Deciding is separate from doing.** What to load, keep and draw is decided by code
   that has no network, clock or GPU in it. That code can be tested completely.

## Processes

```
 main thread      React: controls, text, view state                      frontend/src/lens
      │  view, gestures, size                 report, camera, errors  ▲
      ▼                                                                │
 render worker    lens_web_render.wasm: planner + GPU renderer         │ owns the canvas
      │  block requests                       decoded blocks  ▲
      ▼                                                        │
 data workers     lens_web_data.wasm: fetch, decode, statistics         1 to 6 of them
      │  HTTP range requests                  stored bytes  ▲
      ▼                                                      │
 server           document + chunks                                      docs/wire.md
```

The chunks of a video are made in a data worker: `lens_web_video.wasm` says what to fetch and to decode,
and the decoder of the browser does it ([ADR 19](docs/adr/0019-the-browser-decodes-videos.md)). One
worker reads a video alone, because there is one decoder.

The main thread never touches a voxel and never waits for the engine. Decoded blocks go
from a data worker to the render worker without passing it. In Safari's engine workers only
hear each other at once if they have a timer: `hear` in `frontend/src/lens/engine/scope.ts`.

React owns *what* is shown: a [`View`](crates/lens-core/src/view.rs) and a `Stage`, the places
on the screen where it is shown. Both are plain data that can be stored, sent and replayed.
The engine owns *how*. During a gesture the engine moves the camera itself, so that
interaction does not wait for React, and reports the new camera.

The server's part is in Go, in `backend/controlplane/internal`: `httpapi/lens_*.go` answers the
requests, `tiff` and `raster` read files, `video` finds the pictures in a video, and `coarse`
computes levels that a file does not have. An OME-Zarr store is served as it was uploaded.

## Crates

Each crate may use only crates above it. `cargo xtask check-layers` enforces this.

| Crate | What it is | Knows about |
|---|---|---|
| `lens-core` | The vocabulary: geometry, cameras, tone, colour, view and source descriptions | nothing else |
| `lens-data` | Reads OME-Zarr: metadata, shards, codecs. Turns stored bytes into bricks | bytes, not where they come from |
| `lens-video` | Makes the chunks of a video: which parts of the file, what the decoder does, colours and levels | parts and decoded pictures, not the decoder |
| `lens-plan` | Decides: levels, bricks, loading order, eviction, page tables, quality | time and results as arguments |
| `lens-cpu` | The definition of the picture as plain `f64` code. The judge in tests | `lens-core` |
| `lens-gpu` | Draws a [`Frame`](crates/lens-plan/src/frame.rs) with wgpu and WGSL | the frame, not the view |
| `lens-engine` | Planner and GPU renderer tied together, and what is done while nobody asks for anything. What a host uses | both |
| `lens-testkit` | Phantoms, stores in memory, picture comparison. Never shipped | `lens-cpu`, what a store looks like |
| `lens-cli` | The program `lens`: says what an OME-Zarr folder holds, and draws it as a PNG without a browser. For tests and benchmarks | `lens-engine`, `lens-cpu`, folders |
| `lens-web-render`, `lens-web-data`, `lens-web-video` | The three WebAssembly modules: types in, types out, no logic. The first also knows how to compile programs [in the background](docs/adr/0014-programs-in-the-background.md) | the browser |
| `xtask` | Developer and CI commands | the toolchain |

`wgpu` appears only in `lens-gpu` and the crates that open a device for it. `web-sys`
appears only in the three web crates.

## The life of a picture

1. The host opens a file: it fetches the document and hands it to the data workers. `lens-data`
   turns it into a `SourceInfo`, which goes to the main thread and the render worker.
2. The main thread sends a `View`. For each viewport the planner chooses the level whose
   samples match the pixels, lists the bricks that are visible and orders them: the
   coarsest level first, so there is always something to show, then the wanted level from
   the centre outwards. Where there are many levels, one in between comes before the wanted
   one, but not for a video, whose levels all come at the same time, and not for a slice of a stack
   if the server would have to compute more than half as much of it as there is of the wanted one. A
   slice whose wanted level costs less than the coarsest begins with the wanted one until somebody
   has moved, and while it plays through time alone. If the server has yet to compute the coarsest
   level of a stack, a slice of level 0 does not wait for it.
3. Bricks that are not in memory are requested in **blocks**, which line up with the chunks
   of the file, or with [pieces](docs/adr/0016-pieces-of-chunks.md) of large ones. The three
   colours of a picture are always in one block, so that they arrive together. All blocks of a
   chunk go to the same data worker, new chunks to the workers in turn. It fetches the chunks,
   keeps them compressed and decoded as far as its memory goes, cuts them into bricks and notes
   the smallest and largest value of each. When asked, it also finds a window for a channel
   whose file states none. Only as much is
   [on its way](docs/adr/0015-requests-follow-the-line.md) as the line needs.
4. Arriving bricks get a **slot** in the atlas, one large GPU texture. If it is full, the
   brick that has not been drawn for the longest time gives way. A brick with a single value
   takes no slot, so a volume that is mostly empty is shown
   [finer](crates/lens-plan/src/planner/sparse.rs) than its size allows. A second, small texture
   holds the range of values in every cell of 8³ samples.
5. The planner writes the **page table**: for every visible brick of every level, where it
   is. It is written from scratch whenever something changes, so it cannot drift from the
   truth.
6. The renderer draws. A shader looks a position up in the page table, reads the wanted
   level, or the next coarser one that is there. Rays pass over cells whose values cannot
   show. There is one small program for each kind of picture, put together when it is first
   likely to be needed.
7. While anything moves, all pictures of a refresh together are kept
   [within the frame time](docs/adr/0003-exact-at-rest.md), by leaving out steps, slices and
   pixels. When nothing moves, the exact picture is drawn in small pieces and replaces the
   preview when it is complete. Before the report calls it exact, a pixel is read back,
   because a system that takes the GPU away does not always say so. Then the engine sleeps.

## Limits

The engine asks for no more than it may take on the machine it runs on. The numbers are in
[`machine.rs`](crates/lens-engine/src/machine.rs), those of the data workers in the host.

| | GPU memory | Largest block | Under way at once | Data workers |
|---|---|---|---|---|
| Phone or tablet | 160 MiB | 4 MiB | 32 MiB | 1 to 2 |
| Computer without a GPU | 256 MiB | 16 MiB | 128 MiB | up to 6 |
| WebGL2, or less than 8 GB of memory | 384 MiB | 16 MiB | 128 MiB | up to 6 |
| Other computers | 512 MiB | 16 MiB | 128 MiB | up to 6 |
| 16 GB of memory or more | 1024 MiB | 16 MiB | 128 MiB | up to 6 |

On a phone, slices beside each other need no more than these 160 MiB of the file either, unless it
has no coarser levels or somebody asks for all of them. This matters where a slice across x or y
needs all images of a large stack, as in most OME-Zarr stores. They load more than they need in a
window that keeps nothing, such as a private one. There the images that the data workers have no
room for are asked for again.

Data that does not fit is shown at the level that does, and the report says so. A picture
never fails because a file is large. For a moment more may be under way than the table allows:
the first parts of a picture wait only for each other. The details of the slice with the least to
load do not wait for a block that is cut from many large images, and those of no slice wait for
first parts that the server has yet to compute from a stack. Of a volume that is mostly empty, up to
eight times the GPU memory is loaded, but no more than 8,192 bricks. Most of that packs to hardly
anything, and it is loaded only while nobody waits for anything else.

The data workers keep 256 MiB of chunks between them, on a phone 48 MiB. While one of them puts a
large block together it needs up to 60 MiB more, and WebAssembly never gives memory back. So a
worker that has grown with a file is replaced as soon as that is closed. The one that reads a video
has all of the 256 MiB, half of them for decoded pictures. A page with the whole app
that has shown ten files of up to 5 GB has about 700 MB, for a few seconds up to 1.3 GB, and the
browser's graphics process up to 1.8 GB. With a small file after them the page has about 150 MB. A
minute after the viewer is left, both have given it back.

## When something breaks

The render worker ends if its code panics, if the browser takes the GPU away, if memory runs
out, if the GPU reports an error, or if it draws nothing any more without saying so. All five
are handled in one way: the host makes a new canvas and a new worker, and sends it the last
view and the cameras. The same happens if a worker does not answer for half a minute, or if a
data worker ends. A finished picture of the old canvas stays in front until the new one
shows the same, but not if memory ran out or the GPU reported an error: then it may be wrong.
After one of these two, or if it happens twice within five minutes, the new one gets half of
the GPU memory. After the fourth time within five minutes the host gives up and the interface
offers the previous viewer. It gives up at once if one of the engine's own files does not
arrive.

A GPU that is lost in the middle of a picture may be lost because of it, for instance through a
faulty driver. So there is only one more try, with WebGL2, whose drivers are others, and with
half of the memory. A second loss within five minutes is the end. More of them would harm others:
after three crashes of its GPU process Chromium has no graphics for any page, until somebody
starts it again.

If the server cannot be reached, or a proxy in front of it says that it cannot, everything
waits and is tried again by itself: after one second, then after two and four, and from then on
every five. Only an answer of the server ends that, not what the browser had kept. The report
names a lost connection only once a second try has failed, and only while something in sight is
missing. A block that the server has trouble with is asked for four times. What arrives damaged
is fetched once more, past every cache, because a browser keeps an answer for days whatever is
in it. Then it is left out, and the report says so. A channel of which nothing arrives does not
hide the others ([picture.md](docs/picture.md)). After a refusal, and when the file was
replaced, nothing more is asked for until the host says so.

## Rules

- **One definition.** Tone, colour and geometry exist once, in `lens-core`. A shader or a
  server that needs the same rule has a test against it.
- **Codes stay codes.** A sample keeps its stored value from the file to the shader. The
  window is applied last. A value shown as text is read from the file's own chunk, never
  from the GPU or a coarser level.
- **Nothing is silently replaced.** A failed request, a missing chunk, a coarser level and
  a preview are four different things, and the frame report names each.
- **No panics.** A panic ends the WebAssembly instance. Library code returns errors, and
  Clippy rejects `unwrap`, `expect` and `panic!`.
- **Files are hostile.** Every size read from a file is checked against a limit before
  memory is reserved for it.
- **The same input gives the same picture.** No iteration over hash maps, no wall clock, no
  random numbers in planning or drawing.
- **Idle means idle.** No frame is drawn when nothing changed.

## How it is tested

| Question | Test |
|---|---|
| Is the definition right? | `lens-core` and `lens-cpu` against numbers worked out by hand. [`docs/contract.md`](docs/contract.md) lists which test shows which rule of the platform |
| Does the GPU draw it? | `lens-gpu` against `lens-cpu`, pixel by pixel: a list of cases, and random scenes |
| Does the whole engine arrive there? | The program `lens` with a store in a folder and a view, until its engine rests, then the same comparison: `lens-cli/tests/program/pictures.rs`. `lens-engine/tests/life.rs` plays a host with samples in memory |
| Do decisions hold for any input? | Property tests in `lens-plan`: page entries only name live slots, every claimed brick finds room, every state settles |
| Is it quick over a slow line? | `lens-plan/tests/slow_lines.rs`: whole sessions with a simulated browser, line and server |
| Does it read real files? | `lens-data` against stores and chunks that `zarr-python` and `numcodecs` have written, old and new versions of both, against computed ones, and against broken files |
| Does it show the right picture of a video? | `lens-video/tests/decoder.rs`: whole sessions with a simulated server and decoder. In real browsers, `verify:lens` compares every pixel of videos whose content can be computed |
| Does it work in a browser? | `pnpm --dir frontend verify:lens`: the same list of cases in Chromium with WebGPU and WebGL2 in software, on a Mac also on the GPU and in Safari's engine, and what happens to browsers: crashes, a lost GPU, refusals, odd sizes |
| Is it fast, and does it stay fast? | `cargo bench -p lens-gpu --bench frames`, in a browser `verify:lens --only speed`, and a size limit on the WebAssembly files |

## Where to look

- [`docs/picture.md`](docs/picture.md) – what a pixel shows
- [`docs/contract.md`](docs/contract.md) – which rules of the platform it follows, and which it changes
- [`docs/wire.md`](docs/wire.md) – what the server sends
- [`docs/adr/`](docs/adr) – why things are the way they are, one page per decision
- [`docs/working.md`](docs/working.md) – building, testing, and recipes for common changes
