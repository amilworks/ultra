# Working on the engine

## Before a commit

```sh
cargo xtask build-wasm  # first, if anything that reaches the browser has changed
cargo xtask check       # format, lints (also for browsers), links in comments, layers, contract, ignored files, kept sources, modules, tests
pnpm --dir ../frontend verify:lens  # after that: pictures, accidents and the interface in real browsers
```

`cargo xtask check --no-tests` takes seconds once it has been built. CI
(`.github/workflows/lens-engine.yml`) runs the same commands, `cargo deny check`, and in a
browser `pnpm --dir frontend verify:lens --gpu software` in two parts: `--only pictures,life`
and `--only interface`. `cargo deny` is a program of its own; `deny.toml` says how to install it.

If a run of CI fails, it keeps what differs: `lens-pictures` has the pictures of the tests,
`lens-browser-pictures` and `lens-browser-interface` those of the browsers, and `lens-modules` the
modules that it has built. If only the modules differ, run `cargo xtask build-wasm` and commit what
it writes.

The tests draw with Metal or Vulkan. On Linux without a graphics card, install a driver that
draws on the processor, `libvulkan1` and `mesa-vulkan-drivers`, and set
`GALLIVM_PERF=no_aos_sampling`, as CI does. Without that the driver rounds what it has filtered to
8 bits, which is too little for samples of 16 bits.

`verify:lens` needs the packages of the frontend and Playwright's browser. The first time, run
`pnpm --dir ../frontend install` and `pnpm --dir ../frontend exec playwright install chromium`, on
Linux with `--with-deps`. Pictures that are wrong are then in `.tmp/lens/wrong`.

`verify:lens` draws on the processor, and on a Mac also with its graphics card and with Safari's
engine, in a window that nobody sees. That one needs Apple's Command Line Tools.
`--gpu hardware,software` goes without.

On a Mac `verify:lens --only interface --gpu hardware` takes half a minute. It opens files of known
content in the whole app, uses it as somebody would, and compares every picture and number.

The first `build-wasm` downloads `wasm-bindgen` and `wasm-opt` from GitHub into `target/tools`,
by exact version and checksum. It does so even if Cargo is told to stay offline.

## Drawing a file without a browser

```sh
cargo run --release -p lens-cli -- info <folder>
cargo run --release -p lens-cli -- render <folder> picture.png --look volume --stats
```

`--reference` draws the same picture with `lens-cpu`. If the two differ by more than rounding,
one of them is wrong. `--view` takes the path of a file with a `View` of the engine as JSON, such as
the one that `place.open` returns below.

## Looking at it in a browser

The application draws with the engine only if the control plane has
`ULTRA_CONTROL_LENS_ENGINE_ENABLED=true`: in `.env.docker` for `make up`, in `.env` for the
stack without Docker. Otherwise the previous viewer opens everything. `make run-frontend` serves
the frontend of this working copy at `http://localhost:5173` and sends its requests to port 8000.
Upload a file there and open it. After `cargo xtask build-wasm`, reload the page.

`http://localhost:5173/lens-harness.html` is the engine without the application, and the page
that `verify:lens` uses. It is empty until somebody says in the browser's console what to show.
This draws a volume that the application has. `<id>` is at the end of an open file's address:

```js
const place = new lens.Place();
const { view } = await place.open("/v2/uploads/<id>/lens");
for (const channel of view.channels) channel.window ??= { low: 0, high: 4000 };
const [ratio, black] = [devicePixelRatio, "#000000"];
const viewport = { id: 1, look: "volume", x: 0, y: 0, width: 800, height: 600, background: black };
place.show({ view, stage: {
  size: [800 * ratio, 600 * ratio], pixelRatio: ratio, viewports: [viewport],
  background: black, pending: "#333333", lines: "#888888",
} });
```

`place.reports` then holds what the engine says about the picture, and `place.faults` what went
wrong.

Do not measure the memory of a page that Playwright drives: it makes Chromium keep up to 200 MB of
answers for the page and for each worker. And `ps` counts shared memory. Ask Chromium for the
private footprint, with `Tracing` and `memory-infra`.

## Rules of the house

**Correct first.** `docs/picture.md` says what is right. If code and text differ, one of
them gets fixed in the same pull request. Numbers that a scientist reads never come from a
preview, a coarser level or the GPU.

**No panics.** Library code returns errors. Clippy rejects `unwrap`, `expect`, `panic!`;
prefer `get` to an index that a file or a user can influence. Tests may use all of them.

**Exceptions explain themselves.** `#[expect(lint, reason = "…")]`, not `#[allow]`. It
reports itself when it is no longer needed.

**Conversions go through `lens_core::num`.** `as` hides rounding, wrapping and saturation.

**The same input gives the same output.** No clock, no random numbers and no iteration over
a hash map in anything that decides or draws. Time is an argument.

**Files are hostile.** Before memory is reserved, the size that a file asks for is compared
with a limit. Offsets are added with `checked_add`. Every parser has a test with garbage.

**A dependency needs a reason.** Everything that ships costs download time. Versions live in
the workspace's `Cargo.toml`. New releases wait a week before they can be used. The licence of
each has to be in `deny.toml`, and `build-wasm` writes the notices of all into `licenses.txt`,
which people can read in the app.

**Words.** Modules and types are named after what they are, not after a pattern. Comments
say why, in short plain sentences, in British spelling. One idea per module.

## Tests

- A test is named after the fact it proves: `a_slice_that_has_to_load_does_not_leave_a_hole`.
- A rule of the platform's scientific contract is cited by number: "Contract C42".
  `docs/contract.md` names the tests of each rule, and `cargo xtask check-contract` fails if one
  of them is gone.
- Invariants get property tests (`proptest`), decisions get simulations.
- A new test must be able to fail. Break the code once and watch it.
- Pictures are compared with `lens_testkit`. When one differs, the test writes the expected
  picture and the actual one to `target/pictures/`. The tests of `lens-gpu` also name the wrong
  pixels, the others write the difference as a picture.
- `lens_testkit::cases()` has a small scene for every rule of `docs/picture.md` that one complete
  picture can show, and says what it leaves out. A new rule gets a scene.
  `cargo run --release -p lens-testkit --example gallery` draws them all, to look at.
- Random scenes find what nobody thought of. After a change to the renderer, or to its
  definition, run more of them, with another seed:

  ```sh
  SEED=20000 SCENES=2000 cargo test -p lens-gpu --test pictures random
  ```

- A picture that is magenta all over was never drawn. On a Mac the system then has stopped the
  GPU, together with the work of every other program, and wgpu does not hear of it. That has
  happened twice in many thousands of pictures, with 14 tests at once. The system's log tells
  when, and names the program:

  ```sh
  /usr/bin/log show --last 10m --style compact \
    --predicate 'process != "log" AND eventMessage CONTAINS "GPU Hang"'
  ```

  Run the test again. If the same scene does it a second time, the shader is at fault.

## Shaders

- WGSL lives in `.wgsl` files in `lens-gpu/src/shaders`.
- They use only what WebGL2 can do: no compute, no storage buffers, no 16-bit normalised
  textures, no filtering of floats, at most four bind groups.
- WGSL may assume that NaN and infinity never happen. Missing values are therefore a large
  finite number, never NaN.
- `naga` checks every shader in a test, and every struct is compared with its Rust twin.
- A volume's shader is one loop along the ray ([ADR 0012](adr/0012-one-loop-per-ray.md)). A loop
  inside it, or an array that is read at a variable place, costs more than all the rest, so there
  are few, such as the search for a coarser brick. A loop over channels begins with
  `for (var lane = 0u; lane < LANES; lane += 1u) {` on a line of its own; the program then has it
  written out.
- Every loop has a single way out. When one inside another had several, Mesa's driver for
  processors drew some of the rays black.
- Measure before and after: `cargo bench -p lens-gpu --bench frames`. Its times are multiples
  of the plainest renderer's, so they can be compared between machines and days.
- Drivers keep what they have compiled. To see what a new computer sees, change the text of
  the program, a comment is enough.

## Recipes

**A new colour map.** Add the table to `lens-core/src/color/tables.rs` with its source, whose it is
and its licence to `NOTICE.txt` beside it, and a variant to `ColorMap` in `mod.rs`. The compiler and
the tests then ask for the rest:
`ColorMap::ALL`, the examples in `lens-web-render/tests/protocol.rs`, to be written anew,
`ColorMapName` in `frontend/src/lens/engine/protocol.ts`, and what people call it in
`frontend/src/lens/model/colors.ts`. No shader changes: tables are data.

**A new volume mode.** Define it in `docs/picture.md`. Add it to `VolumeMode`, to
`lens-cpu/src/modes.rs` and to the scenes of `lens-testkit`. Decide in `lens-plan/src/scene.rs`
what the peak brightness of a brick means for it. Then write a shader with the functions that
`march.wgsl` names at its top, and add it to `lens-gpu/src/programs/source.rs`, to `Variant::all`
too. The random scenes and the benchmark need it as well.

**A new codec.** Add it to `lens-data/src/codec`, with a limit on the decoded size, a file
made by another program, and a broken file.

**A new file format.** The engine does not change: the server presents it as OME-Zarr (ADR 0006 and
0013). In `backend/controlplane/internal/httpapi`, add its name to `lensFormats` and say in
`lensFormatOf` which files have it (`lens_support.go`), and open it in `openFormat`
(`lens_file.go`). The name also belongs into the default of `ULTRA_CONTROL_LENS_ENGINE_FORMATS`, in
`internal/config/config.go`, `docker-compose.yml` and the example environments, and its facts into
section 3 of `docs/wire.md`. Whenever a file is presented in another way than before,
`lensPresentation` in `lens_store.go` has to grow. A volume whose samples lie in the file as they are
only needs a reader of its header, which `readLensVolume` in `lens_volume.go` then chooses.

**A new field in `View`.** Give it a default, so that views without it keep working. Decide
whether it changes the pass. If it does not, no picture is drawn again.
