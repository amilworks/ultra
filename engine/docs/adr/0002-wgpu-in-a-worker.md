# 2. wgpu in a worker, WebGPU first, WebGL2 as a second build

Accepted, 2026-12-22

## Context

The renderer has to be fast on workstations, laptops and phones, and it must not stall the
interface. In December 2026 WebGPU covers current Chrome, Edge, Safari and Firefox on most
systems. The rest, and machines whose GPU is blocked, have WebGL2.

## Decision

- Drawing goes through **wgpu**. It speaks WebGPU, WebGL2, and Metal, Vulkan and DirectX 12
  natively, with one set of shaders.
- The renderer runs in a **dedicated worker** that owns an `OffscreenCanvas`.
- We ship **two WebAssembly files**: one for WebGPU (270 KB after Brotli) and one for WebGL2
  (850 KB), which brings wgpu's own translator of shaders. A browser downloads the one it needs.
- Shaders use only what both backends have: no compute, no 16-bit normalised textures, no
  filterable floats, at most four bind groups.
- **No shared memory.** `SharedArrayBuffer` needs headers that would break embedded content
  and sign-in on the rest of the site. Workers pass ownership of buffers instead, which
  costs no copy.

## Consequences

- A long frame never delays a click or a keystroke.
- A canvas can be handed to a worker once. A restart needs a new canvas element.
- Native tests cover the shaders that browsers run.
- Browsers more and more often refuse to draw in software. A machine without a usable GPU
  then has neither interface, and the previous viewer opens the file. Where WebGL2 exists in
  software, slices are fine, and volumes become coarse while they turn.
- A crash of the module, a lost GPU, one without memory, one that reports an error and one that
  draws nothing any more without saying so end the same way: the host starts a new worker with a
  new canvas and sends it the last view. After running out of memory or an error, or if it
  happens twice within five minutes, the engine uses half as much. A GPU that is lost twice in the
  middle of a picture is not asked again: after three crashes of its GPU process Chromium has no
  graphics for any page until somebody starts it again.

## Alternatives

*WebGPU only* leaves out managed desktops and older phones. *Raw WebGL2* is one backend
less but cannot be tested without a browser, and has no future. *three.js* is what we have:
it owns the frame loop and textures, and exact 16-bit data does not fit its materials.
