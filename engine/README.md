# Lens engine

Draws multidimensional scientific images in the browser: slices, slabs and volumes, from a
phone photo of a gel to a whole-slide scan that is larger than memory. Written in Rust, it
runs as WebAssembly and draws with WebGPU or WebGL2.

```sh
cargo test             # everything that needs no browser
cargo xtask            # lists the other commands
cargo xtask build-wasm # after a change: builds what the frontend loads
```

[rustup](https://rustup.rs) installs the right compiler by itself, from
`rust-toolchain.toml`. Working on the frontend does not need Rust: the built modules are
part of the repository.

- [ARCHITECTURE.md](ARCHITECTURE.md): how it is put together. Start here.
- [docs/picture.md](docs/picture.md): what a pixel shows.
- [docs/wire.md](docs/wire.md): what the server sends.
- [docs/working.md](docs/working.md): how to look at it in a browser, rules of the house, and
  recipes for common changes.
- [docs/adr/](docs/adr): why it is the way it is.
