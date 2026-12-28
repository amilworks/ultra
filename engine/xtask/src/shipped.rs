//! What the browser gets: modules that belong to the present sources, have not grown unnoticed
//! and tell nobody about the computer they were built on.

use std::{fs, io::Write as _, path::Path, process::Command};

use anyhow::{Context as _, Result, ensure};
use flate2::{Compression, write::GzEncoder};

use crate::wasm::{self, DESTINATION, MODULES, Module};

/// The most bytes that a module may have after `gzip -9`, which is about what is downloaded.
/// A larger one makes everybody wait longer. That can be right, but somebody has to decide it.
const LIMITS: &[(&str, usize)] = &[
    ("render_webgpu", 390_000),
    ("render_webgl", 1_200_000),
    ("data", 405_000),
    ("video", 98_000),
];

/// Where the files of people are, on any system, and where a compiler has the source of the
/// standard library.
const PRIVATE: &[&str] = &["/Users/", "/home/", "/root/", "\\Users\\", "/lib/rustlib/src/"];

/// Checks the committed modules. Nothing is built for that.
pub(crate) fn verify() -> Result<()> {
    let folder = crate::root().join(DESTINATION);
    let checks = [wasm::belongs(&folder), fit(&folder), one_interface_each()];
    let problems: Vec<_> =
        checks.into_iter().filter_map(Result::err).map(|problem| format!("{problem:#}")).collect();
    ensure!(problems.is_empty(), "{}", problems.join("\n"));
    Ok(())
}

/// Shows the sizes of the modules in a folder. Fails if one is too large, or names a folder of
/// the computer that has built it.
pub(crate) fn fit(folder: &Path) -> Result<()> {
    let places = wasm::places()?;
    let private: Vec<&str> =
        PRIVATE.iter().copied().chain(places.iter().map(|(path, _)| path.as_str())).collect();
    let mut problems = Vec::new();
    for (name, limit) in LIMITS {
        let file = folder.join(format!("{name}_bg.wasm"));
        let module = fs::read(&file).with_context(|| format!("cannot read {}", file.display()))?;
        problems.extend(problems_of(name, &module, *limit, &private)?);
    }
    ensure!(problems.is_empty(), "{}", problems.join("\n"));
    Ok(())
}

fn problems_of(name: &str, module: &[u8], limit: usize, private: &[&str]) -> Result<Vec<String>> {
    let small = compressed(module)?;
    println!("{name:<14}{:>9} bytes, {small:>7} after gzip, at most {limit:>7}", module.len());
    let size = (small > limit)
        .then(|| format!("{name} is too large: {small} bytes after gzip, not {limit}"));
    let place = named_in(module, private)
        .map(|place| format!("{name} names a folder of the computer it was built on: {place}"));
    Ok(size.into_iter().chain(place).collect())
}

fn compressed(bytes: &[u8]) -> Result<usize> {
    let mut encoder = GzEncoder::new(Vec::new(), Compression::best());
    encoder.write_all(bytes)?;
    Ok(encoder.finish()?.len())
}

/// The first of the places that occurs in a module.
fn named_in<'a>(module: &[u8], places: &[&'a str]) -> Option<&'a str> {
    let text = String::from_utf8_lossy(module);
    places.iter().copied().find(|place| text.contains(place))
}

/// Each renderer has one graphics interface. Cargo joins the features that crates ask for, so a
/// single crate that asks for WebGL2 would bring its translator of shaders into both.
fn one_interface_each() -> Result<()> {
    for Module { name, package, features } in MODULES {
        let tree = crate::output(
            Command::new("cargo")
                .args(["tree", "--locked", "--edges=normal", "--prefix=none"])
                .args(["--target=wasm32-unknown-unknown", "--package", package])
                .args(["--features", &features.join(",")]),
        )?;
        let has = speaks_webgl(&tree);
        ensure!(
            has == features.contains(&"webgl"),
            "{name} {} WebGL2: `cargo tree --target=wasm32-unknown-unknown -i glow` says why",
            if has { "must not contain" } else { "has lost" }
        );
    }
    Ok(())
}

/// Whether a list of crates has the one through which wgpu speaks WebGL2.
fn speaks_webgl(tree: &str) -> bool {
    tree.lines().any(|line| line.starts_with("glow v"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_module_has_a_limit() {
        let modules: Vec<_> = MODULES.iter().map(|module| module.name).collect();
        let limits: Vec<_> = LIMITS.iter().map(|(name, _)| *name).collect();
        assert_eq!(modules, limits);
    }

    #[test]
    fn a_module_that_is_too_large_or_tells_too_much_is_refused() {
        let problems = |module, limit| problems_of("data", module, limit, PRIVATE).unwrap();
        let small = compressed(b"\0asm").unwrap();
        assert_eq!(problems(b"\0asm", small), [""; 0]);
        assert!(problems(b"\0asm", small - 1)[0].contains("too large"));
        assert!(problems(b"\0asm/home/ada/", 1000)[0].contains("/home/"));
    }

    #[test]
    fn folders_of_a_computer_are_found_between_other_bytes() {
        let module = b"\0asm\xff\xfe/home/ada/.cargo/registry/src\0/rustc/20ddd017/library/core";
        assert_eq!(named_in(module, PRIVATE), Some("/home/"));
        assert_eq!(named_in(b"\0asm/rustc/20ddd017/library/core", PRIVATE), None);
    }

    #[test]
    fn a_crate_that_speaks_webgl_is_found_in_the_list() {
        assert!(speaks_webgl("lens-web-render v0.1.0 (/src)\nglow v0.18.0\nwgpu v31.0.1"));
        assert!(!speaks_webgl("lens-web-render v0.1.0 (/src)\nwgpu v31.0.1\nweb-sys v0.3.107"));
    }
}
