//! Programs that Cargo does not manage. They are downloaded once, by exact version and
//! checksum, into `target/tools`.

use std::{
    fmt::Write as _,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

use anyhow::{Context as _, Result, bail};
use sha2::{Digest as _, Sha256};

/// A program inside a release archive.
struct Tool {
    name: &'static str,
    version: &'static str,
    /// Path of the program in the archive.
    program: &'static str,
    /// Platform, download and SHA-256 of the archive.
    archives: &'static [(&'static str, &'static str, &'static str)],
}

/// Must be the version of the `wasm-bindgen` crate in `Cargo.toml`.
const WASM_BINDGEN: Tool = Tool {
    name: "wasm-bindgen",
    version: "0.2.130",
    program: "wasm-bindgen",
    archives: &[
        (
            "macos-aarch64",
            "https://github.com/wasm-bindgen/wasm-bindgen/releases/download/0.2.130/wasm-bindgen-0.2.130-aarch64-apple-darwin.tar.gz",
            "b90ddb9357f584b1af897d58ad77e4cce2b48fc17e2a967bc249a87f72809444",
        ),
        (
            "macos-x86_64",
            "https://github.com/wasm-bindgen/wasm-bindgen/releases/download/0.2.130/wasm-bindgen-0.2.130-x86_64-apple-darwin.tar.gz",
            "eb209c115b7cb95832423c1aa3f4d06d6c53f63ef74fc4b6fb79ef0b2eea5f10",
        ),
        (
            "linux-aarch64",
            "https://github.com/wasm-bindgen/wasm-bindgen/releases/download/0.2.130/wasm-bindgen-0.2.130-aarch64-unknown-linux-musl.tar.gz",
            "99ffc93ce80081b91632e2b539b782821a8f3439ab0fddc645287462b2f55d3d",
        ),
        (
            "linux-x86_64",
            "https://github.com/wasm-bindgen/wasm-bindgen/releases/download/0.2.130/wasm-bindgen-0.2.130-x86_64-unknown-linux-musl.tar.gz",
            "9687f3bb551b9f66f37ed32a40d7913a00f7962db653054e56857bc306c3227f",
        ),
    ],
};

const WASM_OPT: Tool = Tool {
    name: "binaryen",
    version: "134.a",
    program: "bin/wasm-opt",
    archives: &[
        (
            "macos-aarch64",
            "https://github.com/WebAssembly/binaryen/releases/download/version_134.a/binaryen-version_134.a-arm64-macos.tar.gz",
            "59b85a599916ea2956cf2cd83d7daf26911b3aa695c2102bb1daf39b818d732c",
        ),
        (
            "macos-x86_64",
            "https://github.com/WebAssembly/binaryen/releases/download/version_134.a/binaryen-version_134.a-x86_64-macos.tar.gz",
            "d79456af91d338282f04bce729445c84da569442b91fb1f0eab2c94175ed99ac",
        ),
        (
            "linux-aarch64",
            "https://github.com/WebAssembly/binaryen/releases/download/version_134.a/binaryen-version_134.a-aarch64-linux.tar.gz",
            "9dee1c7735f4aaff2a18bd62b6087147f49dff66e709de436ffa7560a208c4df",
        ),
        (
            "linux-x86_64",
            "https://github.com/WebAssembly/binaryen/releases/download/version_134.a/binaryen-version_134.a-x86_64-linux.tar.gz",
            "1d36402f83ccef82f7d53ed5cc4a1f55b73b4e9e141e469397cdcdc33d46f6dd",
        ),
    ],
};

/// The `wasm-bindgen` program and its version.
pub(crate) fn wasm_bindgen() -> Result<(PathBuf, &'static str)> {
    let manifest = fs::read_to_string(crate::root().join("Cargo.toml"))?;
    if !manifest.contains(&format!("wasm-bindgen = \"={}\"", WASM_BINDGEN.version)) {
        bail!("Cargo.toml and xtask/src/tools.rs name different versions of wasm-bindgen");
    }
    Ok((WASM_BINDGEN.provide()?, WASM_BINDGEN.version))
}

/// The `wasm-opt` program and its version.
pub(crate) fn wasm_opt() -> Result<(PathBuf, &'static str)> {
    Ok((WASM_OPT.provide()?, WASM_OPT.version))
}

impl Tool {
    fn provide(&self) -> Result<PathBuf> {
        let home = crate::root().join("target/tools");
        let place = home.join(format!("{}-{}", self.name, self.version));
        let archive = home.join(format!("{}-{}.tar.gz", self.name, self.version));
        let program = place.join(self.program);
        // The archive is removed when all of it is unpacked. Until then the program may be cut
        // off, because the disk was full or somebody pressed Ctrl-C.
        if program.is_file() && !archive.exists() {
            return Ok(program);
        }
        let platform = format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH);
        let Some((_, url, checksum)) = self.archives.iter().find(|(p, ..)| *p == platform) else {
            bail!("no {} for {platform}; add it to xtask/src/tools.rs", self.name);
        };
        fs::create_dir_all(&place)?;
        let archive_path = utf8(&archive)?;
        crate::run(Command::new("curl").args(["-fsSL", "--retry", "3", "-o", archive_path, url]))?;
        let found = hex(&Sha256::digest(fs::read(&archive)?));
        if found != *checksum {
            bail!("{url} has the checksum {found}, expected {checksum}");
        }
        // The archives hold one directory with everything in it.
        crate::run(Command::new("tar").args([
            "-xzf",
            archive_path,
            "-C",
            utf8(&place)?,
            "--strip-components=1",
        ]))?;
        fs::remove_file(&archive)?;
        if !program.is_file() {
            bail!("{url} does not contain {}", self.program);
        }
        Ok(program)
    }
}

pub(crate) fn utf8(path: &Path) -> Result<&str> {
    path.to_str().with_context(|| format!("{} is not UTF-8", path.display()))
}

/// Lower-case hexadecimal digits.
pub(crate) fn hex(bytes: &[u8]) -> String {
    bytes.iter().fold(String::new(), |mut text, byte| {
        let _ = write!(text, "{byte:02x}");
        text
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_program_is_used_only_after_all_of_its_archive_is_unpacked() {
        let version = std::process::id().to_string().leak();
        // There is nothing to download for any platform.
        let tool = Tool { name: "test", version, program: "program", archives: &[] };
        let place = crate::root().join(format!("target/tools/test-{version}"));
        let archive = place.with_extension("tar.gz");
        fs::create_dir_all(&place).unwrap();
        fs::write(place.join("program"), "").unwrap();
        fs::write(&archive, "").unwrap();
        assert!(tool.provide().is_err());
        fs::remove_file(archive).unwrap();
        assert!(tool.provide().is_ok());
        fs::remove_dir_all(place).unwrap();
    }
}
