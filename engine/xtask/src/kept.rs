//! Packages whose source we keep in `vendor/`, as crates.io has handed it out.
//!
//! One author can take away a package that few others use. The modules that we ship would stay,
//! but nobody could build them again. `docs/adr/0011-decoders.md` says how to go on with the copy.

use std::fs;

use anyhow::{Context as _, Result, ensure};
use sha2::{Digest as _, Sha256};

use crate::tools::hex;

const KEPT: &[&str] = &["blosc-decode"];

/// Whether the copies are those that Cargo builds with.
pub(crate) fn check() -> Result<()> {
    let lock = fs::read_to_string(crate::root().join("Cargo.lock"))?;
    for name in KEPT {
        let (version, checksum) =
            locked(&lock, name).with_context(|| format!("Cargo.lock has no {name}"))?;
        let copy = format!("vendor/{name}-{version}.crate");
        let archive = fs::read(crate::root().join(&copy)).with_context(|| {
            format!("no {copy}: Cargo has it in ~/.cargo/registry/cache, and the older one can go")
        })?;
        ensure!(hex(&Sha256::digest(&archive)) == checksum, "{copy} is not what Cargo.lock names");
    }
    Ok(())
}

/// The version of a package from crates.io, and the checksum of its archive.
fn locked<'a>(lock: &'a str, name: &str) -> Option<(&'a str, &'a str)> {
    let title = format!("\nname = \"{name}\"\n");
    let package = lock.split("[[package]]").find(|package| package.starts_with(&title))?;
    let value = |key: &str| {
        let (_, rest) = package.split_once(&format!("\n{key} = \""))?;
        rest.split_once('"').map(|(value, _)| value)
    };
    Some((value("version")?, value("checksum")?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_lock_file_says_which_archive_a_package_comes_from() {
        let lock = "[[package]]\nname = \"blosc\"\nversion = \"2.0.0\"\nchecksum = \"22\"\n\n\
                    [[package]]\nname = \"ours\"\nversion = \"0.1.0\"\ndependencies = [\n \"blosc\",\n]\n\n\
                    [[package]]\nname = \"blosc-decode\"\nversion = \"0.3.1\"\nchecksum = \"31\"\n";
        assert_eq!(locked(lock, "blosc-decode"), Some(("0.3.1", "31")));
        assert_eq!(locked(lock, "ours"), None, "it is from a folder");
        assert_eq!(locked(lock, "decode"), None);
    }
}
