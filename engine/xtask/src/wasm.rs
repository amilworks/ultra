//! Builds the modules that the frontend loads.
//!
//! The results are committed (see `docs/adr/0009-generated-wasm-is-committed.md`). A
//! manifest next to them says which sources and tools they were made from, so that CI can
//! tell without a build whether somebody forgot to run this.
//!
//! The same sources have to give the same bytes, whoever builds them and in whichever folder.
//! Only then can CI build the modules again and compare them with the committed ones.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
    process::Command,
};

use anyhow::{Context as _, Result, anyhow, bail, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

use crate::{
    layers, notices, shipped,
    tools::{self, hex, utf8},
};

/// One file for the browser.
pub(crate) struct Module {
    /// Name of the files.
    pub(crate) name: &'static str,
    pub(crate) package: &'static str,
    pub(crate) features: &'static [&'static str],
}

pub(crate) const MODULES: &[Module] = &[
    Module { name: "render_webgpu", package: "lens-web-render", features: &["webgpu"] },
    Module { name: "render_webgl", package: "lens-web-render", features: &["webgl"] },
    Module { name: "data", package: "lens-web-data", features: &[] },
    Module { name: "video", package: "lens-web-video", features: &[] },
];
/// Where the frontend expects them, relative to the workspace.
pub(crate) const DESTINATION: &str = "../frontend/src/lens/engine/wasm";
const MANIFEST: &str = "manifest.json";

/// WebAssembly features that every supported browser has.
const FEATURES: &[&str] = &[
    "--enable-bulk-memory",
    "--enable-nontrapping-float-to-int",
    "--enable-sign-ext",
    "--enable-mutable-globals",
    "--enable-reference-types",
    "--enable-simd",
    "--enable-multivalue",
];

#[derive(Serialize, Deserialize)]
struct Manifest {
    /// SHA-256 over all files that can change the result.
    sources: String,
    tools: BTreeMap<String, String>,
    /// SHA-256 and size of each generated file.
    files: BTreeMap<String, File>,
}

#[derive(PartialEq, Serialize, Deserialize)]
struct File {
    sha256: String,
    bytes: u64,
}

impl Module {
    /// Writes the module and its bindings to a folder.
    fn build(&self, folder: &Path, flags: &str, bindgen: &Path, optimise: &Path) -> Result<()> {
        // Each set of features gets its own directory, so that one build does not throw
        // away the results of the other.
        let target = crate::target().join(self.name);
        crate::run(
            Command::new("cargo")
                .args(["build", "--locked", "--profile=web-release"])
                .args(["--target=wasm32-unknown-unknown", "--config", flags])
                .args(["--package", self.package, "--features", &self.features.join(",")])
                .arg("--target-dir")
                .arg(&target)
                // The main function hands these calls to `compile`.
                .env("RUSTC_WRAPPER", std::env::current_exe()?)
                // They would replace the flags of this workspace.
                .env_remove("RUSTFLAGS")
                .env_remove("CARGO_ENCODED_RUSTFLAGS"),
        )?;
        let library = format!("{}.wasm", self.package.replace('-', "_"));
        crate::run(
            // The host says where the module is.
            Command::new(bindgen)
                .args(["--target=web", "--omit-default-module-path", "--out-name", self.name])
                .arg("--out-dir")
                .arg(folder)
                .arg(target.join("wasm32-unknown-unknown/web-release").join(library)),
        )?;
        let wasm = folder.join(format!("{}_bg.wasm", self.name));
        crate::run(
            // Keeps what the compiler has unrolled for speed, and shrinks the rest.
            Command::new(optimise).arg("-Os").args(FEATURES).arg(&wasm).arg("-o").arg(&wasm),
        )
    }
}

/// Runs the compiler for Cargo while it builds a module.
///
/// Cargo mixes the name of the platform it runs on into the names of macro crates, and of
/// everything that uses one. These names decide the order of the functions in a module. So
/// that a Mac and CI get the same modules, every platform has the same name here.
pub(crate) fn compile(compiler: &str, args: &[String]) -> Result<()> {
    if args == ["-vV"] {
        for line in crate::output(Command::new(compiler).args(args))?.lines() {
            println!("{}", if line.starts_with("host: ") { "host: any" } else { line });
        }
        return Ok(());
    }
    let status = Command::new(compiler).args(args).status().context(compiler.to_owned())?;
    ensure!(status.success(), "the compiler has failed");
    Ok(())
}

/// Folders of this computer whose names would get into the modules, and what the compiler
/// writes instead. They would tell strangers a user name, and make every computer's build
/// different.
pub(crate) fn places() -> Result<[(String, String); 3]> {
    let home = match std::env::var_os("CARGO_HOME") {
        Some(home) => PathBuf::from(home),
        None => std::env::home_dir().context("no home directory")?.join(".cargo"),
    };
    let toolchain = crate::output(Command::new("rustc").arg("--print=sysroot"))?;
    let version = crate::output(Command::new("rustc").arg("-vV"))?;
    let commit = version.lines().find_map(|line| line.strip_prefix("commit-hash: "));
    Ok([
        (utf8(&home)?.to_owned(), "cargo".to_owned()),
        (utf8(&crate::root())?.to_owned(), "engine".to_owned()),
        // The standard library, for those who have installed its source. The others get this
        // name anyway.
        (
            format!("{}/lib/rustlib/src/rust", toolchain.trim()),
            format!("/rustc/{}", commit.context("a compiler without a commit hash")?),
        ),
    ])
}

/// `--to <folder>` puts the modules somewhere else, to try them without changing the frontend.
pub(crate) fn build(args: &[String]) -> Result<()> {
    let destination = match args {
        [] => crate::root().join(DESTINATION),
        [flag, folder] if flag == "--to" => PathBuf::from(folder),
        _ => bail!("the only option is --to <folder>"),
    };
    // Named after this process, so that two builds at once cannot mix their files.
    let staging = crate::target().join(format!("wasm-staging-{}", std::process::id()));
    fs::create_dir_all(&staging)?;
    let result = build_all(&staging).and_then(|()| replace(&destination, &staging));
    fs::remove_dir_all(&staging)?;
    result?;
    shipped::fit(&destination)
}

fn build_all(folder: &Path) -> Result<()> {
    let sources = source_hash()?;
    let rust = toolchain()?;
    let (bindgen, bindgen_version) = tools::wasm_bindgen()?;
    let (optimise, optimise_version) = tools::wasm_opt()?;
    let flags =
        places()?.map(|(place, name)| format!("--remap-path-prefix={place}={name}")).to_vec();
    let flags = format!("target.wasm32-unknown-unknown.rustflags={flags:?}");
    std::thread::scope(|scope| -> Result<()> {
        let builds: Vec<_> = MODULES
            .iter()
            .map(|module| scope.spawn(|| module.build(folder, &flags, &bindgen, &optimise)))
            .collect();
        for build in builds {
            build.join().map_err(|_| anyhow!("a build has crashed"))??;
        }
        Ok(())
    })?;
    fs::write(folder.join(notices::FILE), notices::text(folder, &rust)?)?;
    ensure!(sources == source_hash()?, "the engine has changed during the build: run it again");
    let manifest = Manifest {
        sources,
        tools: [
            ("rust".to_owned(), rust),
            ("wasm-bindgen".to_owned(), bindgen_version.to_owned()),
            ("binaryen".to_owned(), optimise_version.to_owned()),
        ]
        .into(),
        files: describe(folder)?,
    };
    fs::write(folder.join(MANIFEST), serde_json::to_string_pretty(&manifest)? + "\n")?;
    Ok(())
}

/// Puts new modules in the place of old ones. Nothing else in the folder is touched.
fn replace(destination: &Path, new: &Path) -> Result<()> {
    // A merge can leave a manifest that is two at once. It gets a new one like the rest.
    if let Ok(manifest) = manifest_of(destination) {
        for old in manifest.files.keys() {
            let old = destination.join(old);
            if old.exists() {
                fs::remove_file(old)?;
            }
        }
    }
    fs::create_dir_all(destination)?;
    for path in files_in(new)? {
        let name = path.file_name().context("odd file name")?;
        fs::copy(&path, destination.join(name))?;
    }
    Ok(())
}

fn manifest_of(folder: &Path) -> Result<Manifest> {
    let file = folder.join(MANIFEST);
    let text = fs::read_to_string(&file).with_context(|| format!("no {}", file.display()))?;
    serde_json::from_str(&text)
        .with_context(|| format!("{}: run `cargo xtask build-wasm`", file.display()))
}

/// Compares the files in a folder with their manifest, and the manifest with the sources.
pub(crate) fn belongs(folder: &Path) -> Result<()> {
    let manifest = manifest_of(folder)?;
    let files = describe(folder)?;
    let names: BTreeSet<_> = files.keys().chain(manifest.files.keys()).collect();
    let changed: Vec<_> =
        names.into_iter().filter(|name| files.get(*name) != manifest.files.get(*name)).collect();
    ensure!(changed.is_empty(), "changed by hand: {changed:?}. Run `cargo xtask build-wasm`");
    ensure!(
        manifest.sources == source_hash()?,
        "the engine has changed: run `cargo xtask build-wasm` and commit the result"
    );
    Ok(())
}

fn describe(folder: &Path) -> Result<BTreeMap<String, File>> {
    let mut files = BTreeMap::new();
    for path in files_in(folder)? {
        let name = utf8(path.strip_prefix(folder)?)?.to_owned();
        let content = fs::read(&path)?;
        let file = File { sha256: hex(&Sha256::digest(&content)), bytes: content.len() as u64 };
        files.insert(name, file);
    }
    files.remove(MANIFEST);
    Ok(files)
}

/// A hash over everything that decides what is in the modules: the crates that may be part of
/// them, the lock file, the build settings, and the parts of this program that build them.
fn source_hash() -> Result<String> {
    let root = crate::root();
    let mut paths = [
        "Cargo.toml",
        "Cargo.lock",
        "rust-toolchain.toml",
        ".cargo/config.toml",
        "xtask/src/notices.rs",
        "xtask/src/tools.rs",
        "xtask/src/wasm.rs",
    ]
    .map(|name| root.join(name))
    .to_vec();
    let crates: BTreeSet<_> =
        MODULES.iter().flat_map(|module| layers::parts(module.package)).collect();
    for name in crates {
        let directory = root.join("crates").join(name);
        paths.push(directory.join("Cargo.toml"));
        paths.extend(files_in(&directory.join("src"))?);
    }
    paths.sort();
    let mut hash = Sha256::new();
    for path in paths {
        let name = utf8(path.strip_prefix(&root)?)?.replace('\\', "/");
        let content = fs::read(&path).with_context(|| format!("cannot read {}", path.display()))?;
        // Git may check text out with other line ends.
        let content = String::from_utf8_lossy(&content).replace("\r\n", "\n");
        let Some(content) = without_tests(&name, &content) else { continue };
        hash.update(name.as_bytes());
        hash.update([0]);
        hash.update(content.as_bytes());
        hash.update([0]);
    }
    Ok(hex(&hash.finalize()))
}

/// What the modules are made of. Tests do not get into them, so nobody has to build again after
/// changing one: some have files of their own, others are at the end of a file.
fn without_tests<'a>(name: &str, content: &'a str) -> Option<&'a str> {
    let has_only_tests = name.split('/').any(|part| part == "tests" || part == "tests.rs");
    content.split("\n#[cfg(test)]\nmod tests {").next().filter(|_| !has_only_tests)
}

/// The version of Rust that `rust-toolchain.toml` asks for. Fails if the compiler is another one:
/// only rustup reads that file, and another compiler makes other modules.
fn toolchain() -> Result<String> {
    let text = fs::read_to_string(crate::root().join("rust-toolchain.toml"))?;
    let line = text.lines().find_map(|line| line.strip_prefix("channel = "));
    let wanted = line.context("no channel in rust-toolchain.toml")?.trim_matches('"');
    expect_version(&crate::output(Command::new("rustc").arg("--version"))?, wanted)?;
    Ok(wanted.to_owned())
}

fn expect_version(compiler: &str, wanted: &str) -> Result<()> {
    ensure!(
        compiler.split(' ').nth(1) == Some(wanted),
        "this is {}, but rust-toolchain.toml asks for {wanted}",
        compiler.trim()
    );
    Ok(())
}

/// All files below a folder, in order. Hidden ones are not ours: editors and the Finder leave
/// them behind.
pub(crate) fn files_in(folder: &Path) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for entry in fs::read_dir(folder).with_context(|| format!("no {}", folder.display()))? {
        let entry = entry?;
        if entry.file_name().to_string_lossy().starts_with('.') {
            continue;
        }
        if entry.path().is_dir() {
            files.extend(files_in(&entry.path())?);
        } else {
            files.push(entry.path());
        }
    }
    files.sort();
    Ok(files)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn another_compiler_is_refused() {
        let compiler = "rustc 1.100.1 (20ddd0171 2026-11-25)\n";
        assert!(expect_version(compiler, "1.100.1").is_ok());
        assert!(expect_version(compiler, "1.100.2").is_err());
    }

    #[test]
    fn a_changed_test_needs_no_new_modules() {
        let tests = "\n#[cfg(test)]\nmod tests {\n    use super::*;\n}\n";
        let file = format!("pub fn one() {{}}\n{tests}");
        assert_eq!(without_tests("crates/a/src/tone.rs", &file), Some("pub fn one() {}\n"));
        assert_eq!(without_tests("Cargo.lock", "version = 4\n"), Some("version = 4\n"));
        for name in ["crates/a/src/reader/tests.rs", "crates/a/src/reader/tests/looks.rs"] {
            assert_eq!(without_tests(name, "use super::*;\n"), None);
        }
    }

    #[test]
    fn new_modules_replace_what_a_merge_has_left() {
        let here = crate::target().join(format!("merged-{}", std::process::id()));
        let new = here.join("new");
        fs::create_dir_all(&new).unwrap();
        fs::write(here.join(MANIFEST), "<<<<<<< HEAD\n").unwrap();
        fs::write(new.join(MANIFEST), "{}").unwrap();
        replace(&here, &new).unwrap();
        assert_eq!(fs::read(here.join(MANIFEST)).unwrap(), b"{}");
        fs::remove_dir_all(here).unwrap();
    }
}
