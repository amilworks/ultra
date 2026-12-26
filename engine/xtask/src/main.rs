//! Developer and CI commands. `cargo xtask` lists them.

#![expect(clippy::print_stdout, reason = "a command-line tool")]

mod check;
mod contract;
mod ignored;
mod kept;
mod layers;
mod notices;
mod shipped;
mod tools;
mod wasm;

use std::{
    ffi::OsString,
    path::{Path, PathBuf},
    process::Command,
};

use anyhow::{Context as _, Result, bail, ensure};

type Run = fn(&[String]) -> Result<()>;

const COMMANDS: &[(&str, &str, Run)] = &[
    ("check", "What CI checks without a browser. --no-tests leaves the tests out", check::run),
    ("check-layers", "Every crate uses only the crates it may use", |_| layers::check()),
    ("check-contract", "docs/contract.md and the tests agree", |_| contract::check()),
    ("build-wasm", "Build the browser modules into frontend/src/lens/engine/wasm", wasm::build),
    ("verify-wasm", "The committed modules are up to date and fit to be shipped", |_| {
        shipped::verify()
    }),
];

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let name = args.next();
    let rest: Vec<String> = args.collect();
    if let Some(program) = &name
        && Path::new(program).file_stem().is_some_and(|stem| stem == "rustc")
    {
        return wasm::compile(program, &rest);
    }
    match COMMANDS.iter().find(|(command, ..)| Some(*command) == name.as_deref()) {
        Some((.., run)) => run(&rest),
        None => {
            println!("Usage: cargo xtask <command>\n");
            for (command, purpose, _) in COMMANDS {
                println!("  {command:<16}{purpose}");
            }
            match name {
                Some(name) => bail!("there is no command {name:?}"),
                None => Ok(()),
            }
        }
    }
}

/// The directory of the workspace.
fn root() -> PathBuf {
    workspace(std::env::var_os("CARGO_MANIFEST_DIR"))
}

/// The directory of the workspace that has this package. Cargo says where the package is when it
/// runs it. The place that was compiled in belongs to another checkout if two of them share a
/// target folder.
fn workspace(package: Option<OsString>) -> PathBuf {
    let package = package.map_or(env!("CARGO_MANIFEST_DIR").into(), PathBuf::from);
    package.parent().unwrap_or(&package).to_owned()
}

/// Where Cargo puts what it builds.
fn target() -> PathBuf {
    std::env::var_os("CARGO_TARGET_DIR").map_or_else(|| root().join("target"), PathBuf::from)
}

/// A command as one would type it.
fn line(command: &Command) -> String {
    let words = std::iter::once(command.get_program()).chain(command.get_args());
    words.map(|word| word.to_string_lossy()).collect::<Vec<_>>().join(" ")
}

/// Runs a command in the workspace and fails if it fails.
fn run(command: &mut Command) -> Result<()> {
    let line = line(command);
    println!("$ {line}");
    let status = command.current_dir(root()).status().with_context(|| line.clone())?;
    ensure!(status.success(), "failed: {line}");
    Ok(())
}

/// Runs a command in the workspace without showing what it says. Returns what it has written,
/// or an error with everything it has said.
fn output(command: &mut Command) -> Result<String> {
    let line = line(command);
    let output = command.current_dir(root()).output().with_context(|| line.clone())?;
    let text = String::from_utf8_lossy(&output.stdout).into_owned();
    ensure!(output.status.success(), "$ {line}\n{text}{}", String::from_utf8_lossy(&output.stderr));
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_checkout_that_cargo_runs_in_counts_not_the_one_that_was_compiled() {
        assert_eq!(workspace(Some("/another/engine/xtask".into())), Path::new("/another/engine"));
    }
}
