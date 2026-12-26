//! Everything that is checked without a browser.

use std::process::Command;

use anyhow::{Result, bail, ensure};

use crate::{contract, ignored, kept, layers, shipped, wasm::MODULES};

/// A name, and what returns an error if something is wrong.
type Check = (&'static str, fn() -> Result<()>);

/// These build nothing.
const QUICK: &[Check] = &[
    ("format", || cargo(&["fmt", "--all", "--check"])),
    ("layers", layers::check),
    ("contract", contract::check),
    ("ignored files", ignored::check),
    ("kept sources", kept::check),
    ("modules", shipped::verify),
];
const LINTS: &[Check] = &[
    ("lints", || clippy(&["--all-targets"])),
    ("lints for browsers", || {
        MODULES.iter().try_for_each(|module| {
            let features = module.features.join(",");
            let target = "--target=wasm32-unknown-unknown";
            clippy(&[target, "--package", module.package, "--features", &features])
        })
    }),
    ("links in comments", links),
];
const TESTS: &[Check] = &[("tests", || cargo(&["test", "--locked", "--quiet", "--no-fail-fast"]))];

fn cargo(args: &[&str]) -> Result<()> {
    crate::output(Command::new("cargo").args(args)).map(drop)
}

/// Cargo lets only one command at a time write to a folder. The lints have one of their own, so
/// that they do not wait for the tests.
fn clippy(args: &[&str]) -> Result<()> {
    crate::output(
        Command::new("cargo")
            .args(["clippy", "--locked", "--quiet", "--target-dir"])
            .arg(crate::target().join("lints"))
            .args(args)
            .args(["--", "-D", "warnings"]),
    )
    .map(drop)
}

/// Comments name functions and types that may be gone.
fn links() -> Result<()> {
    crate::output(
        Command::new("cargo")
            .env("RUSTDOCFLAGS", "-D warnings")
            .args(["doc", "--locked", "--quiet", "--workspace", "--no-deps", "--target-dir"])
            .arg(crate::target().join("lints")),
    )
    .map(drop)
}

/// Runs the groups at the same time and says at the end what has failed.
pub(crate) fn run(args: &[String]) -> Result<()> {
    let groups: &[&[Check]] = match args {
        [] => &[QUICK, LINTS, TESTS],
        [flag] if flag == "--no-tests" => &[QUICK, LINTS],
        _ => bail!("the only option is --no-tests"),
    };
    let failed: Vec<_> = std::thread::scope(|scope| {
        let running: Vec<_> =
            groups.iter().map(|group| scope.spawn(|| failures_of(group))).collect();
        running
            .into_iter()
            .flat_map(|group| group.join().unwrap_or_else(|_| vec!["xtask itself"]))
            .collect()
    });
    ensure!(failed.is_empty(), "failed: {}", failed.join(", "));
    Ok(())
}

/// Runs checks one after the other, all of them, and returns the names of those that failed.
fn failures_of(checks: &[Check]) -> Vec<&'static str> {
    let mut failed = Vec::new();
    for (name, check) in checks {
        match check() {
            Ok(()) => println!("ok      {name}"),
            Err(error) => {
                println!("FAILED  {name}\n{error:#}\n");
                failed.push(*name);
            }
        }
    }
    failed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_failure_is_named_and_does_not_stop_the_others() {
        let checks: &[Check] =
            &[("first", || bail!("no")), ("second", || Ok(())), ("third", || bail!("no"))];
        assert_eq!(failures_of(checks), ["first", "third"]);
    }
}
