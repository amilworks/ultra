//! Git must not ignore anything that belongs to the engine.
//!
//! The repository ignores folders called `data`, `runs` or `output` wherever they are. Source
//! code in one of them works for its author and is missing in the commit.

use std::{path::Path, process::Command};

use anyhow::{Result, ensure};

pub(crate) fn check() -> Result<()> {
    let ignored = ignored(&crate::root(), &[".", "../frontend/src/lens"])?;
    let lost = lost(&ignored);
    ensure!(lost.is_empty(), "git ignores {}: see .gitignore", lost.join(", "));
    Ok(())
}

/// What git ignores in some folders. Also what is committed already, because a fresh clone, such
/// as CI has, holds nothing else.
fn ignored(here: &Path, folders: &[&str]) -> Result<String> {
    crate::output(
        git(here)
            .args(["ls-files", "--cached", "--others", "--ignored", "--exclude-standard"])
            .args(["--directory", "--"])
            .args(folders),
    )
}

/// Git for the repository that has this folder, also in a hook, where git names its own.
fn git(here: &Path) -> Command {
    let mut git = Command::new("git");
    git.env_remove("GIT_DIR").env_remove("GIT_INDEX_FILE").arg("-C").arg(here);
    git
}

/// Leaves out what is built, and hidden files, which editors and the Finder leave behind.
fn lost(ignored: &str) -> Vec<&str> {
    let is_waste = |path: &str| {
        let name = path.trim_end_matches('/').rsplit('/').next().unwrap_or(path);
        path == "target/" || name.starts_with('.')
    };
    ignored.lines().filter(|path| !is_waste(path)).collect()
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;

    #[test]
    fn a_hidden_file_is_found_before_and_after_it_is_committed() {
        let here = crate::target().join(format!("ignored-{}", std::process::id()));
        fs::create_dir_all(here.join("data")).unwrap();
        fs::write(here.join(".gitignore"), "data/\n").unwrap();
        fs::write(here.join("data/reader.rs"), "").unwrap();
        crate::output(git(&here).args(["init", "--quiet"])).unwrap();
        assert_eq!(ignored(&here, &["."]).unwrap(), "data/\n");
        crate::output(git(&here).args(["add", "--force", "data/reader.rs"])).unwrap();
        assert_eq!(ignored(&here, &["."]).unwrap(), "data/reader.rs\n");
        fs::remove_dir_all(here).unwrap();
    }

    #[test]
    fn only_waste_may_be_ignored() {
        let ignored = "target/\ncrates/.DS_Store\ncrates/lens-gpu/src/target/\n";
        assert_eq!(lost(ignored), ["crates/lens-gpu/src/target/"]);
    }
}
