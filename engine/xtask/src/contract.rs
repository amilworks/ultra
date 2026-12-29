//! Keeps `docs/contract.md` true: the rules that tests cite and the tests that it names.

use std::{
    collections::BTreeSet,
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context as _, Result, ensure};

/// Fails if a test cites a rule the document does not have, or if the document names a test
/// that does not exist.
pub(crate) fn check() -> Result<()> {
    let document = fs::read_to_string(crate::root().join("docs/contract.md"))?;
    let mut sources = String::new();
    for file in rust_files(&crate::root().join("crates"))? {
        sources += &fs::read_to_string(file)?;
    }
    let unknown: Vec<_> = rules(&sources).difference(&rules(&document)).cloned().collect();
    ensure!(unknown.is_empty(), "docs/contract.md does not have the rules {unknown:?}");
    let missing: Vec<_> = tests(&document)
        .into_iter()
        .filter(|name| !sources.contains(&format!("fn {name}(")))
        .collect();
    ensure!(missing.is_empty(), "docs/contract.md names tests that do not exist: {missing:?}");
    Ok(())
}

fn rust_files(directory: &Path) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    let entries = fs::read_dir(directory).with_context(|| directory.display().to_string())?;
    for entry in entries {
        let path = entry?.path();
        if path.is_dir() {
            files.extend(rust_files(&path)?);
        } else if path.extension().is_some_and(|extension| extension == "rs") {
            files.push(path);
        }
    }
    Ok(files)
}

/// The rules a text cites: `C` and a number, as a word of its own.
fn rules(text: &str) -> BTreeSet<String> {
    words(text)
        .filter(|word| {
            word.strip_prefix('C').is_some_and(|digits| {
                (1..=2).contains(&digits.len()) && digits.bytes().all(|byte| byte.is_ascii_digit())
            })
        })
        .map(str::to_owned)
        .collect()
}

/// The tests a table names. Every name of a test has several words.
fn tests(document: &str) -> BTreeSet<&str> {
    document
        .lines()
        .filter(|line| line.starts_with("| C"))
        .filter_map(|line| line.trim_end_matches('|').rsplit('|').next())
        .flat_map(words)
        .filter(|word| word.contains('_'))
        .collect()
}

fn words(text: &str) -> impl Iterator<Item = &str> {
    text.split(|letter: char| !letter.is_ascii_alphanumeric() && letter != '_')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rules_are_words_of_their_own() {
        let found = rules("// Contract C8 and C41, not CT, C100, RC7, C or 0xC4.");
        assert_eq!(found, ["C41", "C8"].map(str::to_owned).into());
    }

    #[test]
    fn tests_are_named_in_the_last_column() {
        let found =
            tests("| C1 | a_rule | said | `one_thing`, `another_thing` |\n`not_in_a_table`");
        assert_eq!(found, ["another_thing", "one_thing"].into());
    }
}
