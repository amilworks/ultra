//! Whose work is in the modules, and the licences that go along with it.
//!
//! Nearly every licence asks that its text and the names of the owners stay with each copy, and
//! everybody who opens Ultra gets one. The notices are written together with the modules, so
//! whatever finds old modules finds old notices, too. The page puts them behind those of its own
//! packages (`frontend/scripts/licenses.mjs`).

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write as _,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

use anyhow::{Context as _, Result};
use serde::Deserialize;

use crate::wasm::{MODULES, Module, files_in};

/// The name of the file beside the modules. People see it, therefore it is American.
pub(crate) const FILE: &str = "licenses.txt";

/// How the names of files begin in which a package says whose it is and what may be done with it.
const NAMES: &[&str] =
    &["license", "licence", "copying", "copyright", "notice", "unlicense", "attribution"];

const INTRODUCTION: &str = "\
THE WEBASSEMBLY MODULES OF LENS

Four modules, written in Rust, draw images, volumes and videos in Ultra. The packages below
and Rust's standard library are in them. Packages that write code for others while a module is built
are listed, too. The source of a package is at https://crates.io/crates/<name>/<version>.

";

/// What Cargo knows about a package.
#[derive(Deserialize)]
struct Package {
    id: String,
    name: String,
    version: String,
    license: Option<String>,
    authors: Vec<String>,
    repository: Option<String>,
    manifest_path: PathBuf,
}

#[derive(Deserialize)]
struct Metadata {
    packages: Vec<Package>,
    /// The packages of ours, by their `id`.
    workspace_members: BTreeSet<String>,
}

/// Packages with their licence, and every text with those that have it.
#[derive(Default)]
struct Notices {
    packages: BTreeMap<String, String>,
    /// By the words alone: many texts differ in nothing but their line breaks.
    texts: BTreeMap<String, (BTreeSet<String>, String)>,
}

impl Notices {
    fn add(&mut self, owner: &str, text: &str) {
        let text = tidy(text);
        let words = text.split_whitespace().collect::<Vec<_>>().join(" ");
        self.texts.entry(words).or_insert((BTreeSet::new(), text)).0.insert(owner.to_owned());
    }

    /// The whole file: all packages, then each text once with the packages that it is for.
    fn write(&self) -> String {
        let mut file = INTRODUCTION.to_owned();
        for (package, licence) in &self.packages {
            let _ = writeln!(file, "{package}: {licence}");
        }
        let mut texts: Vec<_> = self.texts.values().collect();
        texts.sort();
        let rule = "-".repeat(80);
        for (owners, text) in texts {
            let owners: Vec<_> = owners.iter().map(String::as_str).collect();
            let _ = write!(file, "\n{rule}\n{}\n{rule}\n\n{text}", owners.join(", "));
        }
        file
    }
}

/// The notices of everything that is in the modules of a folder.
pub(crate) fn text(folder: &Path, rust: &str) -> Result<String> {
    let toolchain = crate::output(Command::new("rustc").arg("--print=sysroot"))?;
    let documents = Path::new(toolchain.trim()).join("share/doc/rust");
    let Metadata { packages, workspace_members: ours } = metadata()?;
    let known: BTreeMap<_, _> = packages
        .into_iter()
        .map(|package| (format!("{} {}", package.name, package.version), package))
        .collect();
    let mut named = named_in(folder)?;
    let mut notices = Notices::default();
    for name in contents()? {
        let package = known.get(&name).with_context(|| format!("Cargo does not know {name}"))?;
        named.remove(&name);
        if ours.contains(&package.id) {
            for text in own_notices(package)? {
                notices.add("Lens", &text);
            }
            continue;
        }
        let licence =
            package.license.as_deref().with_context(|| format!("{name} has no licence"))?;
        for text in texts_of(package, licence, &documents)? {
            notices.add(&name, &text);
        }
        notices.packages.insert(name, licence.to_owned());
    }
    // What is left is from the standard library.
    let library = read(&documents.join("COPYRIGHT-library.html"))?;
    let (own, others) = library
        .split_once("<h2 id=\"out-of-tree-dependencies\">")
        .context("Rust writes its notices in another way now")?;
    notices.add(&format!("Rust's standard library {rust}"), &own_part(own, &documents)?);
    for name in named {
        let (licence, texts) = section(others, &name)
            .with_context(|| format!("nobody knows whose {name} is: Rust does not name it"))?;
        for text in texts {
            notices.add(&name, &text);
        }
        notices.packages.insert(name, format!("{licence} (in the standard library)"));
    }
    Ok(notices.write())
}

/// The names and versions of all packages in the modules, also of ours.
fn contents() -> Result<BTreeSet<String>> {
    let mut names = BTreeSet::new();
    for Module { package, features, .. } in MODULES {
        let tree = crate::output(
            Command::new("cargo")
                .args(["tree", "--locked", "--edges=normal", "--prefix=none"])
                .args(["--target=wasm32-unknown-unknown", "--package", package])
                .args(["--features", &features.join(",")]),
        )?;
        names.extend(tree.lines().filter_map(package_of));
    }
    Ok(names)
}

/// `arrayvec v0.7.9 (*)` is `arrayvec 0.7.9`.
fn package_of(line: &str) -> Option<String> {
    let mut words = line.split(' ');
    Some(format!("{} {}", words.next()?, words.next()?.strip_prefix('v')?))
}

fn metadata() -> Result<Metadata> {
    let metadata = crate::output(Command::new("cargo").args([
        "metadata",
        "--format-version=1",
        "--locked",
        "--all-features",
        "--filter-platform=wasm32-unknown-unknown",
    ]))?;
    Ok(serde_json::from_str(&metadata)?)
}

/// The packages that the modules of a folder name: where a package can stop with an error, the
/// module has the place in its source. This finds what Cargo does not tell, which is what the
/// standard library is made of.
fn named_in(folder: &Path) -> Result<BTreeSet<String>> {
    let mut names = BTreeSet::new();
    for Module { name, .. } in MODULES {
        let module = fs::read(folder.join(format!("{name}_bg.wasm")))?;
        names.extend(packages_in(&String::from_utf8_lossy(&module)));
    }
    Ok(names)
}

/// `cargo/registry/src/<server>/arrayvec-0.7.9/src/lib.rs` is `arrayvec 0.7.9`. In the standard
/// library there is no `src/` before the server.
fn packages_in(module: &str) -> impl Iterator<Item = String> {
    module.split("cargo/registry/").skip(1).filter_map(|place| {
        let place = place.strip_prefix("src/").unwrap_or(place);
        let (name, version) = place.split('/').nth(1)?.rsplit_once('-')?;
        version
            .starts_with(|first: char| first.is_ascii_digit())
            .then(|| format!("{name} {version}"))
    })
}

fn is_notice(file: &Path) -> bool {
    let name = file.file_name().unwrap_or_default().to_string_lossy().to_lowercase();
    NAMES.iter().any(|start| name.starts_with(start))
}

/// What a crate of ours says about the work of others in it.
fn own_notices(package: &Package) -> Result<Vec<String>> {
    let folder = package.manifest_path.with_file_name("src");
    files_in(&folder)?.iter().filter(|file| is_notice(file)).map(|file| read(file)).collect()
}

/// The licences and notices in the folder of a package.
fn texts_of(package: &Package, licence: &str, documents: &Path) -> Result<Vec<String>> {
    let folder = package.manifest_path.parent().context("a manifest without a folder")?;
    let mut files = Vec::new();
    for entry in fs::read_dir(folder)? {
        files.push(entry?.path());
    }
    files.retain(|file| file.is_file() && is_notice(file));
    files.sort();
    if files.is_empty() {
        return Ok(vec![without_a_file(package, licence, documents)?]);
    }
    files.iter().map(|file| read(file)).collect()
}

fn read(path: &Path) -> Result<String> {
    fs::read_to_string(path).with_context(|| format!("cannot read {}", path.display()))
}

/// What stands in for the file that a package has forgotten: who has written it, and the usual
/// text of each licence that it offers.
fn without_a_file(package: &Package, licence: &str, documents: &Path) -> Result<String> {
    let Package { name, version, authors, repository, .. } = package;
    let mut text = format!(
        "{name} {version} comes without a license file. It is by {} ({})\n\
         and says that its license is {licence}.\n",
        authors.join(", "),
        repository.as_deref().unwrap_or("without an address"),
    );
    for word in licence.split([' ', '/', '(', ')']) {
        if !matches!(word, "" | "AND" | "OR") {
            let usual =
                usual(word, documents).with_context(|| format!("{name} has no licence file"))?;
            let _ = write!(text, "\n{usual}");
        }
    }
    Ok(text)
}

/// The usual text of a licence. Rust has some for its own needs.
fn usual(licence: &str, documents: &Path) -> Result<String> {
    read(&documents.join(format!("licenses/{licence}.txt")))
}

/// What Rust says about the standard library itself, with the licences that it names.
fn own_part(html: &str, documents: &Path) -> Result<String> {
    let start = html.find("<h2 id=\"short-version\">").context("another document")?;
    let mut text = plain(&html[start..]);
    for licence in ["Apache-2.0", "LLVM-exception", "MIT", "Unicode-3.0"] {
        let _ = write!(text, "\n\n{}", usual(licence, documents)?);
    }
    Ok(text)
}

/// The licence and the texts of a package in the notices of the standard library. Its version
/// there can be another one, for Rust lists what its other platforms need as well.
fn section(document: &str, package: &str) -> Option<(String, Vec<String>)> {
    let (name, _) = package.split_once(' ')?;
    let newest = document.rsplit("<h3>").find(|entry| {
        let title = entry.split_once("</h3>").map_or("", |(title, _)| title);
        let version = title.trim_start_matches(['📦', ' ']).strip_prefix(name);
        version
            .and_then(|rest| rest.strip_prefix('-'))
            .is_some_and(|version| version.starts_with(|first: char| first.is_ascii_digit()))
    })?;
    let licence = between(newest, "<b>License:</b>", "</p>").next()?;
    let texts: Vec<_> = between(newest, "<pre>", "</pre>").map(plain).collect();
    (!texts.is_empty()).then(|| (plain(licence).trim().to_owned(), texts))
}

fn between<'a>(text: &'a str, start: &'a str, end: &'a str) -> impl Iterator<Item = &'a str> {
    text.split(start).skip(1).filter_map(move |rest| Some(rest.split_once(end)?.0))
}

/// What somebody sees of a page: its words without the tags.
fn plain(html: &str) -> String {
    let mut text = String::new();
    for piece in html.split('<') {
        text.push_str(piece.split_once('>').map_or(piece, |(_, rest)| rest));
    }
    let signs = [("&#60;", "<"), ("&#62;", ">"), ("&#34;", "\""), ("&#39;", "'"), ("&#38;", "&")];
    signs.iter().fold(text, |text, (code, sign)| text.replace(code, sign))
}

/// The same words with plain line ends, nothing at the ends of lines, and at most one empty line
/// at a time.
fn tidy(text: &str) -> String {
    let mut tidy = String::new();
    for line in text.trim_start_matches('\u{feff}').lines().map(str::trim_end) {
        if !line.is_empty() || !(tidy.is_empty() || tidy.ends_with("\n\n")) {
            tidy.push_str(line);
            tidy.push('\n');
        }
    }
    tidy.truncate(tidy.trim_end().len());
    tidy.push('\n');
    tidy
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_text_that_several_packages_have_is_there_once() {
        let mut notices = Notices::default();
        notices.add("one 1.0.0", "Copyright (c) Ada\n\nDo what\nyou want.\n");
        notices.add("two 2.0.0", "\u{feff}Copyright (c) Ada\r\n\r\nDo what you want.  ");
        notices.add("two 2.0.0", "Copyright (c) Grace\n");
        let file = notices.write();
        assert_eq!(file.matches("Copyright (c) Ada").count(), 1);
        assert!(file.contains("\none 1.0.0, two 2.0.0\n"));
        assert!(!file.contains(['\r', '\u{feff}']));
    }

    #[test]
    fn a_module_names_the_packages_in_it() {
        let module = "\0cargo/registry/src/index.crates.io-1949/bit-set-0.11.1/src/lib.rs\
                      /cargo/registry/25cdd57f/dlmalloc-0.2.14/src/dlmalloc.rs\
                      /rustc/20ddd017/library/core/src/str/mod.rs";
        assert_eq!(packages_in(module).collect::<Vec<_>>(), ["bit-set 0.11.1", "dlmalloc 0.2.14"]);
    }

    #[test]
    fn the_notices_of_the_standard_library_are_found_by_the_name_of_a_package() {
        let document = "<h3>📦 cfg-if-1.0.4</h3><p><b>License:</b> MIT</p><pre>\nno\n</pre>\
                        <h3>📦 cfg-1.0.0</h3><p><b>License:</b> MIT/Apache-2.0</p>\
                        <pre>\n&#34;Ada&#34;\n</pre><h3>📦 no-files-1.0.0</h3>";
        let (licence, texts) = section(document, "cfg 1.0.1").unwrap();
        assert_eq!((licence.as_str(), texts), ("MIT/Apache-2.0", vec!["\n\"Ada\"\n".to_owned()]));
        assert!(section(document, "no-files 1.0.0").is_none());
        assert!(section(document, "if 1.0.4").is_none());
    }
}
