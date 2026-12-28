//! The dependency rules of `ARCHITECTURE.md`.

use std::{
    collections::{BTreeMap, BTreeSet},
    process::Command,
};

use anyhow::{Result, bail};
use serde::Deserialize;

/// Our crates and which of our crates each may ship with. `dev-dependencies` are free.
const LAYERS: &[(&str, &[&str])] = &[
    ("lens-core", &[]),
    ("lens-data", &["lens-core"]),
    ("lens-video", &["lens-core"]),
    ("lens-plan", &["lens-core"]),
    ("lens-cpu", &["lens-core"]),
    ("lens-gpu", &["lens-core", "lens-plan"]),
    ("lens-engine", &["lens-core", "lens-plan", "lens-gpu"]),
    ("lens-testkit", &["lens-core", "lens-cpu"]),
    ("lens-cli", &["lens-core", "lens-data", "lens-cpu", "lens-engine"]),
    ("lens-web-render", &["lens-core", "lens-engine"]),
    ("lens-web-data", &["lens-core", "lens-data"]),
    ("lens-web-video", &["lens-core", "lens-video"]),
    ("xtask", &[]),
];

/// Libraries that tie a crate to one platform, and the crates that may use them.
const PLATFORM: &[(&str, &[&str])] = &[
    ("wgpu", &["lens-gpu", "lens-cli", "lens-web-render"]),
    ("web-sys", &["lens-web-render", "lens-web-data", "lens-web-video"]),
    ("js-sys", &["lens-web-render", "lens-web-data"]),
    ("wasm-bindgen", &["lens-web-render", "lens-web-data", "lens-web-video"]),
    ("wasm-bindgen-futures", &["lens-web-render"]),
    ("lens-testkit", &[]),
];

/// The graphics interfaces of wgpu, and the programs that choose one. Cargo joins what all
/// crates ask for, so a library that asked for one would bring it into every program. The default
/// is most of them.
const INTERFACES: &[&str] = &["default", "webgpu", "webgl", "metal", "vulkan", "dx12", "gles"];
const PROGRAMS: &[&str] = &["lens-cli", "lens-web-render"];

#[derive(Deserialize)]
struct Metadata {
    packages: Vec<Package>,
}

#[derive(Deserialize)]
struct Package {
    name: String,
    dependencies: Vec<Dependency>,
    /// What each feature of the package switches on, such as `wgpu/webgl`.
    features: BTreeMap<String, Vec<String>>,
}

#[derive(Deserialize)]
struct Dependency {
    name: String,
    /// `None` for a normal dependency, else `dev` or `build`.
    kind: Option<String>,
    uses_default_features: bool,
    features: Vec<String>,
}

pub(crate) fn check() -> Result<()> {
    let metadata = crate::output(Command::new("cargo").args([
        "metadata",
        "--format-version=1",
        "--no-deps",
        "--locked",
    ]))?;
    let metadata: Metadata = serde_json::from_str(&metadata)?;
    let problems = problems(&metadata.packages);
    if !problems.is_empty() {
        bail!("{}", problems.join("\n"));
    }
    println!("layers: {} crates follow the rules", metadata.packages.len());
    Ok(())
}

/// A crate, and those of ours that may be part of it.
pub(crate) fn parts(name: &str) -> BTreeSet<&'static str> {
    let allowed = LAYERS.iter().filter(|(own, _)| *own == name);
    allowed
        .flat_map(|(own, others)| others.iter().flat_map(|other| parts(other)).chain([*own]))
        .collect()
}

fn problems(packages: &[Package]) -> Vec<String> {
    let layers: BTreeMap<_, _> = LAYERS.iter().copied().collect();
    let platform: BTreeMap<_, _> = PLATFORM.iter().copied().collect();
    let mut problems = Vec::new();
    for package in packages {
        let Some(allowed) = layers.get(package.name.as_str()) else {
            problems.push(format!("{} has no entry in xtask/src/layers.rs", package.name));
            continue;
        };
        let switched_on = package.features.values().flatten();
        let mut asked: Vec<_> =
            switched_on.filter_map(|feature| feature.strip_prefix("wgpu/")).collect();
        for used in package.dependencies.iter().filter(|d| d.kind.as_deref() != Some("dev")) {
            let name = used.name.as_str();
            let wrong_layer = layers.contains_key(name) && !allowed.contains(&name);
            let wrong_place =
                platform.get(name).is_some_and(|users| !users.contains(&package.name.as_str()));
            if wrong_layer || wrong_place {
                problems.push(format!("{} must not use {name}", package.name));
            }
            if name == "wgpu" {
                asked.extend(used.features.iter().map(String::as_str));
                asked.extend(used.uses_default_features.then_some("default"));
            }
        }
        if !PROGRAMS.contains(&package.name.as_str()) {
            asked.retain(|feature| INTERFACES.contains(feature));
            problems.extend(asked.iter().map(|interface| {
                format!("{} must not choose wgpu/{interface}: programs do", package.name)
            }));
        }
    }
    problems
}

#[cfg(test)]
mod tests {
    use super::*;

    fn package(name: &str, uses: &[(&str, Option<&str>)]) -> Package {
        Package {
            name: name.to_owned(),
            dependencies: uses
                .iter()
                .map(|(name, kind)| Dependency {
                    name: (*name).to_owned(),
                    kind: kind.map(str::to_owned),
                    uses_default_features: false,
                    features: Vec::new(),
                })
                .collect(),
            features: BTreeMap::new(),
        }
    }

    #[test]
    fn upward_use_is_found_and_tests_are_free() {
        let packages = [
            package("lens-core", &[("lens-testkit", Some("dev")), ("glam", None)]),
            package("lens-plan", &[("lens-core", None), ("lens-gpu", None)]),
            package("lens-data", &[("web-sys", None), ("lens-cpu", Some("build"))]),
            package("surprise", &[]),
        ];
        assert_eq!(
            problems(&packages),
            [
                "lens-plan must not use lens-gpu",
                "lens-data must not use web-sys",
                "lens-data must not use lens-cpu",
                "surprise has no entry in xtask/src/layers.rs",
            ]
        );
    }

    #[test]
    fn only_programs_choose_a_graphics_interface() {
        let asks = |name: &str, kind: Option<&str>| {
            let mut package = package(name, &[("wgpu", kind)]);
            package.dependencies[0].features = ["std", "webgl"].map(str::to_owned).to_vec();
            package
        };
        let mut gpu = package("lens-gpu", &[("wgpu", None)]);
        gpu.features.insert("fast".to_owned(), vec!["wgpu/vulkan".to_owned()]);
        gpu.dependencies[0].uses_default_features = true;
        let packages = [
            asks("lens-gpu", None),
            asks("lens-gpu", Some("dev")),
            asks("lens-web-render", None),
            gpu,
        ];
        assert_eq!(
            problems(&packages),
            [
                "lens-gpu must not choose wgpu/webgl: programs do",
                "lens-gpu must not choose wgpu/vulkan: programs do",
                "lens-gpu must not choose wgpu/default: programs do",
            ]
        );
    }

    #[test]
    fn a_crate_consists_of_all_layers_below_it() {
        assert_eq!(parts("lens-web-data"), ["lens-core", "lens-data", "lens-web-data"].into());
        assert!(parts("lens-web-render").contains("lens-plan"));
    }
}
