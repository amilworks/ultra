//! Writes every scene of `lens_testkit::cases` as files, for browsers to draw and compare.
//!
//! `cargo run --release -p lens-testkit --example export -- <folder>`
//!
//! `scenes.json` says how each scene is shown, and how much a picture of it may differ. Each
//! has a folder of its own:
//!
//! - `document.json` is what a server answers that is asked for the scene (`docs/wire.md`);
//! - `store/` holds the files of the data set;
//! - `expected.rgba` is the picture of the reference renderer, four bytes for every pixel.
#![expect(
    clippy::panic,
    clippy::print_stdout,
    clippy::unwrap_used,
    reason = "a tool for the command line"
)]

use std::{env, fs, path::Path, sync::Mutex, thread};

use lens_core::{
    glam::DVec3,
    view::{Camera, View},
};
use lens_testkit::{Case, Tolerance, cases};
use serde_json::{Value, json};

fn main() {
    let Some(folder) = env::args().nth(1) else { panic!("where to?") };
    let folder = Path::new(&folder);
    let mut cases = cases();
    cases.iter_mut().for_each(look_inside);
    let waiting = Mutex::new(cases.iter());
    thread::scope(|scope| {
        for _ in 0..thread::available_parallelism().map_or(1, usize::from) {
            scope.spawn(|| {
                loop {
                    let Some(case) = waiting.lock().unwrap().next() else { break };
                    write_files(case, &folder.join(case.name));
                }
            });
        }
    });
    let scenes: Vec<Value> = cases.iter().map(describe).collect();
    fs::write(folder.join("scenes.json"), Value::from(scenes).to_string()).unwrap();
    println!("{} scenes are in {}", cases.len(), folder.display());
}

/// Moves the camera to where the engine moves it: the middle of a slice's picture is never beside
/// the data.
fn look_inside(case: &mut Case) {
    if let Some(Camera::Plane(camera)) = &mut case.camera {
        let end = case.phantom.info.size().as_dvec3() - 0.5;
        camera.center = camera.center.clamp(DVec3::splat(-0.5), end);
    }
}

fn write_files(case: &Case, folder: &Path) {
    case.phantom.save(&folder.join("store"));
    fs::write(folder.join("document.json"), case.phantom.document()).unwrap();
    let expected = case.expected(case.level());
    fs::write(folder.join("expected.rgba"), expected.pixels().as_flattened()).unwrap();
}

fn describe(case: &Case) -> Value {
    let mut view = case.view.clone();
    // JSON has no such number. The limited one means the same.
    if view.volume.lighting.is_nan() {
        view.volume.lighting = view.volume.limited().lighting;
    }
    let written = json!(view);
    let read: View = serde_json::from_value(written.clone()).unwrap();
    assert_eq!(read, view, "{} is another view as JSON", case.name);

    let Tolerance { limit, outliers, mean } = case.tolerance;
    json!({
        "name": case.name,
        "view": written,
        "stage": case.stage(),
        "camera": case.camera,
        "level": case.level(),
        "tolerance": { "limit": limit, "outliers": outliers, "mean": mean },
    })
}
