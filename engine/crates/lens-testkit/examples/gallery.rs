//! Draws every scene of `lens_testkit::cases` with the reference renderer, to look at.
//!
//! `cargo run --release -p lens-testkit --example gallery` writes `target/pictures/gallery/`.
//! A word after `--` draws only the scenes whose names contain it.
//!
//! For every scene it prints the level, the time, and how much changes when everything moves
//! by about the rounding error of an `f32`. Where that is a large part of the tolerance,
//! rounding decides, and two correct renderers could not be compared.
#![expect(
    clippy::disallowed_methods,
    clippy::print_stdout,
    clippy::unwrap_used,
    reason = "a tool for the command line that measures time"
)]

use std::{env, fs, time::Instant};

use lens_core::{
    glam::{DQuat, DVec3},
    num,
    view::Camera,
};
use lens_testkit::{Case, cases, difference, save};

fn main() {
    let folder = concat!(env!("CARGO_MANIFEST_DIR"), "/../../target/pictures/gallery");
    fs::create_dir_all(folder).unwrap();
    let wanted = env::args().nth(1).unwrap_or_default();
    let start = Instant::now();
    let cases = cases();
    println!("{} scenes made in {:.1} s", cases.len(), start.elapsed().as_secs_f64());
    println!("{:36} level  seconds   largest change  pixels over the limit    mean", "");

    let mut total = 0.0;
    for case in cases.iter().filter(|case| case.name.contains(&wanted)) {
        let level = case.level();
        let start = Instant::now();
        let picture = case.expected(level);
        let seconds = start.elapsed().as_secs_f64();
        total += seconds;
        save(&format!("gallery/{}", case.name), &picture);

        let changes = [1.0, -1.0]
            .map(|by| difference(&picture, &moved(case, by).expected(level), case.tolerance.limit));
        let [a, b] = changes;
        let worst = a.worst.max(b.worst);
        let outliers = num::count(a.outliers.max(b.outliers) as u64);
        let mean = a.mean.max(b.mean);
        // Half of what is allowed is for the errors of the other renderer.
        let pixels = num::count(picture.pixels().len() as u64);
        let is_fair =
            outliers <= case.tolerance.outliers * pixels / 2.0 && mean <= case.tolerance.mean / 2.0;
        println!(
            "{:36} {level:5} {seconds:8.2} {worst:16} {outliers:22} {mean:7.4}{}",
            case.name,
            if is_fair { "" } else { "  rounding decides" },
        );
    }
    let folder = fs::canonicalize(folder).unwrap();
    println!("{total:.1} s in all. The pictures are in {}", folder.display());
}

/// The scene from a place 1/50 000 of a sample beside, with a window a millionth narrower or
/// wider.
fn moved(case: &Case, by: f64) -> Case {
    let mut moved = case.clone();
    for channel in &mut moved.view.channels {
        if let Some(window) = &mut channel.window {
            let step = window.width() * 1e-6 * by;
            window.low += step;
            window.high -= step;
        }
    }
    let step = DVec3::new(2e-5, -1.7e-5, 1.3e-5) * by;
    match moved.camera.as_mut().unwrap() {
        Camera::Plane(camera) => camera.center += step,
        Camera::Volume(camera) => {
            camera.center += case.phantom.info.space.index_to_world.transform_vector3(step);
            camera.orientation *= DQuat::from_rotation_x(1e-7 * by) * DQuat::from_rotation_z(1e-7);
        }
    }
    moved
}
