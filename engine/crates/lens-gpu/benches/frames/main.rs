//! How long pictures take on the GPU of this machine: a volume of 512³ samples of 16 bits that
//! fills a screen of 1920 × 1080 pixels.
//!
//! Times are given in yardsticks, which is what the plainest renderer needs for this picture
//! (see `clock.rs`), and in the milliseconds that they would be if nothing disturbed the GPU.
//!
//! ```sh
//! cargo bench -p lens-gpu --bench frames              # everything
//! cargo bench -p lens-gpu --bench frames -- head lit  # rows with these words
//! ```
#![expect(
    clippy::unwrap_used,
    clippy::print_stdout,
    clippy::disallowed_methods,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "a program for developers"
)]

mod clock;
mod volumes;

use clock::Clock;
use lens_core::{
    Window,
    camera::VolumeCamera,
    glam::{DQuat, DVec3, UVec2},
    view::{Camera, Gesture, Look, VolumeMode},
};
use lens_gpu::{Gpu, Renderer};
use lens_plan::{
    Limits, LoadLimits, Planner,
    frame::{Frame, PassKind},
    pacing::{Quality, Stroke},
};
use lens_testkit::{stage, view, viewport};
use volumes::{EDGE, Volume};

const SCREEN: UVec2 = UVec2::new(1920, 1080);

struct Setting {
    name: &'static str,
    mode: VolumeMode,
    lighting: f64,
}

const SETTINGS: [Setting; 5] = [
    Setting { name: "maximum", mode: VolumeMode::Maximum, lighting: 0.0 },
    Setting { name: "mean", mode: VolumeMode::Mean, lighting: 0.0 },
    Setting { name: "composite unlit", mode: VolumeMode::Composite, lighting: 0.0 },
    Setting { name: "composite lit", mode: VolumeMode::Composite, lighting: 0.6 },
    Setting { name: "surface lit", mode: VolumeMode::Surface, lighting: 0.6 },
];

const QUALITIES: [(&str, Quality); 3] = [
    ("exact", Quality::EXACT),
    ("preview 1", Quality { resolution: 1.0, stride: 1.0, is_preview: true }),
    ("preview 2", Quality { resolution: 1.0, stride: 2.0, is_preview: true }),
];

/// Loads all bricks. Later settings need no new ones.
fn plan(planner: &mut Planner, renderer: &mut Renderer, volume: &Volume) -> Frame {
    let mut now = 0.0;
    loop {
        now += 5000.0;
        let plan = planner.plan(now);
        if let Some(spec) = plan.atlas {
            renderer.create_atlas(spec);
        }
        for job in &plan.start {
            let (stats, mut data) = volume.block(&job.request);
            let brick = job.request.brick;
            let mut stored = data.chunks_exact_mut(brick.bytes(volume.info.voxel) as usize);
            for ((_, stats), origin) in stats.iter().zip(planner.arrived(job, &stats, now)) {
                let bytes = stats.is_stored().then(|| stored.next().unwrap());
                if let (Some(bytes), Some(origin)) = (bytes, origin) {
                    renderer.upload(origin, brick, bytes);
                }
            }
        }
        if plan.start.is_empty() && plan.report.loading == 0 {
            return plan.frame;
        }
    }
}

fn main() {
    let words: Vec<String> = std::env::args().skip(1).filter(|word| word != "--bench").collect();
    let wanted = |row: &str| words.iter().all(|word| row.contains(word.as_str()));

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let gpu = pollster::block_on(Gpu::open(&instance, None)).unwrap();
    println!("{:?}", gpu.caps());
    let mut renderer = Renderer::new(gpu);
    for (content, make) in [("vessels", Volume::vessels as fn() -> Volume), ("head", Volume::head)]
    {
        if !SETTINGS
            .iter()
            .any(|s| QUALITIES.iter().any(|q| wanted(&format!("{content} {} {}", s.name, q.0))))
        {
            continue;
        }
        let volume = make();
        let mut planner = Planner::new(Limits {
            gpu_bytes: 1 << 30,
            slices_bytes: None,
            texture_edge: 2048,
            cube_edge: 64,
            block_bytes: 4 << 20,
            loading: LoadLimits { jobs: 64, bytes: 256 << 20 },
        });
        planner.open(volume.info.clone()).unwrap();
        let viewport = viewport(Look::Volume, SCREEN, 1.0);
        planner.set_stage(stage(SCREEN.x, SCREEN.y, vec![viewport]));
        let camera = VolumeCamera {
            orientation: DQuat::from_rotation_y(-0.6) * DQuat::from_rotation_x(-0.45),
            center: DVec3::splat(f64::from(EDGE) / 2.0 - 0.5),
            // The whole volume, in any direction.
            scale: 0.34,
            field_of_view: None,
        };
        let mut clock = None;
        for setting in &SETTINGS {
            let mut view = view(&volume.info, Window::new(volume.window[0], volume.window[1]));
            view.volume.mode = setting.mode;
            view.volume.lighting = setting.lighting;
            planner.set_view(&view);
            planner.gesture(1, Gesture::Place { camera: Camera::Volume(camera), fitted: false });
            let frame = plan(&mut planner, &mut renderer, &volume);
            let PassKind::Volume(rays) = &frame.passes[0].kind else { continue };
            let clock = clock.get_or_insert_with(|| {
                let clock = Clock::new(renderer.gpu(), SCREEN, &volume, rays);
                println!("{content}: a yardstick is {:.2} ms", clock.best);
                clock
            });
            for (name, quality) in QUALITIES {
                let row = format!("{content} {} {name}", setting.name);
                if !wanted(&row) {
                    continue;
                }
                let pass = quality.apply(&frame.passes[0]);
                let gpu = renderer.gpu().clone();
                let time = clock.measure(&gpu, || {
                    renderer.draw(&Stroke::Whole(quality), &pass);
                });
                assert_eq!(gpu.take_fault(), None);
                let [low, high] = time.range;
                println!(
                    "{row:35} {:6.2} ({low:.2} to {high:.2})   {:7.2} ms",
                    time.middle,
                    time.middle * clock.best,
                );
            }
        }
    }
}
