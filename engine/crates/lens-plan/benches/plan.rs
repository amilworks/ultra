//! How long a plan takes. There is one for every refresh of the screen, on the thread that
//! draws, so it has to stay far below a millisecond, also with as many channels as can be shown.

#![expect(clippy::unwrap_used, reason = "this is a benchmark")]

use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use lens_core::{
    BrickKey, BrickStats, ChannelInfo, Level, LevelGeometry, Reduction, Semantics, SourceInfo,
    Space, VoxelType, Window,
    color::Rgb,
    glam::{DVec3, UVec2, UVec3},
    source::{ChunkShape, Registration},
    view::{ChannelView, Gesture, Look, Stage, View, Viewport},
};
use lens_plan::{Job, Limits, LoadLimits, Planner};

fn cube(edge: u32, channels: usize, times: u32) -> SourceInfo {
    let size = UVec3::splat(edge);
    let levels = (0..5)
        .map(|level| Level {
            geometry: LevelGeometry::averaged(size, UVec3::splat(1 << level)),
            chunk: ChunkShape { x: 64, y: 64, z: 64, c: 1, t: 1 },
            container: None,
            reduction: Reduction::Mean,
        })
        .collect();
    SourceInfo {
        voxel: VoxelType::U16,
        exact: true,
        semantics: Semantics::Intensity,
        levels,
        registration: Registration::Declared,
        channels: vec![ChannelInfo::default(); channels],
        times,
        time_axis: None,
        space: Space::from_spacing(DVec3::ONE, None),
        no_data: None,
        initial_time: 0,
        initial_index: size / 2,
    }
}

fn stage() -> Stage {
    let looks = [Look::Z, Look::Y, Look::X, Look::Volume];
    let viewports = looks.into_iter().zip(0_u32..).map(|(look, id)| Viewport {
        id,
        look,
        x: f64::from(id % 2) * 720.0,
        y: f64::from(id / 2) * 450.0,
        width: 720.0,
        height: 450.0,
        background: Rgb::BLACK,
    });
    Stage {
        size: UVec2::new(2880, 1800),
        pixel_ratio: 2.0,
        viewports: viewports.collect(),
        ..Stage::default()
    }
}

fn hand_over(planner: &mut Planner, jobs: &[Job], now: f64) {
    let stats = BrickStats { range: Some((0.0, 90.0)), has_missing: false, absent: false };
    for job in jobs {
        let source = planner.source().unwrap();
        let request = job.request;
        let grid = request.brick.grid(source.levels[request.key.level as usize].geometry.size);
        let channels = u32::try_from(source.channels.len()).unwrap();
        let bricks = request.shape.bricks_of(request.key, grid, channels, source.times);
        let bricks: Vec<(BrickKey, BrickStats)> = bricks.map(|key| (key, stats)).collect();
        planner.arrived(job, &bricks, now);
    }
}

/// Four viewports of a cube on a large screen, with everything loaded that they ask for.
fn at_rest(info: SourceInfo) -> (Planner, f64) {
    let mut planner = Planner::new(Limits {
        gpu_bytes: 512 << 20,
        slices_bytes: None,
        texture_edge: 2048,
        cube_edge: 64,
        block_bytes: 4 << 20,
        loading: LoadLimits { jobs: 24, bytes: 128 << 20 },
    });
    let mut view = View::first(&info);
    view.channels = (0..u32::try_from(info.channels.len()).unwrap())
        .map(|channel| ChannelView {
            window: Some(Window::new(0.0, 100.0)),
            ..ChannelView::first(&info, channel)
        })
        .collect();
    planner.open(info).unwrap();
    planner.set_view(&view);
    planner.set_stage(stage());
    let mut now = 0.0;
    loop {
        let plan = planner.plan(now);
        if plan.start.is_empty() {
            return (planner, now);
        }
        hand_over(&mut planner, &plan.start, now);
        now += 1.0;
    }
}

fn plan(criterion: &mut Criterion) {
    for (edge, channels, times) in [(512, 1, 1), (1024, 1, 1), (2048, 1, 1), (2048, 8, 200)] {
        let (mut planner, mut now) = at_rest(cube(edge, channels, times));
        let mut group = criterion.benchmark_group(format!("{edge} cubed, {channels} channels"));
        group.bench_function("nothing changed", |bencher| {
            bencher.iter(|| {
                now += 0.001;
                planner.plan(now)
            });
        });
        group.bench_function("orbiting", |bencher| {
            bencher.iter_batched(
                || (),
                |()| {
                    now += 0.001;
                    planner.gesture(3, Gesture::Orbit { dx: 3.0, dy: 1.0 });
                    let plan = planner.plan(now);
                    hand_over(&mut planner, &plan.start, now);
                    plan
                },
                BatchSize::PerIteration,
            );
        });
        if times > 1 {
            let mut view = planner.view().unwrap().clone();
            group.bench_function("playing", |bencher| {
                bencher.iter(|| {
                    now += 16.0;
                    view.time = (view.time + 1) % times;
                    planner.set_view(&view);
                    let plan = planner.plan(now);
                    hand_over(&mut planner, &plan.start, now);
                    plan
                });
            });
        }
        group.finish();
    }
}

criterion_group!(benches, plan);
criterion_main!(benches);
