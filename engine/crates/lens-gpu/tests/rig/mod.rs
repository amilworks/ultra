//! Everything between a data set and a picture: the planner decides, a phantom answers at
//! once, and the renderer draws.

use lens_core::{
    BrickKey, cells,
    picture::Picture,
    view::{Camera, Gesture, Stage, View},
};
use lens_gpu::{Gpu, Renderer};
use lens_plan::{
    Failure, Limits, LoadLimits, Planner, Report,
    frame::{Frame, Page, PageEntry, Pass},
    pacing::{Quality, Stroke},
};
use lens_testkit::Phantom;

pub(crate) mod judge;
pub(crate) mod random;

/// A GPU with a renderer.
pub(crate) struct Rig {
    pub(crate) renderer: Renderer,
    pub(crate) limits: Limits,
    /// Whether bricks and cells in which nothing can be seen are left out.
    pub(crate) skips: bool,
}

/// What came out.
pub(crate) struct Shown {
    pub(crate) picture: Picture,
    pub(crate) report: Report,
}

/// What is looked at.
pub(crate) struct Look<'a> {
    pub(crate) phantom: &'a Phantom,
    pub(crate) view: &'a View,
    pub(crate) stage: &'a Stage,
    /// Cameras for the viewports, in their order. The others show everything.
    pub(crate) cameras: &'a [Camera],
    pub(crate) quality: Quality,
    /// Blocks with such a brick fail.
    pub(crate) fails: &'a dyn Fn(&BrickKey) -> bool,
    /// Blocks with such a brick do not arrive.
    pub(crate) waits: &'a dyn Fn(&BrickKey) -> bool,
}

pub(crate) fn gpu() -> Gpu {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    pollster::block_on(Gpu::open(&instance, None)).unwrap()
}

impl Rig {
    pub(crate) fn new() -> Self {
        let limits = Limits {
            gpu_bytes: 256 << 20,
            slices_bytes: None,
            texture_edge: 2048,
            cube_edge: 64,
            block_bytes: 4 << 20,
            loading: LoadLimits { jobs: 8, bytes: 64 << 20 },
        };
        Self { renderer: Renderer::new(gpu()), limits, skips: true }
    }

    /// Loads what the planner asks for until it asks no more, and nothing is on its way but what
    /// does not arrive.
    pub(crate) fn plan(&mut self, look: &Look<'_>) -> (Frame, Report) {
        let mut planner = Planner::new(self.limits);
        planner.open(look.phantom.info.clone()).unwrap();
        planner.set_view(look.view);
        planner.set_stage(look.stage.clone());
        for (viewport, &camera) in look.stage.viewports.iter().zip(look.cameras) {
            planner.gesture(viewport.id, Gesture::Place { camera, fitted: false });
        }
        let voxel = look.phantom.info.voxel;
        let mut waiting = 0;
        let mut now = 1000.0;
        for _ in 0..10_000 {
            // Long enough that nothing is held back.
            now += 5000.0;
            let plan = planner.plan(now);
            if let Some(spec) = plan.atlas {
                self.renderer.create_atlas(spec);
            }
            for job in &plan.start {
                let brick = job.request.brick;
                let (bricks, mut data) = look.phantom.block(&job.request);
                if bricks.iter().any(|(key, _)| (look.fails)(key)) {
                    planner.failed(job.id, Failure::Damaged, now);
                    continue;
                }
                if bricks.iter().any(|(key, _)| (look.waits)(key)) {
                    waiting += 1;
                    continue;
                }
                let origins = planner.arrived(job, &bricks, now);
                let bytes = usize::try_from(brick.bytes(voxel)).unwrap();
                let samples = usize::try_from(brick.sample_bytes(voxel)).unwrap();
                let mut stored = data.chunks_exact_mut(bytes);
                for ((_, stats), origin) in bricks.iter().zip(origins) {
                    if !stats.is_stored() {
                        continue;
                    }
                    let bytes = stored.next().unwrap();
                    if !self.skips && cells::grid(brick).is_some() {
                        // The widest ranges there are. Labels count as present.
                        let ranges = bytes.get_mut(samples..).unwrap();
                        widen(voxel, ranges);
                    }
                    if let Some(origin) = origin {
                        self.renderer.upload(origin, brick, bytes);
                    }
                }
            }
            if plan.start.is_empty() && plan.report.loading == waiting {
                let mut frame = plan.frame;
                if !self.skips {
                    for entry in frame.passes.iter_mut().flat_map(|pass| &mut pass.pages) {
                        if let Page::Resident(origin) = entry.page() {
                            *entry = PageEntry::resident(origin, 255);
                        }
                    }
                }
                return (frame, plan.report);
            }
        }
        unreachable!("the planner never stops asking");
    }

    /// Draws one viewport.
    pub(crate) fn draw(&mut self, pass: &Pass, quality: Quality) {
        self.renderer.draw(&Stroke::Whole(quality), &quality.apply(pass));
    }

    /// The canvas, with all viewports drawn at once.
    pub(crate) fn show(&mut self, look: &Look<'_>) -> Shown {
        self.renderer.clear();
        let (frame, report) = self.plan(look);
        for pass in &frame.passes {
            self.draw(pass, look.quality);
        }
        Shown { picture: self.capture(&frame), report }
    }

    pub(crate) fn capture(&mut self, frame: &Frame) -> Picture {
        let mut reading = self.renderer.capture(frame);
        let gpu = self.renderer.gpu();
        gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        assert_eq!(gpu.take_fault(), None);
        reading.poll().unwrap().unwrap()
    }
}

fn widen(voxel: lens_core::VoxelType, ranges: &mut [u8]) {
    use lens_core::VoxelType::{F32, I16, U8, U16, U32};
    let pair: Vec<u8> = match voxel {
        U8 | U32 => vec![0, 255],
        U16 => [0_u16, u16::MAX].iter().flat_map(|n| n.to_le_bytes()).collect(),
        I16 => [i16::MIN, i16::MAX].iter().flat_map(|n| n.to_le_bytes()).collect(),
        F32 => [-3.0e38_f32, 3.0e38].iter().flat_map(|n| n.to_le_bytes()).collect(),
    };
    for range in ranges.chunks_exact_mut(pair.len()) {
        range.copy_from_slice(&pair);
    }
}
