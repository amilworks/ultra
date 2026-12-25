//! Draws with the engine on this machine's GPU, as the browser does.

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Instant,
};

use anyhow::{Context as _, Result, anyhow, bail, ensure};
use lens_core::{
    Failure, SourceInfo,
    color::Rgb,
    glam::UVec2,
    picture::Picture,
    view::{Look, Stage, View, Viewport},
};
use lens_data::Answer;
use lens_engine::{
    Caps, Clock, Engine, Gpu, Job, JobId, Limits, Machine, Renderer, Report, State, ViewportReport,
};

use crate::{
    readers::{Readers, Reply},
    render::{Drawn, milliseconds},
};

/// [`Job::rank`] of what is meant for somebody who goes on to the next slice.
const LOOKING_AHEAD: u8 = 3;
/// How often a picture is drawn once more before it is given up.
const REPEATS: usize = 4;
/// How much memory the engine takes on the GPU. The level that it shows depends on this, so it is
/// the same on every machine.
const GPU_BYTES: u64 = 512 << 20;

/// Draws the exact picture.
pub(crate) fn draw(
    info: &SourceInfo,
    view: &View,
    look: Look,
    size: UVec2,
    readers: &mut Readers<'_>,
    start: Instant,
) -> Result<Drawn> {
    let mut host = Host::open(look, size, readers, start)?;
    let mut drawn = host.draw(info, view)?;
    // When any program hangs the GPU, macOS throws away the work of all others too, and wgpu
    // does not notice. Pieces of the picture are then missing. So one that comes out twice is
    // believed, and no other.
    if cfg!(target_vendor = "apple") {
        drawn.picture = confirmed(drawn.picture, || Ok(host.draw(info, view)?.picture))?;
    }
    ensure!(is_whole(&drawn.picture), "the GPU has not drawn the picture");
    Ok(drawn)
}

/// Asks for a picture again until it is whole and the same twice in a row.
fn confirmed(mut picture: Picture, mut again: impl FnMut() -> Result<Picture>) -> Result<Picture> {
    for _ in 0..REPEATS {
        let next = again()?;
        if next == picture && is_whole(&next) {
            return Ok(next);
        }
        picture = next;
    }
    bail!("the GPU does not draw the picture reliably")
}

/// Whether every pixel has been drawn. The others are transparent.
fn is_whole(picture: &Picture) -> bool {
    picture.pixels().iter().all(|&[.., alpha]| alpha == u8::MAX)
}

/// The time by which the engine goes. When it wants to wait, as for a hand that may move on, the
/// time is put forward instead.
#[derive(Clone, Debug)]
struct Time {
    start: Instant,
    /// Milliseconds, as the bits of a float.
    skipped: Arc<AtomicU64>,
}

impl Time {
    fn since(start: Instant) -> Self {
        Self { start, skipped: Arc::default() }
    }

    fn skipped(&self) -> f64 {
        f64::from_bits(self.skipped.load(Ordering::Relaxed))
    }

    fn now(&self) -> f64 {
        milliseconds(self.start) + self.skipped()
    }

    fn skip_to(&self, then: f64) {
        let skipped = self.skipped() + (then - self.now()).max(0.0);
        self.skipped.store(skipped.to_bits(), Ordering::Relaxed);
    }
}

/// What the engine may use.
fn limits(caps: &Caps, workers: usize) -> Limits {
    let machine = Machine { workers, ..Machine::default() };
    Limits { gpu_bytes: GPU_BYTES, ..machine.limits(caps, 0) }
}

struct Host<'a, 'b> {
    gpu: Gpu,
    engine: Engine,
    start: Instant,
    time: Time,
    readers: &'a mut Readers<'b>,
}

impl<'a, 'b> Host<'a, 'b> {
    fn open(look: Look, size: UVec2, readers: &'a mut Readers<'b>, start: Instant) -> Result<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let gpu = pollster::block_on(Gpu::open(&instance, None))
            .map_err(|error| anyhow!("{error} ('--reference' needs none)"))?;
        let edge = gpu.caps().texture_edge;
        ensure!(size.max_element() <= edge, "this GPU draws at most {edge} pixels along an edge");
        let limits = limits(gpu.caps(), readers.count());
        let time = Time::since(start);
        let clock = time.clone();
        let clock = Clock::new(move || clock.now());
        let mut engine = Engine::new(limits, clock, Renderer::new(gpu.clone()));
        engine.set_stage(stage(look, size));
        Ok(Self { gpu, engine, start, time, readers })
    }

    /// Draws from the beginning: everything is copied to the GPU once more.
    fn draw(&mut self, info: &SourceInfo, view: &View) -> Result<Drawn> {
        self.engine.open(info.clone())?;
        self.engine.set_view(view);
        let mut report = Report::default();
        let mut first = None;
        let mut requests = Requests::default();
        let viewport = loop {
            let tick = self.engine.tick();
            for id in &tick.cancel {
                self.readers.cancel(*id);
                requests.open.remove(id);
                requests.ahead.remove(id);
            }
            for job in tick.start {
                if job.rank == LOOKING_AHEAD {
                    requests.ahead.insert(job.id, job);
                } else {
                    self.read(job, &mut requests);
                }
            }
            self.wait_for_gpu()?;
            report = tick.report.unwrap_or(report);
            let viewport = report.viewports.first().context("the engine shows nothing")?;
            if tick.show && viewport.state != State::Loading {
                first.get_or_insert_with(|| milliseconds(self.start));
            }
            match viewport.state {
                State::Complete if viewport.exact => break viewport,
                State::Incomplete => bail!("{}", reason(viewport, requests.reasons)),
                state => self.go_on(&mut requests, state, tick.wake)?,
            }
        };

        let exact = milliseconds(self.start);
        let (count, bytes) = self.readers.traffic();
        // An empty picture is complete too.
        let is_empty = viewport.channels.iter().any(|channel| channel.wanted == 0);
        ensure!(!is_empty, "{}", too_large());
        Ok(Drawn {
            picture: self.capture()?,
            level: viewport.detail.level,
            has_gaps: viewport.channels.iter().any(|channel| channel.absent > 0),
            is_limited: viewport.detail.limited,
            first: first.unwrap_or(exact),
            exact,
            requests: count,
            bytes,
            gpu: Some(self.gpu.caps().name.clone()),
        })
    }

    fn read(&mut self, job: Job, requests: &mut Requests) {
        self.readers.read(&job);
        requests.open.insert(job.id);
    }

    /// Waits until the GPU has done everything.
    fn wait_for_gpu(&self) -> Result<()> {
        let waited = self.gpu.device.poll(wgpu::PollType::wait_indefinitely());
        if let Some(reason) = self.gpu.lost() {
            bail!("the GPU is gone: {reason}");
        }
        waited.context("the GPU does not answer")?;
        match self.gpu.take_fault() {
            Some(fault) => bail!("the GPU cannot do it: {}", fault.message),
            None => Ok(()),
        }
    }

    /// Waits for blocks and hands over all that are there. The engine then draws once for all of
    /// them. If there are none to wait for, it is time for what the engine wants to do next.
    fn go_on(&mut self, requests: &mut Requests, state: State, wake: Option<f64>) -> Result<()> {
        // An engine that wants to go on at once has not drawn all that it has.
        let has_drawn = wake.is_none_or(|at| at > self.time.now());
        if requests.open.is_empty() && state != State::Complete && has_drawn {
            for (_, job) in std::mem::take(&mut requests.ahead) {
                self.read(job, requests);
            }
        }
        if requests.open.is_empty() || state == State::Complete {
            let wake = wake.context("the engine has stopped too early")?;
            self.time.skip_to(wake);
            return Ok(());
        }
        let first = self.readers.wait()?;
        for Reply { job, answer } in std::iter::once(first).chain(self.readers.ready()) {
            let id = JobId(job);
            if !requests.open.remove(&id) {
                continue;
            }
            match answer {
                Ok(Answer::Block(block)) => {
                    let stats = block.bricks.into_iter().map(|(_, stats)| stats).collect();
                    self.engine.block_arrived(id, stats, Box::new(block.data));
                }
                Ok(_) => {}
                Err(reason) => {
                    self.engine.block_failed(id, Failure::Damaged);
                    requests.reasons.insert(reason);
                }
            }
        }
        Ok(())
    }

    fn capture(&mut self) -> Result<Picture> {
        let mut reading = self.engine.capture().context("the engine shows nothing")?;
        self.wait_for_gpu()?;
        Ok(reading.poll().context("the picture does not come back from the GPU")??)
    }
}

/// Why a part of the picture will never arrive. Of several reasons it is always the same.
fn reason(viewport: &ViewportReport, mut reasons: BTreeSet<String>) -> String {
    let has_failed = viewport.channels.iter().any(|channel| channel.failed > 0);
    reasons.pop_first().unwrap_or_else(|| match has_failed {
        true => "it takes too long to read".to_owned(),
        false => too_large(),
    })
}

fn too_large() -> String {
    format!("the picture needs more than {} MiB of GPU memory", GPU_BYTES >> 20)
}

/// What the engine has asked for.
#[derive(Debug, Default)]
struct Requests {
    /// What has not been answered.
    open: BTreeSet<JobId>,
    /// What is only read if the picture cannot be finished without it. Nobody goes on to the
    /// next slice here, but a block may hold samples of this one too.
    ahead: BTreeMap<JobId, Job>,
    /// Why something could not be read.
    reasons: BTreeSet<String>,
}

/// One viewport that fills the canvas.
fn stage(look: Look, size: UVec2) -> Stage {
    let (width, height) = (f64::from(size.x), f64::from(size.y));
    Stage {
        size,
        pixel_ratio: 1.0,
        background: Rgb::BLACK,
        pending: Rgb::BLACK,
        lines: Rgb::BLACK,
        viewports: vec![Viewport {
            id: 1,
            look,
            x: 0.0,
            y: 0.0,
            width,
            height,
            background: Rgb::BLACK,
        }],
    }
}

#[cfg(test)]
mod tests {
    use lens_engine::Interface;

    use super::*;

    #[test]
    fn a_picture_that_is_damaged_once_is_drawn_until_it_is_the_same_twice() {
        // Where a picture has a 0, nothing has been drawn.
        let picture = |red: u8| {
            let pixels = vec![[red, 0, 0, if red == 0 { 0 } else { 255 }], [7, 7, 7, 255]];
            Picture::from_pixels(UVec2::new(2, 1), pixels).unwrap()
        };
        let draw = |pictures: &[u8]| {
            let mut left = pictures.iter().map(|red| picture(*red));
            let first = left.next().unwrap();
            let believed = confirmed(first, || left.next().context("one too many"));
            (believed.ok().map(|picture| picture.pixels()[0][0]), left.count())
        };
        assert_eq!(draw(&[1, 1, 1]), (Some(1), 1));
        assert_eq!(draw(&[9, 1, 1]), (Some(1), 0));
        assert_eq!(draw(&[1, 9, 1, 8, 8]), (Some(8), 0));
        assert_eq!(draw(&[1, 2, 1, 2, 1, 1]), (None, 1));
        assert_eq!(draw(&[0, 0, 0, 1, 1]), (Some(1), 0));
        assert_eq!(draw(&[0, 0, 0, 0, 0, 0]), (None, 1));
    }

    #[test]
    fn a_gpu_in_software_gets_as_much_memory_as_any_other() {
        let caps = |software| Caps {
            interface: Interface::Native,
            software,
            texture_edge: 8192,
            cube_edge: 2048,
            canvas: None,
            name: String::new(),
        };
        assert_eq!(limits(&caps(true), 4), limits(&caps(false), 4));
    }
}
