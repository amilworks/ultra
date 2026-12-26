//! Keeps one picture per viewport and puts them together.

use std::collections::BTreeMap;

use lens_core::{
    BrickShape,
    glam::{UVec2, UVec3},
};
use lens_plan::{
    frame::{AtlasSpec, Frame, Pass, Rect},
    pacing::Stroke,
};

use crate::{
    Gpu, Reading,
    atlas::Atlas,
    canvas::{Canvas, Placed, Target},
    compiler::{Compiler, Preparation, Waiting},
    picture::Sheet,
    programs::{Inputs, Programs, fill},
};

/// Draws frames.
#[derive(Debug)]
pub struct Renderer {
    gpu: Gpu,
    atlas: Option<Atlas>,
    layers: BTreeMap<u32, Layer>,
    programs: Programs,
    canvas: Canvas,
    /// A pixel on its way back, which shows whether the GPU still draws.
    proof: Option<Reading>,
}

/// The pictures of one viewport.
#[derive(Debug, Default)]
struct Layer {
    /// The one that is shown.
    shown: Option<Sheet>,
    /// The exact one while it is drawn piece by piece. Between pictures it holds an old
    /// one, whose memory is used again.
    growing: Option<Sheet>,
    /// `None` until something is drawn.
    inputs: Option<Inputs>,
}

impl Layer {
    /// A sheet of this size to replace the shown picture.
    fn fresh(&mut self, gpu: &Gpu, size: UVec2) -> &Sheet {
        let fits = |sheet: &Option<Sheet>| sheet.as_ref().is_some_and(|s| s.size == size);
        if !fits(&self.shown) && fits(&self.growing) {
            std::mem::swap(&mut self.shown, &mut self.growing);
        }
        sheet_of(&mut self.shown, gpu, size)
    }
}

/// The sheet in `slot`, or a new one if that has another size.
fn sheet_of<'a>(slot: &'a mut Option<Sheet>, gpu: &Gpu, size: UVec2) -> &'a Sheet {
    let size = size.max(UVec2::ONE);
    let kept = slot.take().filter(|sheet| sheet.size == size);
    slot.insert(kept.unwrap_or_else(|| Sheet::new(gpu, size)))
}

impl Renderer {
    /// The most programs that a pass needs: one that draws its rays, and one that makes pixels of
    /// them.
    pub const PROGRAMS: usize = 2;

    /// A renderer with nothing to show.
    #[must_use]
    pub fn new(gpu: Gpu) -> Self {
        Self::with_compiler(gpu, Box::new(Waiting))
    }

    /// A renderer whose programs are compiled by the host.
    #[must_use]
    pub fn with_compiler(gpu: Gpu, compiler: Box<dyn Compiler>) -> Self {
        Self {
            atlas: None,
            layers: BTreeMap::new(),
            programs: Programs::new(&gpu, compiler),
            canvas: Canvas::new(&gpu),
            proof: None,
            gpu,
        }
    }

    /// The GPU it draws with.
    #[must_use]
    pub fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    /// Forgets all bricks and pictures, for another source.
    pub fn clear(&mut self) {
        self.atlas = None;
        self.layers.clear();
    }

    /// Creates the memory for bricks. An earlier one is gone, with all its bricks.
    pub fn create_atlas(&mut self, spec: AtlasSpec) {
        // The old one goes first, so that there is never memory for two.
        self.atlas = None;
        for inputs in self.layers.values_mut().filter_map(|layer| layer.inputs.as_mut()) {
            inputs.forget_atlas();
        }
        self.atlas = Some(Atlas::new(&self.gpu, spec));
    }

    /// Copies a brick to its place in the atlas. `bytes` is what a block holds for it: its
    /// samples and the ranges of its cells, [`BrickShape::bytes`] in all. They are changed on
    /// the way.
    pub fn upload(&mut self, origin: UVec3, brick: BrickShape, bytes: &mut [u8]) {
        if let Some(atlas) = &self.atlas {
            atlas.write(&self.gpu, origin, brick, bytes);
        }
    }

    /// Compiles the programs for a pass, if they are missing. Without a [`Compiler`] of the
    /// host that takes up to a second.
    pub fn prepare(&mut self, pass: &Pass) -> Preparation {
        let Self { gpu, atlas, programs, .. } = self;
        atlas.as_ref().map_or(Preparation::Ready, |atlas| programs.prepare(gpu, pass, atlas))
    }

    /// Whether programs that nobody needs yet may be [begun](Self::begin).
    #[must_use]
    pub fn may_begin(&self) -> bool {
        self.programs.may_begin()
    }

    /// Begins one of the [`PROGRAMS`](Self::PROGRAMS) of a pass that may be drawn later. Returns
    /// whether it is on its way. If not, it is there, or the pass does not need so many.
    pub fn begin(&mut self, pass: &Pass, which: usize) -> bool {
        let Self { gpu, atlas, programs, .. } = self;
        atlas.as_ref().is_some_and(|atlas| programs.begin(gpu, pass, which, atlas))
    }

    /// Whether no program has been compiled yet, and the first one will hold everything up.
    #[must_use]
    pub fn is_cold(&self) -> bool {
        self.programs.is_cold()
    }

    /// Whether [`prepare`](Self::prepare) returns only when the programs are there.
    #[must_use]
    pub fn waits_for_compiler(&self) -> bool {
        self.programs.are_waited_for()
    }

    /// Draws a stroke of a viewport's picture. Shown by the next [`show`](Self::show). The
    /// programs have to be [prepared](Self::prepare) if a [`Compiler`] of the host compiles them.
    pub fn draw(&mut self, stroke: &Stroke, pass: &Pass) {
        let Self { gpu, atlas, layers, programs, .. } = self;
        let layer = layers.entry(pass.id).or_default();
        let whole = [Rect { min: UVec2::ZERO, size: pass.rect.size }];
        let atlas = atlas.as_ref();
        match stroke {
            Stroke::Whole(_) => {
                layer.fresh(gpu, pass.rect.size);
                let Some(sheet) = &layer.shown else { return };
                programs.draw(gpu, pass, atlas, &mut layer.inputs, sheet, &whole, false);
            }
            Stroke::Piece { rects, first, .. } => {
                let sheet = sheet_of(&mut layer.growing, gpu, pass.rect.size);
                programs.draw(gpu, pass, atlas, &mut layer.inputs, sheet, rects, !first);
            }
        }
        if let Stroke::Piece { last: true, .. } = stroke {
            std::mem::swap(&mut layer.shown, &mut layer.growing);
        }
    }

    /// Calls `done` when the GPU has finished everything it was given so far.
    pub fn when_done(&self, done: impl FnOnce() + Send + 'static) {
        // With something of its own to wait for, the call takes the same way whether or not the
        // GPU has anything to do.
        self.gpu.queue.submit([]);
        self.gpu.queue.on_submitted_work_done(done);
    }

    /// Draws a pixel and starts to read it back. A system that takes the GPU away, because
    /// something took too long, does not always say so: from then on nothing is drawn, and
    /// everything is reported as done.
    pub fn check(&mut self) {
        let sheet = Sheet::canvas(&self.gpu, UVec2::ONE);
        fill(&self.gpu, &sheet, wgpu::LoadOp::Clear(wgpu::Color::WHITE));
        self.proof = Some(sheet.read(&self.gpu));
    }

    /// Whether the pixel of the last [`check`](Self::check) is still on its way. If it comes
    /// back empty, [`Gpu::lost`] says so from then on.
    pub fn is_checking(&mut self) -> bool {
        let Some(answer) = self.proof.as_mut().map(Reading::poll) else { return false };
        let Some(answer) = answer else { return true };
        self.proof = None;
        if let Err(error) = answer {
            self.gpu.lose(error.to_string());
        }
        false
    }

    /// Puts the present pictures on the target, with the frame's lines over them. The
    /// pictures of viewports that are no longer in the frame are forgotten.
    pub fn show(&mut self, frame: &Frame, target: Target<'_>) {
        self.layers.retain(|id, _| frame.passes.iter().any(|pass| pass.id == *id));
        let placed: Vec<Placed<'_>> = frame
            .passes
            .iter()
            .filter_map(|pass| {
                let sheet = self.layers.get(&pass.id)?.shown.as_ref()?;
                Some(Placed { rect: pass.rect, sheet })
            })
            .collect();
        self.canvas.draw(&self.gpu, target, frame, &placed);
    }

    /// The canvas as a picture, whether or not it is on a screen.
    pub fn capture(&mut self, frame: &Frame) -> Reading {
        let canvas = Sheet::canvas(&self.gpu, frame.size);
        let target = Target { view: &canvas.view, format: Sheet::CANVAS, size: canvas.size };
        self.show(frame, target);
        canvas.read(&self.gpu)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::gpu;

    #[test]
    fn a_gpu_that_draws_nothing_is_lost() {
        let mut renderer = Renderer::new(gpu());
        let gpu = renderer.gpu().clone();
        let wait = || gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        assert!(!renderer.is_checking());
        renderer.check();
        wait();
        assert!(!renderer.is_checking());
        assert_eq!(gpu.lost(), None);
        // Nobody has drawn this one.
        renderer.proof = Some(Sheet::canvas(&gpu, UVec2::ONE).read(&gpu));
        wait();
        assert!(!renderer.is_checking());
        assert!(gpu.lost().is_some_and(|reason| reason.contains("nothing was drawn")));
    }
}
