//! The exported class.

use js_sys::{Float64Array, Uint8Array};
use lens_core::{
    BrickStats,
    glam::{UVec2, uvec2},
    num,
};
use lens_engine::{
    BlockData, Clock, Engine, Gpu, Interface, JobId, Machine, Reading, Renderer, Target,
};
use serde::{Serialize, de::DeserializeOwned};
use wasm_bindgen::prelude::*;

#[cfg(feature = "webgpu")]
use crate::compiler::BackgroundCompiler;
use crate::message::{GpuDescription, TickMessage, Trouble};

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = performance)]
    fn now() -> f64;
}

/// Tells the console where a panic happened, before it ends the module.
#[wasm_bindgen(start)]
fn start() {
    std::panic::set_hook(Box::new(|info| {
        web_sys::console::error_1(&info.to_string().into());
    }));
}

/// Draws one canvas.
#[wasm_bindgen]
#[derive(Debug)]
pub struct LensRenderer {
    engine: Engine,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    /// Whether the surface has to be configured before it is drawn to.
    stale: bool,
    /// Whether the canvas does not show the latest pictures yet.
    behind: bool,
    reading: Option<Reading>,
}

/// Samples of a block that stay outside the module's memory until they are copied.
struct Samples(Uint8Array);

impl BlockData for Samples {
    fn copy(&self, start: usize, out: &mut [u8]) -> bool {
        let end = start.checked_add(out.len());
        let part = end.and_then(|end| Some((u32::try_from(start).ok()?, u32::try_from(end).ok()?)));
        match part {
            Some((start, end)) if end <= self.0.length() => {
                self.0.subarray(start, end).copy_to(out);
                true
            }
            _ => false,
        }
    }
}

/// Browsers compile programs in the background, but only for `WebGPU`.
#[cfg_attr(not(feature = "webgpu"), expect(unused_variables, reason = "all are waited for"))]
fn renderer(gpu: Gpu, may_compile_ahead: bool) -> Renderer {
    #[cfg(feature = "webgpu")]
    if let Some(device) = gpu.device.as_webgpu() {
        // A processor that also does the work of the GPU has enough to do.
        let may_begin = may_compile_ahead && !gpu.caps().software;
        let compiler = BackgroundCompiler::new(device.as_ref(), may_begin);
        return Renderer::with_compiler(gpu, Box::new(compiler));
    }
    Renderer::new(gpu)
}

fn parse<T: DeserializeOwned>(text: &str) -> Result<T, JsError> {
    serde_json::from_str(text).map_err(|e| JsError::new(&format!("not understood: {e}")))
}

fn text(value: &impl Serialize) -> Result<String, JsError> {
    serde_json::to_string(value).map_err(|e| JsError::new(&e.to_string()))
}

#[wasm_bindgen]
impl LensRenderer {
    /// Opens the GPU for a canvas. `machine` is JSON of the type `Machine`. `retreat` is
    /// how often the GPU was lost before; each time the renderer uses less memory.
    /// `may_compile_ahead` says whether programs may be compiled that nobody needs yet.
    ///
    /// # Errors
    /// When there is no GPU for this module.
    pub async fn open(
        canvas: web_sys::OffscreenCanvas,
        machine: String,
        retreat: u32,
        may_compile_ahead: bool,
    ) -> Result<Self, JsError> {
        let machine: Machine = parse(&machine)?;
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let surface = instance.create_surface(wgpu::SurfaceTarget::OffscreenCanvas(canvas))?;
        let gpu = Gpu::open(&instance, Some(&surface)).await?;
        let format = gpu.caps().canvas.ok_or_else(|| JsError::new("the canvas has no format"))?;
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: 1,
            height: 1,
            present_mode: wgpu::PresentMode::Fifo,
            desired_maximum_frame_latency: 2,
            alpha_mode: wgpu::CompositeAlphaMode::Opaque,
            view_formats: Vec::new(),
        };
        let limits = machine.limits(gpu.caps(), retreat);
        let engine = Engine::new(limits, Clock::new(now), renderer(gpu, may_compile_ahead));
        Ok(Self { engine, surface, config, stale: true, behind: false, reading: None })
    }

    /// The GPU, as JSON of the type `GpuDescription`.
    ///
    /// # Errors
    /// Never in practice.
    pub fn describe(&self) -> Result<String, JsError> {
        text(&GpuDescription::new(self.engine.renderer().gpu().caps()))
    }

    /// Forgets the source and empties the viewports.
    #[wasm_bindgen(js_name = closeSource)]
    pub fn close_source(&mut self) {
        self.engine.close();
    }

    /// Forgets the source. Its picture stays on the canvas until there is one of the next source,
    /// and for a quarter of a second at most.
    #[wasm_bindgen(js_name = leaveSource)]
    pub fn leave_source(&mut self) {
        self.engine.leave();
        // What the canvas does not show yet is not to be kept.
        self.behind = false;
    }

    /// Shows another source, given as JSON of the type `SourceInfo`.
    ///
    /// # Errors
    /// When the description contradicts itself.
    #[wasm_bindgen(js_name = openSource)]
    pub fn open_source(&mut self, info: &str) -> Result<(), JsError> {
        Ok(self.engine.open(parse(info)?)?)
    }

    /// Changes what is shown, given as JSON of the type `View`.
    ///
    /// # Errors
    /// When the text is not a view.
    #[wasm_bindgen(js_name = setView)]
    pub fn set_view(&mut self, view: &str) -> Result<(), JsError> {
        self.engine.set_view(&parse(view)?);
        Ok(())
    }

    /// Moves the camera of a viewport. `gesture` is JSON of the type `Gesture`.
    ///
    /// # Errors
    /// When the text is not a gesture.
    pub fn gesture(&mut self, viewport: u32, gesture: &str) -> Result<(), JsError> {
        self.engine.gesture(viewport, parse(gesture)?);
        Ok(())
    }

    /// The canvas and its viewports, given as JSON of the type `Stage`.
    ///
    /// # Errors
    /// When the text is not a stage.
    #[wasm_bindgen(js_name = setStage)]
    pub fn set_stage(&mut self, stage: &str) -> Result<(), JsError> {
        self.engine.set_stage(parse(stage)?);
        let size = self.engine.stage().size.max(UVec2::ONE);
        // The canvas is emptied when its size changes. That has to wait until there is a
        // picture to replace the old one.
        self.stale |= (self.config.width, self.config.height) != (size.x, size.y);
        (self.config.width, self.config.height) = (size.x, size.y);
        Ok(())
    }

    /// Hands over an answer of a data worker. The server has sent chunks with so many samples
    /// for it, and has begun after so many milliseconds.
    #[wasm_bindgen(js_name = blockArrived)]
    pub fn block_arrived(
        &mut self,
        job: u32,
        stats: &Float64Array,
        samples: Uint8Array,
        sent: f64,
        after_ms: Option<f64>,
    ) {
        let job = JobId(job.into());
        self.engine.sent(job, num::ceil_u32(sent).into(), after_ms);
        let numbers = stats.to_vec();
        let stats = numbers.as_chunks::<3>().0.iter().copied().map(BrickStats::from_numbers);
        self.engine.block_arrived(job, stats.collect(), Box::new(Samples(samples)));
    }

    /// A request has failed. `failure` is JSON of the type `Failure`.
    ///
    /// # Errors
    /// When the text is not a failure.
    #[wasm_bindgen(js_name = blockFailed)]
    pub fn block_failed(&mut self, job: u32, failure: &str) -> Result<(), JsError> {
        self.engine.block_failed(JobId(job.into()), parse(failure)?);
        Ok(())
    }

    /// A decoder is at work, although there is no block yet.
    pub fn alive(&mut self) {
        self.engine.alive();
    }

    /// Tries every failed request again.
    pub fn retry(&mut self) {
        self.engine.retry();
    }

    /// Does what is to be done now. Whoever waits for the exact pictures says so, and gets them
    /// sooner. Returns JSON of the type `TickMessage`.
    ///
    /// # Errors
    /// Never in practice.
    pub fn tick(&mut self, is_waited_for: bool) -> Result<String, JsError> {
        // If the worker was not free since the last tick, it hears the GPU only now.
        self.engine.listen();
        self.engine.hurry(is_waited_for);
        let mut tick = self.engine.tick();
        if tick.show || self.behind {
            self.behind = !self.show();
            if self.behind {
                tick.wake = Some(now());
            }
        }
        let gpu = self.engine.renderer().gpu();
        let trouble = gpu.lost().map(Trouble::Lost).or_else(|| gpu.take_fault().map(Trouble::from));
        text(&TickMessage::new(tick, trouble))
    }

    /// Lets the GPU report finished work. Call it as soon as the worker is free after a tick, and
    /// then again and again as long as it returns `true`; only `WebGL2` needs that.
    pub fn poll(&mut self) -> bool {
        self.engine.listen();
        self.engine.renderer().gpu().caps().interface == Interface::WebGl && self.engine.poll()
    }

    /// Puts the pictures on the canvas. Returns `false` if the canvas is not ready.
    fn show(&mut self) -> bool {
        use wgpu::CurrentSurfaceTexture::{Lost, Outdated, Suboptimal, Success};
        let gpu = self.engine.renderer().gpu().clone();
        for _ in 0..2 {
            if self.stale {
                self.surface.configure(&gpu.device, &self.config);
                self.stale = false;
            }
            match self.surface.get_current_texture() {
                Success(texture) | Suboptimal(texture) => {
                    let view = texture.texture.create_view(&wgpu::TextureViewDescriptor::default());
                    self.engine.show(Target {
                        view: &view,
                        format: self.config.format,
                        size: uvec2(self.config.width, self.config.height),
                    });
                    gpu.queue.present(texture);
                    return true;
                }
                Outdated | Lost => self.stale = true,
                _ => return false,
            }
        }
        false
    }

    /// Starts to read the canvas back, at its present size. Returns `false` if there is
    /// nothing to read.
    pub fn capture(&mut self) -> bool {
        self.reading = self.engine.capture();
        self.reading.is_some()
    }

    /// The pixels of a capture as red, green, blue, 255, or `undefined` as long as they
    /// are on their way. The canvas had `width` pixels per row when it was captured.
    ///
    /// # Errors
    /// When the GPU did not deliver.
    pub fn captured(&mut self) -> Result<Option<Capture>, JsError> {
        self.engine.renderer().gpu().poll();
        let Some(picture) = self.reading.as_mut().and_then(Reading::poll) else {
            return Ok(None);
        };
        self.reading = None;
        let picture = picture?;
        let pixels = Uint8Array::from(picture.pixels().as_flattened());
        Ok(Some(Capture { width: picture.size().x, height: picture.size().y, pixels }))
    }
}

/// Pixels that were read back.
#[wasm_bindgen]
#[derive(Debug)]
pub struct Capture {
    /// Pixels per row.
    #[wasm_bindgen(readonly)]
    pub width: u32,
    /// Rows.
    #[wasm_bindgen(readonly)]
    pub height: u32,
    pixels: Uint8Array,
}

#[wasm_bindgen]
impl Capture {
    /// Red, green, blue and 255 for every pixel.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn pixels(&self) -> Uint8Array {
        self.pixels.clone()
    }
}
