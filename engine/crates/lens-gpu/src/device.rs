//! Opens the GPU and watches over it.

use std::sync::{Arc, Mutex, PoisonError};

use thiserror::Error;

/// Why there is nothing to draw with.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum GpuError {
    /// There is no GPU, or it must not be used.
    #[error("there is no GPU to draw with: {0}")]
    NoAdapter(String),
    /// There is one, but it does not open.
    #[error("the GPU does not open: {0}")]
    NoDevice(String),
    /// Pixels could not be read back.
    #[error("the picture could not be read back: {0}")]
    ReadBack(String),
}

/// What stands between wgpu and the driver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Interface {
    /// The browser's `WebGPU`.
    WebGpu,
    /// The browser's `WebGL2`.
    WebGl,
    /// Metal, Vulkan or Direct3D.
    Native,
}

/// What the GPU can do, as far as it matters here.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Caps {
    /// How it is addressed.
    pub interface: Interface,
    /// Whether it is a program that imitates a GPU. Slices are fine, volumes are slow.
    pub software: bool,
    /// The longest edge of a 2D texture, and so of a canvas.
    pub texture_edge: u32,
    /// The longest edge of a 3D texture.
    pub cube_edge: u32,
    /// The format for the surface it was opened with. Never one that converts to sRGB:
    /// pictures already hold sRGB code values.
    pub canvas: Option<wgpu::TextureFormat>,
    /// Its name, for a bug report. Often empty in browsers.
    pub name: String,
}

/// An open GPU. Clones share it.
#[derive(Clone, Debug)]
pub struct Gpu {
    /// Creates textures, buffers and pipelines.
    pub device: wgpu::Device,
    /// Takes work.
    pub queue: wgpu::Queue,
    caps: Caps,
    health: Arc<Mutex<Health>>,
}

/// A command that the GPU did not carry out.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fault {
    /// Whether there was not enough memory. Otherwise it is a mistake in this crate.
    pub is_out_of_memory: bool,
    /// What the driver says.
    pub message: String,
}

#[derive(Debug, Default)]
struct Health {
    lost: Option<String>,
    fault: Option<Fault>,
}

impl Gpu {
    /// Opens the GPU that can draw to `surface`. `WebGL2` cannot open without one.
    ///
    /// # Errors
    /// When there is no GPU, or the browser refuses it.
    pub async fn open(
        instance: &wgpu::Instance,
        surface: Option<&wgpu::Surface<'_>>,
    ) -> Result<Self, GpuError> {
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: surface,
                ..Default::default()
            })
            .await
            .map_err(|e| GpuError::NoAdapter(e.to_string()))?;
        let info = adapter.get_info();
        let interface = match info.backend {
            wgpu::Backend::BrowserWebGpu => Interface::WebGpu,
            wgpu::Backend::Gl => Interface::WebGl,
            _ => Interface::Native,
        };
        // The same limits everywhere, so that what works on one GPU works on all. Only
        // sizes follow the hardware.
        let limits = wgpu::Limits::downlevel_webgl2_defaults()
            .using_resolution(adapter.limits())
            .using_alignment(adapter.limits());
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("lens"),
                required_limits: limits,
                ..Default::default()
            })
            .await
            .map_err(|e| GpuError::NoDevice(e.to_string()))?;

        let health = Arc::new(Mutex::new(Health::default()));
        let shared = Arc::clone(&health);
        device.set_device_lost_callback(move |reason, message| {
            let mut health = shared.lock().unwrap_or_else(PoisonError::into_inner);
            health.lost = Some(format!("{reason:?}: {message}"));
        });
        let shared = Arc::clone(&health);
        // Without a handler wgpu panics.
        device.on_uncaptured_error(Arc::new(move |error: wgpu::Error| {
            let mut health = shared.lock().unwrap_or_else(PoisonError::into_inner);
            health.fault.get_or_insert_with(|| Fault {
                is_out_of_memory: matches!(error, wgpu::Error::OutOfMemory { .. }),
                message: error.to_string(),
            });
        }));

        let limits = device.limits();
        let canvas = surface.and_then(|surface| {
            let formats = surface.get_capabilities(&adapter).formats;
            let plain = [wgpu::TextureFormat::Rgba8Unorm, wgpu::TextureFormat::Bgra8Unorm];
            formats.into_iter().find(|format| plain.contains(format))
        });
        let caps = Caps {
            interface,
            software: info.device_type == wgpu::DeviceType::Cpu,
            texture_edge: limits.max_texture_dimension_2d,
            cube_edge: limits.max_texture_dimension_3d,
            canvas,
            name: info.name,
        };
        Ok(Self { device, queue, caps, health })
    }

    /// What it can do.
    #[must_use]
    pub fn caps(&self) -> &Caps {
        &self.caps
    }

    /// Why the device is gone, if it is. Everything on it is lost, and only opening the
    /// GPU again helps.
    #[must_use]
    pub fn lost(&self) -> Option<String> {
        self.health.lock().unwrap_or_else(PoisonError::into_inner).lost.clone()
    }

    /// Notes that the device is gone, although it does not say so.
    pub(crate) fn lose(&self, reason: String) {
        let mut health = self.health.lock().unwrap_or_else(PoisonError::into_inner);
        health.lost.get_or_insert(reason);
    }

    /// The first complaint since the last call. There should never be one.
    #[must_use]
    pub fn take_fault(&self) -> Option<Fault> {
        self.health.lock().unwrap_or_else(PoisonError::into_inner).fault.take()
    }

    /// Lets finished work report back. To be called regularly: only `WebGPU` does it by itself,
    /// and not in every browser. Firefox [looked for finished work][1] ten times a second until
    /// the end of 2026, or when it was given something to do, be it nothing.
    ///
    /// [1]: https://bugzilla.mozilla.org/show_bug.cgi?id=1870699
    pub fn poll(&self) {
        if self.caps.interface == Interface::WebGpu {
            self.queue.submit([]);
        }
        // An error means that the device is lost, which `lost` reports.
        let _ = self.device.poll(wgpu::PollType::Poll);
    }
}
