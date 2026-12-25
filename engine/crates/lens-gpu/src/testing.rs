//! Helpers for the tests of this crate.

use lens_core::picture::Picture;

use crate::{Gpu, picture::Sheet};

/// A GPU of its own for each test.
pub(crate) fn gpu() -> Gpu {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    pollster::block_on(Gpu::open(&instance, None)).unwrap()
}

/// Puts a picture into GPU memory.
pub(crate) fn sheet(gpu: &Gpu, picture: &Picture) -> Sheet {
    let sheet = Sheet::new(gpu, picture.size());
    sheet.fill(gpu, picture);
    sheet
}

/// Reads a sheet and checks that the GPU had nothing to complain about.
pub(crate) fn read(gpu: &Gpu, sheet: &Sheet) -> Picture {
    let mut reading = sheet.read(gpu);
    gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    assert_eq!(gpu.take_fault(), None);
    reading.poll().unwrap().unwrap()
}
