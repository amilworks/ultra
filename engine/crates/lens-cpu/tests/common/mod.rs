//! Data sets that are small enough to work out every pixel by hand.
#![expect(clippy::unwrap_used, reason = "a broken fixture should stop the test at once")]

use lens_core::{
    Axis, ChannelInfo, Level, LevelGeometry, Reduction, Semantics, SourceInfo, Space, VoxelType,
    Window,
    camera::Extent,
    glam::{DVec2, DVec3, UVec3},
    picture::Picture,
    source::{ChunkShape, Registration},
    view::{Camera, View},
};
use lens_cpu::{Samples, Shot};
use lens_testkit::{BACKGROUND, PENDING};

/// Codes 0 to 255 are grey levels 0 to 255.
pub(crate) const PLAIN: Window = Window { low: 0.0, high: 255.0 };

/// A sample.
#[derive(Clone, Copy, Debug)]
pub(crate) struct At {
    pub(crate) level: u32,
    pub(crate) time: u32,
    pub(crate) channel: u32,
    pub(crate) x: u32,
    pub(crate) y: u32,
    pub(crate) z: u32,
}

impl At {
    /// Its number along an axis.
    pub(crate) fn along(self, axis: Axis) -> u32 {
        [self.x, self.y, self.z][axis.index()]
    }
}

/// A source whose codes are computed. One that is not a number is a missing sample.
pub(crate) struct Data<F> {
    pub(crate) info: SourceInfo,
    code: F,
}

impl<F: Fn(At) -> f64> Samples for Data<F> {
    fn code(&self, level: u32, time: u32, channel: u32, index: UVec3) -> Option<f64> {
        let size = self.info.levels[level as usize].geometry.size;
        assert!(index.cmplt(size).all(), "{index} is outside of level {level}");
        let UVec3 { x, y, z } = index;
        Some((self.code)(At { level, time, channel, x, y, z }))
    }
}

impl<F: Fn(At) -> f64> Data<F> {
    /// One channel of floats with one level, samples 1 apart.
    pub(crate) fn new(size: [u32; 3], code: F) -> Self {
        let size = UVec3::from(size);
        let info = SourceInfo {
            voxel: VoxelType::F32,
            exact: true,
            semantics: Semantics::Intensity,
            levels: vec![level(LevelGeometry::base(size))],
            registration: Registration::Declared,
            channels: vec![ChannelInfo::default()],
            times: 1,
            time_axis: None,
            is_film: false,
            space: Space::default(),
            no_data: None,
            initial_time: 0,
            initial_index: size / 2,
        };
        Self { info, code }
    }

    /// Adds a coarser level: `base = scale · index + offset`.
    pub(crate) fn with_level(mut self, size: [u32; 3], scale: [f64; 3], offset: [f64; 3]) -> Self {
        let (scale, offset) = (DVec3::from(scale), DVec3::from(offset));
        self.info.levels.push(level(LevelGeometry { size: size.into(), scale, offset }));
        self
    }

    /// Adds a level that averages blocks of this size.
    pub(crate) fn with_averages(mut self, factor: [u32; 3]) -> Self {
        let size = self.info.size();
        self.info.levels.push(level(LevelGeometry::averaged(size, factor.into())));
        self
    }

    pub(crate) fn with_channels(mut self, count: usize) -> Self {
        self.info.channels = vec![ChannelInfo::default(); count];
        self
    }

    pub(crate) fn with_spacing(mut self, spacing: [f64; 3]) -> Self {
        self.info.space = Space::from_spacing(spacing.into(), None);
        self
    }

    pub(crate) fn labels(mut self) -> Self {
        self.info.semantics = Semantics::Labels;
        self.info.voxel = VoxelType::U32;
        self
    }

    /// The picture on `width × height` pixels.
    pub(crate) fn draw(&self, view: &View, camera: Camera, size: [u32; 2], level: u32) -> Picture {
        let size = size.map(f64::from);
        let extent = Extent { logical: DVec2::from(size), pixel_ratio: 1.0 };
        self.info.validate().unwrap();
        let (info, samples, background, pending) = (&self.info, self, BACKGROUND, PENDING);
        Shot { info, samples, view, camera: &camera, extent, level, background, pending }.render()
    }
}

fn level(geometry: LevelGeometry) -> Level {
    let chunk = ChunkShape { x: 64, y: 64, z: 64, c: 1, t: 1 };
    Level {
        geometry,
        chunk,
        container: None,
        across: [None; 3],
        reduction: Reduction::Unknown,
        computed: false,
    }
}

/// The grey level of a pixel, `None` where there is no value or no data.
pub(crate) fn grey(picture: &Picture, x: u32, y: u32) -> Option<u8> {
    let [r, g, b, a] = picture.get(x, y).unwrap();
    assert_eq!(a, 255);
    if [BACKGROUND.0, PENDING.0].contains(&[r, g, b]) {
        return None;
    }
    assert!(r == g && g == b, "({x}, {y}) is not grey: {r} {g} {b}");
    Some(r)
}

/// The grey levels of a row of pixels, `None` where there is no value or no data.
pub(crate) fn row(picture: &Picture, y: u32) -> Vec<Option<u8>> {
    (0..picture.size().x).map(|x| grey(picture, x, y)).collect()
}

/// The colour of a pixel.
pub(crate) fn color(picture: &Picture, x: u32, y: u32) -> [u8; 3] {
    let [r, g, b, _] = picture.get(x, y).unwrap();
    [r, g, b]
}
