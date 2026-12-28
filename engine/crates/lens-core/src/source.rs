//! What the engine knows about a data set, whatever file format it came from.

use glam::{DVec3, UVec3};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::{
    color::Rgb,
    geometry::{Axis, LevelGeometry, Space},
    scale_bar::unit_symbol,
    tone::{ValueScale, Window},
    voxel::VoxelType,
};

/// What the numbers in a source mean. It decides how they may be resampled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Semantics {
    /// A measured quantity. May be interpolated and averaged.
    #[default]
    Intensity,
    /// Object identities. Never interpolated, never averaged; 0 is empty.
    Labels,
    /// A colour picture: three channels that are red, green and blue.
    Rgb,
}

/// Samples per chunk along every axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ChunkShape {
    /// Along x.
    pub x: u32,
    /// Along y.
    pub y: u32,
    /// Along z.
    pub z: u32,
    /// Channels in one chunk.
    pub c: u32,
    /// Time points in one chunk.
    pub t: u32,
}

/// How the samples of a level were made from finer ones. The interface says so next to a
/// picture, because a largest value among averages is not the largest value.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Reduction {
    /// The file does not say.
    #[default]
    Unknown,
    /// They were measured: this is the full resolution.
    None,
    /// Each is an average.
    Mean,
    /// Each is one of the finer ones.
    Sample,
    /// Each is the largest one it covers.
    Maximum,
    /// Each is the most frequent one it covers.
    Mode,
}

/// One resolution level.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Level {
    /// The grid and its place in level 0.
    pub geometry: LevelGeometry,
    /// The unit in which the file can be read.
    pub chunk: ChunkShape,
    /// What holds several chunks and arrives as a whole if most of them are needed. `None` if
    /// chunks have nothing to do with each other.
    pub container: Option<ChunkShape>,
    /// Chunks in which the same samples are there again for slices across x, y and z, flat along
    /// this axis. `None` if such a slice is cut from the others.
    #[serde(default)]
    pub across: [Option<ChunkShape>; 3],
    /// How its samples were made.
    #[serde(default)]
    pub reduction: Reduction,
    /// Whether the server computes it from a stack when somebody asks for a part. For a part of the
    /// coarsest one it reads the whole volume, and a slice of level 0 is little of that.
    #[serde(default)]
    pub computed: bool,
}

impl Level {
    /// The level in the chunks that slices across an axis are cut from. `None` is a volume.
    #[must_use]
    pub fn cut_across(&self, normal: Option<Axis>) -> Self {
        let own = normal.and_then(|axis| self.across[axis.index()]);
        own.map_or(*self, |chunk| Self { chunk, container: None, ..*self })
    }

    /// The most samples of a chunk along each axis.
    #[must_use]
    pub fn chunk_size(&self) -> UVec3 {
        let ChunkShape { x, y, z, .. } = self.chunk;
        UVec3::new(x, y, z).min(self.geometry.size).max(UVec3::ONE)
    }

    /// Chunks along each axis that hold samples from `first` to before `end`.
    #[must_use]
    pub fn chunks_touched(&self, first: UVec3, end: UVec3) -> UVec3 {
        let (chunk, end) = (self.chunk_size(), end.min(self.geometry.size));
        if first.cmpge(end).any() {
            return UVec3::ZERO;
        }
        (end - UVec3::ONE) / chunk - first / chunk + UVec3::ONE
    }

    /// How many samples these chunks have along each axis, without what lies outside the level.
    #[must_use]
    pub fn samples_touched(&self, first: UVec3, end: UVec3) -> UVec3 {
        let chunk = self.chunk_size();
        let rest = self.geometry.size.saturating_sub(first / chunk * chunk);
        self.chunks_touched(first, end).saturating_mul(chunk).min(rest)
    }
}

/// What the source says about one channel.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ChannelInfo {
    /// The name in the file, if it has one.
    pub name: Option<String>,
    /// The colour in the file, if it has one.
    pub color: Option<Rgb>,
    /// The display window in the file, in physical units. It always wins over a
    /// computed one.
    pub window: Option<Window>,
    /// Whether the file asks for the channel to be shown at first.
    pub active: Option<bool>,
    /// Whether the file asks for dark and bright to change places, as a scan does in which 0 is
    /// white.
    #[serde(default)]
    pub invert: bool,
    /// Codes to physical values.
    #[serde(default)]
    pub scale: ValueScale,
    /// The unit of the physical values, such as `HU`.
    pub unit: Option<String>,
}

/// The time axis.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TimeAxis {
    /// Time between points, in `unit`.
    pub step: f64,
    /// Such as `second`. `None` when the file gives none.
    pub unit: Option<String>,
}

/// How the levels' positions are known.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Registration {
    /// The file states where every level lies.
    #[default]
    Declared,
    /// The file does not say. The outer edges of all levels are assumed to
    /// coincide, which is right for averaged pyramids. The interface says so.
    Assumed,
}

/// A data set, ready to be planned and drawn.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SourceInfo {
    /// How samples arrive in bricks.
    pub voxel: VoxelType,
    /// Whether bricks hold the file's numbers exactly. False after a lossy
    /// conversion, such as from 64-bit floats.
    pub exact: bool,
    /// What the numbers mean.
    pub semantics: Semantics,
    /// Resolution levels, finest first. Never empty.
    pub levels: Vec<Level>,
    /// How the levels' positions are known.
    #[serde(default)]
    pub registration: Registration,
    /// One entry for every channel. Never empty.
    pub channels: Vec<ChannelInfo>,
    /// Number of time points, at least 1.
    pub times: u32,
    /// The time axis, if the file describes one.
    pub time_axis: Option<TimeAxis>,
    /// Whether the time points are the pictures of a video. A decoder makes them one after the other,
    /// and needs as long for a coarse one as for a fine one.
    #[serde(default)]
    pub is_film: bool,
    /// Physical space.
    pub space: Space,
    /// The code in the file that means "no data", besides non-finite floats. `None` if no sample
    /// can have it. Bricks have it as [`VoxelType::no_data`] says.
    pub no_data: Option<f64>,
    /// The time point shown first.
    pub initial_time: u32,
    /// The slice shown first along x, y and z.
    pub initial_index: UVec3,
}

/// A description that no view can be made of.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum SourceError {
    /// There is nothing to show.
    #[error("the source has no {0}")]
    Empty(&'static str),
    /// A level has an axis without samples.
    #[error("level {0} is empty")]
    EmptyLevel(usize),
    /// More levels than a renderer can address.
    #[error("the source has {0} levels, more than {max}", max = SourceInfo::MAX_LEVELS)]
    TooManyLevels(usize),
    /// More channels than anybody records. The description would fill the memory.
    #[error("the source has {0} channels, more than {max}", max = SourceInfo::MAX_CHANNELS)]
    TooManyChannels(usize),
    /// More time points than can be addressed.
    #[error("the source has {0} time points, more than {max}", max = SourceInfo::MAX_AXIS)]
    TooManyTimes(u32),
    /// An axis is too long to address.
    #[error("level {level} has {samples} samples on one axis, more than {max}", max = SourceInfo::MAX_AXIS)]
    AxisTooLong {
        /// The level.
        level: usize,
        /// Its longest axis.
        samples: u32,
    },
    /// A level is placed with numbers that are not usable.
    #[error("level {0} has no usable scale or offset")]
    LevelTransform(usize),
    /// Levels must go from fine to coarse.
    #[error("level {0} is finer than the level before it")]
    LevelOrder(usize),
    /// The affine cannot be inverted.
    #[error("the transform to world coordinates cannot be inverted")]
    Transform,
}

impl SourceInfo {
    /// The most levels a source may have. The longest axis, halved 15 times, has 512 samples.
    pub const MAX_LEVELS: usize = 16;
    /// The longest axis. Indices above 2^24 are no longer exact in `f32`.
    pub const MAX_AXIS: u32 = 1 << 24;
    /// The most channels a source may have.
    pub const MAX_CHANNELS: usize = 4096;

    /// Checks what every later step relies on.
    ///
    /// # Errors
    /// Returns the first rule that is broken.
    pub fn validate(&self) -> Result<(), SourceError> {
        if self.levels.is_empty() {
            return Err(SourceError::Empty("levels"));
        }
        if self.channels.is_empty() {
            return Err(SourceError::Empty("channels"));
        }
        if self.times == 0 {
            return Err(SourceError::Empty("time points"));
        }
        if self.levels.len() > Self::MAX_LEVELS {
            return Err(SourceError::TooManyLevels(self.levels.len()));
        }
        if self.channels.len() > Self::MAX_CHANNELS {
            return Err(SourceError::TooManyChannels(self.channels.len()));
        }
        if self.times > Self::MAX_AXIS {
            return Err(SourceError::TooManyTimes(self.times));
        }
        let mut previous = None;
        for (i, level) in self.levels.iter().enumerate() {
            let LevelGeometry { size, scale, offset } = level.geometry;
            if size.min_element() == 0 {
                return Err(SourceError::EmptyLevel(i));
            }
            if size.max_element() > Self::MAX_AXIS {
                return Err(SourceError::AxisTooLong { level: i, samples: size.max_element() });
            }
            if !scale.is_finite() || scale.min_element() <= 0.0 || !offset.is_finite() {
                return Err(SourceError::LevelTransform(i));
            }
            if previous.is_some_and(|p: DVec3| scale.cmplt(p * 0.999).any()) {
                return Err(SourceError::LevelOrder(i));
            }
            previous = Some(scale);
        }
        if self.space.is_usable() { Ok(()) } else { Err(SourceError::Transform) }
    }

    /// Samples per axis at full resolution.
    #[must_use]
    pub fn size(&self) -> UVec3 {
        self.levels.first().map_or(UVec3::ZERO, |level| level.geometry.size)
    }

    /// Whether a window can be chosen. Labels have none, and a photograph is shown as it is: one
    /// colour picture of 8 bits. With more bits, or in a stack or series, the colours are
    /// measurements. These seldom use the whole range, and would often be black.
    #[must_use]
    pub fn has_windows(&self) -> bool {
        match self.semantics {
            Semantics::Intensity => true,
            Semantics::Rgb => self.voxel != VoxelType::U8 || self.size().z > 1 || self.times > 1,
            Semantics::Labels => false,
        }
    }

    /// The physical values of a channel's smallest and largest code. Floats have no useful
    /// limits, and by custom run from 0 to 1.
    #[must_use]
    pub fn whole_range(&self, channel: u32) -> Window {
        let (low, high) = match self.voxel {
            VoxelType::F32 => (0.0, 1.0),
            voxel => voxel.code_range(),
        };
        let scale = self.channels.get(channel as usize).map_or_default(|channel| channel.scale);
        match (scale.physical(low), scale.physical(high)) {
            (Some(low), Some(high)) => Window::new(low, high),
            _ => Window::new(0.0, 1.0),
        }
    }

    /// What lengths in the space of the source are counted in, in its short form.
    ///
    /// A file without a unit is not given one. Its lengths count samples if it states no
    /// distances either, and otherwise units that only its author knows.
    #[must_use]
    pub fn length_unit(&self) -> &str {
        match self.space.unit.as_deref() {
            Some(unit) => unit_symbol(unit),
            None if !self.space.spacing().abs_diff_eq(DVec3::ONE, 1e-9) => "units",
            None if self.is_volume() => "voxels",
            None => "px",
        }
    }

    /// Whether there is more than one plane.
    #[must_use]
    pub fn is_volume(&self) -> bool {
        self.size().min_element() > 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn source() -> SourceInfo {
        let size = UVec3::new(100, 80, 10);
        let level = |factor: u32| Level {
            geometry: LevelGeometry::averaged(size, UVec3::new(factor, factor, 1)),
            chunk: ChunkShape { x: 64, y: 64, z: 1, c: 1, t: 1 },
            container: None,
            across: [None; 3],
            reduction: Reduction::default(),
            computed: false,
        };
        SourceInfo {
            voxel: VoxelType::U16,
            exact: true,
            semantics: Semantics::Intensity,
            levels: vec![level(1), level(2), level(4)],
            registration: Registration::Declared,
            channels: vec![ChannelInfo::default()],
            times: 1,
            time_axis: None,
            is_film: false,
            space: Space::default(),
            no_data: None,
            initial_time: 0,
            initial_index: UVec3::new(50, 40, 5),
        }
    }

    #[test]
    fn boxes_touch_whole_chunks() {
        let level = source().levels[0];
        let touched = |first: [u32; 3], end: [u32; 3]| {
            level.chunks_touched(first.into(), end.into()).to_array()
        };
        assert_eq!(level.chunk_size(), UVec3::new(64, 64, 1));
        assert_eq!(touched([0, 0, 0], [64, 64, 1]), [1, 1, 1]);
        assert_eq!(touched([63, 0, 2], [65, 64, 5]), [2, 1, 3]);
        assert_eq!(touched([0, 70, 0], [500, 500, 500]), [2, 1, 10], "the data ends there");
        assert_eq!(touched([0, 80, 0], [1, 90, 1]), [0, 0, 0]);
        let samples = |first: [u32; 3], end: [u32; 3]| {
            level.samples_touched(first.into(), end.into()).to_array()
        };
        assert_eq!(samples([63, 0, 2], [65, 64, 5]), [100, 64, 3]);
        assert_eq!(samples([70, 70, 9], [71, 71, 10]), [36, 16, 1], "only what is in the picture");
        assert_eq!(samples([0, 80, 0], [1, 90, 1]), [0, 0, 0]);
    }

    #[test]
    fn a_slice_is_cut_from_the_chunks_that_are_flat_across_its_axis() {
        let mut level = source().levels[0];
        let flat = ChunkShape { x: 8, y: 64, z: 10, c: 1, t: 1 };
        level.across[0] = Some(flat);
        level.container = Some(ChunkShape { z: 5, ..level.chunk });
        let across_x = level.cut_across(Some(Axis::X));
        assert_eq!((across_x.chunk, across_x.container), (flat, None));
        for others in [Some(Axis::Y), Some(Axis::Z), None] {
            assert_eq!(level.cut_across(others), level);
        }
    }

    #[test]
    fn a_plain_source_is_valid() {
        assert_eq!(source().validate(), Ok(()));
        assert!(source().is_volume());
    }

    #[test]
    fn broken_descriptions_name_the_rule() {
        let broken = |change: fn(&mut SourceInfo)| {
            let mut s = source();
            change(&mut s);
            s.validate().unwrap_err()
        };
        assert_eq!(broken(|s| s.levels.clear()), SourceError::Empty("levels"));
        assert_eq!(broken(|s| s.channels.clear()), SourceError::Empty("channels"));
        assert_eq!(broken(|s| s.times = 0), SourceError::Empty("time points"));
        assert_eq!(broken(|s| s.times = u32::MAX), SourceError::TooManyTimes(u32::MAX));
        assert_eq!(
            broken(|s| s.channels = vec![ChannelInfo::default(); 5000]),
            SourceError::TooManyChannels(5000)
        );
        assert_eq!(broken(|s| s.levels[1].geometry.size.y = 0), SourceError::EmptyLevel(1));
        assert_eq!(broken(|s| s.levels.swap(0, 2)), SourceError::LevelOrder(1));
        assert_eq!(
            broken(|s| s.levels[2].geometry.scale.x = f64::NAN),
            SourceError::LevelTransform(2)
        );
        assert_eq!(
            broken(|s| s.levels[2].geometry.scale = DVec3::ZERO),
            SourceError::LevelTransform(2)
        );
        assert_eq!(
            broken(|s| s.space.index_to_world.matrix3.x_axis = DVec3::ZERO),
            SourceError::Transform
        );
    }

    #[test]
    fn only_labels_and_photographs_have_no_window_to_choose() {
        let has = |semantics, voxel, slices, times| {
            let mut file = SourceInfo { semantics, voxel, times, ..source() };
            file.levels[0].geometry.size.z = slices;
            file.has_windows()
        };
        for (slices, times) in [(1, 1), (2, 1), (1, 2), (2, 2)] {
            assert!(has(Semantics::Intensity, VoxelType::U8, slices, times));
            assert!(has(Semantics::Rgb, VoxelType::U16, slices, times));
            assert!(!has(Semantics::Labels, VoxelType::U8, slices, times));
            let is_photograph = slices == 1 && times == 1;
            assert_eq!(has(Semantics::Rgb, VoxelType::U8, slices, times), !is_photograph);
        }
    }

    #[test]
    fn a_missing_unit_is_not_invented() {
        let mut file = source();
        assert_eq!(file.length_unit(), "voxels");
        file.levels[0].geometry.size.z = 1;
        assert_eq!(file.length_unit(), "px");
        file.space = Space::from_spacing(DVec3::new(0.45, 0.45, 3.0), None);
        assert_eq!(file.length_unit(), "units");
        file.space.unit = Some("micrometer".to_owned());
        assert_eq!(file.length_unit(), "µm");
    }

    #[test]
    fn descriptions_survive_json() {
        let text = serde_json::to_string(&source()).unwrap();
        assert_eq!(serde_json::from_str::<SourceInfo>(&text).unwrap(), source());
    }
}
