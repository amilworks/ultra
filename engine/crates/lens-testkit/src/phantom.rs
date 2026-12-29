//! Data sets whose samples are computed.

use lens_core::{
    BlockRequest, BrickKey, BrickShape, BrickStats, ChannelInfo, Level, LevelGeometry, Reduction,
    Semantics, SourceInfo, Space, VoxelType, cells,
    color::label_of,
    glam::{DVec3, UVec3},
    num, pyramid,
    source::{ChunkShape, Registration},
    voxel::MISSING_F32,
};
use lens_cpu::Samples;

/// A sample to compute.
#[derive(Clone, Copy, Debug)]
pub struct At {
    /// Time point.
    pub time: u32,
    /// Channel.
    pub channel: u32,
    /// Position in level 0.
    pub index: UVec3,
    /// The same relative to the size: 0 at the first sample, 1 at the last.
    pub unit: DVec3,
}

/// How coarser levels are made.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Coarser {
    /// As Ultra writes them: averages of blocks, or the most frequent label.
    #[default]
    Reduce,
    /// Every n-th sample.
    Stride,
}

/// What kind of data set to make.
#[derive(Clone, Debug)]
pub struct Recipe {
    /// Samples along x, y and z.
    pub size: UVec3,
    /// The sample type. Computed values are rounded and limited to it.
    pub voxel: VoxelType,
    /// Channels.
    pub channels: u32,
    /// Time points.
    pub times: u32,
    /// Level-0 samples per sample, for every coarser level.
    pub factors: Vec<UVec3>,
    /// How coarser levels are made.
    pub coarser: Coarser,
    /// Physical space.
    pub space: Space,
    /// What the numbers mean.
    pub semantics: Semantics,
    /// A code for "no data". Not a number is always "no data", for integers it is stored as
    /// this code.
    pub no_data: Option<f64>,
    /// The chunks the data set pretends to have.
    pub chunk: UVec3,
    /// Those in which it has level 0 once more, for slices across x, y and z.
    pub across: [Option<UVec3>; 3],
}

impl Default for Recipe {
    fn default() -> Self {
        Self {
            size: UVec3::new(70, 50, 33),
            voxel: VoxelType::U8,
            channels: 1,
            times: 1,
            factors: Vec::new(),
            coarser: Coarser::Reduce,
            space: Space::default(),
            semantics: Semantics::Intensity,
            no_data: None,
            chunk: UVec3::splat(64),
            across: [None; 3],
        }
    }
}

/// A data set in memory.
#[derive(Clone, Debug)]
pub struct Phantom {
    /// Its description.
    pub info: SourceInfo,
    /// The samples of each level, by time, channel, z, y, x. Not a number without a value.
    levels: Vec<Vec<f64>>,
}

impl Phantom {
    /// Computes a data set.
    ///
    /// # Panics
    /// When the recipe makes no valid source.
    #[must_use]
    pub fn new(recipe: &Recipe, code: impl Fn(At) -> f64) -> Self {
        let size = recipe.size;
        let last = (size.as_dvec3() - 1.0).max(DVec3::ONE);
        let mut base = Vec::new();
        for time in 0..recipe.times {
            for channel in 0..recipe.channels {
                for index in positions(size) {
                    let unit = index.as_dvec3() / last;
                    base.push(stored(recipe, code(At { time, channel, index, unit })));
                }
            }
        }
        let mut geometries = vec![LevelGeometry::base(size)];
        let mut levels = vec![base];
        for &factor in &recipe.factors {
            let mut geometry = LevelGeometry::averaged(size, factor);
            if recipe.coarser == Coarser::Stride {
                geometry.offset = DVec3::ZERO;
            }
            levels.push(coarser(recipe, geometry.size, factor, levels.first().unwrap()));
            geometries.push(geometry);
        }
        let info = SourceInfo {
            voxel: recipe.voxel,
            exact: true,
            semantics: recipe.semantics,
            levels: geometries
                .into_iter()
                .enumerate()
                .map(|(number, geometry)| {
                    let limited = |chunk: UVec3| {
                        let UVec3 { x, y, z } = chunk.min(geometry.size);
                        ChunkShape { x, y, z, c: 1, t: 1 }
                    };
                    let is_base = |_: &UVec3| number == 0;
                    let across = recipe.across.map(|chunk| chunk.filter(is_base).map(limited));
                    let reduction = match (number, recipe.coarser, recipe.semantics) {
                        (0, ..) => Reduction::None,
                        (_, Coarser::Stride, _) => Reduction::Sample,
                        (_, Coarser::Reduce, Semantics::Labels) => Reduction::Mode,
                        (_, Coarser::Reduce, _) => Reduction::Mean,
                    };
                    Level {
                        geometry,
                        chunk: limited(recipe.chunk),
                        container: None,
                        across,
                        reduction,
                        computed: false,
                    }
                })
                .collect(),
            registration: Registration::Declared,
            channels: vec![ChannelInfo::default(); recipe.channels as usize],
            times: recipe.times,
            time_axis: None,
            is_film: false,
            space: recipe.space.clone(),
            no_data: recipe.no_data,
            initial_time: 0,
            initial_index: size / 2,
        };
        info.validate().expect("a valid recipe");
        Self { info, levels }
    }

    /// Smooth shapes with a bright core, a thin bright line, single bright samples and a
    /// ramp: something for every projection and every edge.
    #[must_use]
    pub fn shapes(recipe: &Recipe) -> Self {
        let (low, high) = match recipe.voxel {
            VoxelType::F32 => (-1.0, 3.0),
            VoxelType::I16 => (-1000.0, 3000.0),
            VoxelType::U16 => (0.0, 40_000.0),
            VoxelType::U8 | VoxelType::U32 => (0.0, 250.0),
        };
        let size = recipe.size.as_dvec3();
        let shorter = size.min_element().max(size.max_element() / 4.0);
        Self::new(recipe, |at| {
            let p = at.index.as_dvec3();
            let shift = f64::from(at.channel) * 0.17 + f64::from(at.time) * 0.09;
            let center = size * DVec3::new(0.4 + shift, 0.55 - shift / 2.0, 0.5);
            let distance = (p - center).length() / (shorter * 0.33);
            let ball = (1.35 - distance).clamp(0.0, 1.0) * 0.7;
            let line = (p.y - size.y * 0.25 - p.x * 0.3).abs() < 0.8
                && (p.z - (size.z * 0.3).floor()).abs() < 0.5;
            let place = (u64::from(at.index.x) << 42) ^ (u64::from(at.index.y) << 21);
            let place = place ^ u64::from(at.index.z) ^ (u64::from(at.channel) << 60);
            let mut dice = crate::Dice(place);
            let speck = if dice.chance(0.001) { 1.0 } else { 0.0 };
            let ramp = at.unit.x * 0.12 + dice.unit() * 0.04;
            let value = if line { 0.95_f64 } else { ball + ramp };
            low + (high - low) * value.max(speck).min(1.0)
        })
    }

    /// The code of a sample in level 0.
    #[must_use]
    pub fn at(&self, time: u32, channel: u32, index: UVec3) -> Option<f64> {
        self.code(0, time, channel, index)
    }

    /// One brick as a decoder delivers it. What lies outside the data is garbage, so that a
    /// renderer that reads it is found out.
    #[must_use]
    pub fn brick(&self, shape: BrickShape, key: BrickKey) -> (BrickStats, Vec<u8>) {
        let level = self.info.levels.get(key.level as usize).unwrap().geometry.size;
        let nothing = BrickStats { range: None, has_missing: false, absent: false, parts: 0 };
        let (mut brick, mut eighths) = (nothing, [nothing; 8]);
        let mut bytes = Vec::new();
        for stored in positions(shape.stored_size()) {
            let mut index = UVec3::from(key.coord) * shape.size();
            let mut eighth = 0;
            for (axis, step) in shape.order().into_iter().zip(stored.to_array()) {
                index[axis.index()] += step;
                eighth |= usize::from(step >= shape.size()[axis.index()] / 2) << axis.index();
            }
            if index.cmpge(level).any() {
                bytes.extend(self.garbage());
                continue;
            }
            let code = self.code(key.level, key.time, key.channel, index);
            for BrickStats { range, has_missing, .. } in [&mut brick, &mut eighths[eighth]] {
                match code {
                    None => *has_missing = true,
                    Some(code) => {
                        let around = |(low, high): (f64, f64)| (low.min(code), high.max(code));
                        *range = Some(range.map_or((code, code), around));
                    }
                }
            }
            self.write(code, MISSING_F32, &mut bytes);
        }
        if !shape.is_planar() {
            let parts = eighths.iter().enumerate();
            brick.parts = parts.map(|(part, stats)| u8::from(stats.is_stored()) << part).sum();
        }
        (brick, bytes)
    }

    /// A block as the reader delivers it: every brick, and the samples and cells of those
    /// that need memory.
    #[must_use]
    pub fn block(&self, request: &BlockRequest) -> (Vec<(BrickKey, BrickStats)>, Vec<u8>) {
        let level = self.info.levels.get(request.key.level as usize).unwrap().geometry.size;
        let channels = u32::try_from(self.info.channels.len()).unwrap();
        let grid = request.brick.grid(level);
        let mut bricks = Vec::new();
        let mut data = Vec::new();
        for key in request.shape.bricks_of(request.key, grid, channels, self.info.times) {
            let (stats, bytes) = self.brick(request.brick, key);
            if stats.is_stored() {
                data.extend(self.with_cells(request.brick, key, bytes));
            }
            bricks.push((key, stats));
        }
        (bricks, data)
    }

    /// Adds the ranges of its cells to the samples of a brick.
    #[must_use]
    pub fn with_cells(&self, shape: BrickShape, key: BrickKey, mut brick: Vec<u8>) -> Vec<u8> {
        let level = self.info.levels.get(key.level as usize).unwrap().geometry.size;
        let inside = (level - UVec3::from(key.coord) * shape.size()).min(shape.size());
        let inside = UVec3::from(shape.order().map(|axis| inside[axis.index()]));
        let samples = brick.len();
        brick.resize(usize::try_from(shape.bytes(self.info.voxel)).unwrap(), 0);
        let (samples, ranges) = brick.split_at_mut(samples);
        let voxel = self.info.voxel;
        let no_data = self.info.no_data.map(|code| voxel.no_data(code));
        assert!(cells::measure(shape, voxel, inside, no_data, samples, ranges));
        brick
    }

    /// A sample that stands for nothing. It lies beyond the end of the data.
    pub(crate) fn garbage(&self) -> &'static [u8] {
        [0xa5, 0x5a, 0xc3, 0x42].get(..self.info.voxel.size()).unwrap()
    }

    /// Adds a sample. `missing` is what a float without a value looks like.
    pub(crate) fn write(&self, code: Option<f64>, missing: f32, bytes: &mut Vec<u8>) {
        #![expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "the code was limited to the type when the phantom was made"
        )]
        let voxel = self.info.voxel;
        let no_data = self.info.no_data.map(|code| voxel.no_data(code));
        let whole = code.or(no_data).unwrap_or(0.0);
        match voxel {
            VoxelType::U8 => bytes.extend((whole as u8).to_le_bytes()),
            VoxelType::U16 => bytes.extend((whole as u16).to_le_bytes()),
            VoxelType::I16 => bytes.extend((whole as i16).to_le_bytes()),
            VoxelType::U32 => bytes.extend((whole as u32).to_le_bytes()),
            VoxelType::F32 => {
                bytes.extend(code.map_or(missing, num::narrow).to_le_bytes());
            }
        }
    }
}

impl Samples for Phantom {
    fn code(&self, level: u32, time: u32, channel: u32, index: UVec3) -> Option<f64> {
        let size = self.info.levels.get(level as usize)?.geometry.size;
        let samples = self.levels.get(level as usize)?;
        let set = time as usize * self.info.channels.len() + channel as usize;
        let place = (set * size.z as usize + index.z as usize) * size.y as usize;
        let place = (place + index.y as usize) * size.x as usize + index.x as usize;
        samples.get(place).copied().filter(|code| !code.is_nan())
    }
}

/// All positions in a box, x fastest.
pub(crate) fn positions(size: UVec3) -> impl Iterator<Item = UVec3> {
    (0..size.z).flat_map(move |z| {
        (0..size.y).flat_map(move |y| (0..size.x).map(move |x| UVec3::new(x, y, z)))
    })
}

/// The number that the sample type makes of a value.
fn stored(recipe: &Recipe, value: f64) -> f64 {
    if !value.is_finite() {
        return f64::NAN;
    }
    let (low, high) = recipe.voxel.code_range();
    let code = match recipe.voxel {
        VoxelType::F32 => f64::from(num::narrow(value)),
        _ => value.round().clamp(low, high),
    };
    let no_data = recipe.no_data.map(|code| recipe.voxel.no_data(code));
    if Some(code) == no_data { f64::NAN } else { code }
}

/// All time points and channels of a coarser level.
fn coarser(recipe: &Recipe, size: UVec3, factor: UVec3, base: &[f64]) -> Vec<f64> {
    let full = recipe.size;
    let per_set = usize::try_from(num::volume(full)).unwrap();
    let mut out = Vec::new();
    for set in base.chunks_exact(per_set) {
        let sample = |index: UVec3| {
            let place = (index.z as usize * full.y as usize + index.y as usize) * full.x as usize;
            set.get(place + index.x as usize).copied().unwrap()
        };
        for index in positions(size) {
            let first = index * factor;
            if recipe.coarser == Coarser::Stride {
                out.push(sample(first));
                continue;
            }
            let inside = positions(factor.min(full - first)).map(|step| sample(first + step));
            let code = if recipe.semantics == Semantics::Labels {
                let label = pyramid::most_frequent(inside.map(label_of));
                // One below 0 has kept its 32 bits.
                if recipe.voxel == VoxelType::I16 {
                    label.cast_signed().into()
                } else {
                    label.into()
                }
            } else {
                let codes = inside.map(|code| Some(code).filter(|code| !code.is_nan()));
                pyramid::average(recipe.voxel, codes).unwrap_or(f64::NAN)
            };
            // It can happen to be the code for "no data", and then says so.
            out.push(stored(recipe, code));
        }
    }
    out
}
