//! A picture, ready to be read: what it is, and where the chunks of each level are.

use std::{collections::BTreeMap, iter};

use lens_core::{
    ChannelInfo, Level, LevelGeometry, Reduction, Semantics, SourceError, SourceInfo, Space,
    SpaceFrame, ValueScale, VoxelType, Window,
    glam::{DAffine3, DMat3, DVec3, UVec3},
    names::are_red_green_and_blue,
    scale_bar::length_in_metres,
    source::{ChunkShape, Registration, TimeAxis},
};
use serde_json::Value;

use crate::{
    container::Cut,
    document::{AcrossFacts, ChannelFacts, Document, Facts, ImageRef},
    json,
    ngff::{AxisMeta, ChannelMeta, Image, LevelMeta, OmeroWindow, full_color},
    samples::can_have,
    zarr::{ArrayError, ArrayMeta, DataType, Division},
};

/// Why a file cannot be opened.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum OpenError {
    /// The document is of another kind, or newer than this reader.
    #[error("the document has the format {format:?}, version {version}")]
    Format {
        /// What it says it is.
        format: String,
        /// Its version.
        version: u32,
    },
    /// The group does not describe a picture.
    #[error("there is no picture at {0:?}")]
    NoImage(String),
    /// An array cannot be read.
    #[error("{path}: {error}")]
    Array {
        /// Its path in the store.
        path: String,
        /// The reason.
        error: ArrayError,
    },
    /// The axes do not make a picture.
    #[error("{0}")]
    Axes(String),
    /// The parts do not fit together.
    #[error(transparent)]
    Source(#[from] SourceError),
}

/// What an array dimension means.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Role {
    T,
    C,
    Z,
    Y,
    X,
    /// An axis with a single sample and no meaning to us.
    Fixed,
}

/// One resolution level in the store.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct LevelArray {
    /// Path of the array in the store, without a slash at the end.
    pub(crate) path: String,
    pub(crate) meta: ArrayMeta,
    /// The meaning of each dimension.
    pub(crate) roles: Vec<Role>,
}

/// A picture in a store.
#[derive(Clone, Debug)]
pub struct Dataset {
    info: SourceInfo,
    name: Option<String>,
    notes: Vec<String>,
    images: Vec<ImageRef>,
    moments: Option<Vec<f64>>,
    /// One for each level, and then those of [`Self::across`].
    pub(crate) arrays: Vec<LevelArray>,
    /// The numbers of the arrays with level 0 in chunks for slices across x, y and z.
    across: [Option<usize>; 3],
    /// How many time points could be read when the document was made.
    pub(crate) times_there: u32,
}

/// Chunks above this size are refused: a browser tab could not hold a few of them.
const MAX_CHUNK_BYTES: u64 = 512 << 20;

impl Dataset {
    /// Understands a document. Nothing is fetched.
    ///
    /// # Errors
    /// When the document describes no picture that can be shown.
    pub fn open(document: &Document) -> Result<Self, OpenError> {
        Self::open_with(document, Cut::USUAL)
    }

    /// The same with other rules for large chunks.
    pub(crate) fn open_with(document: &Document, cut: Cut) -> Result<Self, OpenError> {
        if document.format != Document::FORMAT || document.version > Document::VERSION {
            return Err(OpenError::Format {
                format: document.format.clone(),
                version: document.version,
            });
        }
        let facts = &document.ultra;
        let store = Store::new(&document.metadata, cut);
        let mut image = store
            .attributes(&document.image)
            .and_then(Image::parse)
            .ok_or_else(|| OpenError::NoImage(document.image.clone()))?;
        let mut notes = facts.notes.clone();
        notes.append(&mut image.notes);

        let mut levels = open_levels(&store, &document.image, &image, &mut notes)?;
        let Some((base, _)) = levels.first() else {
            return Err(OpenError::NoImage(document.image.clone()));
        };
        let count = |role| u32::try_from(base.size(role)).unwrap_or(u32::MAX);
        let (channels, times) = (count(Role::C), count(Role::T));
        if channels as usize > SourceInfo::MAX_CHANNELS {
            return Err(SourceError::TooManyChannels(channels as usize).into());
        }

        let channels = channel_infos(channels, facts, &image.channels, base.meta.data_type);
        let semantics =
            facts.semantics.unwrap_or_else(|| semantics(image.is_labels, base, &channels));
        if semantics == Semantics::Labels && image.reduction == Reduction::Mean {
            // The average of two labels is the label of something else.
            if levels.len() > 1 {
                notes.push("levels:averages".to_owned());
            }
            levels.truncate(1);
        }
        let Some((base, _)) = levels.first() else {
            return Err(OpenError::NoImage(document.image.clone()));
        };
        let (voxel, exact) = voxel_type(base.meta.data_type, semantics);
        if !exact {
            notes.push("values:converted".to_owned());
        }
        let (geometries, registration) = place_levels(&levels);
        if registration == Registration::Assumed && levels.len() > 1 {
            notes.push("levels:assumed".to_owned());
        }
        let space = space(facts, base, &levels, image.axes.as_deref(), &mut notes);
        if space.unit.is_none() {
            notes.push("space:none".to_owned());
        }
        let size = geometries.first().map_or(UVec3::ONE, |level| level.size);
        let first = UVec3::new(size.x / 2, size.y / 2, image.first_z.unwrap_or(size.z / 2));

        // Level 0 is what the others are computed from. A picture with one slice needs all of it
        // anyway, so it does not matter which levels are stored.
        let computed = facts.computed_from.filter(|_| size.min_element() > 1);
        let computed = computed.and_then(|first| image.levels.get(first.max(1) as usize..));
        let computed = computed.unwrap_or_default();

        let mut info = SourceInfo {
            voxel,
            exact,
            semantics,
            levels: geometries
                .iter()
                .zip(&levels)
                .zip(iter::once(Reduction::None).chain(iter::repeat(image.reduction)))
                .map(|((&geometry, (array, meta)), reduction)| Level {
                    geometry,
                    chunk: array.shape(array.meta.chunk()),
                    container: match array.meta.division {
                        Division::Container(_) => Some(array.shape(&array.meta.object)),
                        Division::None | Division::Shard(_) => None,
                    },
                    across: [None; 3],
                    reduction,
                    computed: computed.contains(meta),
                })
                .collect(),
            registration,
            channels,
            times,
            time_axis: time_axis(facts, base, &levels, image.axes.as_deref()),
            is_film: facts.video.is_some(),
            space,
            no_data: facts
                .no_data
                .map(|code| base.meta.data_type.no_data(code))
                .filter(|&code| can_have(base.meta.data_type, code)),
            initial_time: image.first_time.unwrap_or(0).min(times.max(1) - 1),
            initial_index: first.min(size - 1),
        };
        let mut arrays: Vec<LevelArray> = levels.into_iter().map(|(array, _)| array).collect();
        drop_useless_levels(&mut info, &mut arrays);
        let across = open_across(&store, document, &image, &mut info, &mut arrays);
        info.validate()?;
        notes.dedup();
        Ok(Self {
            info,
            name: facts.name.clone().or(image.name),
            notes,
            images: facts.images.clone(),
            moments: moments(facts, times),
            arrays,
            across,
            times_there: facts.preparing.map_or(u32::MAX, |preparing| preparing.times.max(1)),
        })
    }

    /// What the engine needs to know.
    #[must_use]
    pub fn info(&self) -> &SourceInfo {
        &self.info
    }

    /// The type of the samples in the file, in the words of Zarr 3, such as `uint16`. The
    /// engine may use another one.
    #[must_use]
    pub fn data_type(&self) -> &'static str {
        self.arrays.first().map_or("", |level| level.meta.data_type.name())
    }

    /// The number of the array that slices of a level across an axis are cut from. `None` is a
    /// volume.
    pub(crate) fn array(&self, level: u32, normal: Option<lens_core::Axis>) -> usize {
        let own = normal.filter(|_| level == 0).and_then(|axis| self.across[axis.index()]);
        own.unwrap_or(level as usize)
    }

    /// The level whose samples an array has.
    pub(crate) fn level(&self, array: u32) -> u32 {
        if (array as usize) < self.info.levels.len() { array } else { 0 }
    }

    /// A name to show, if the file has one.
    #[must_use]
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    /// Facts the interface discloses, as codes. `docs/wire.md` lists them.
    #[must_use]
    pub fn notes(&self) -> &[String] {
        &self.notes
    }

    /// When each time point begins, if the steps are not all alike.
    #[must_use]
    pub fn moments(&self) -> Option<&[f64]> {
        self.moments.as_deref()
    }

    /// The other pictures in the store.
    #[must_use]
    pub fn images(&self) -> &[ImageRef] {
        &self.images
    }
}

struct Store<'a> {
    /// The metadata files of the document. One that is no JSON is `null`.
    files: BTreeMap<&'a str, Value>,
    cut: Cut,
}

impl<'a> Store<'a> {
    fn new(files: &'a BTreeMap<String, String>, cut: Cut) -> Self {
        let files = files.iter();
        let files = files.map(|(path, text)| (&**path, json::parse(text).unwrap_or_default()));
        Self { files: files.collect(), cut }
    }

    fn file(&self, directory: &str, name: &str) -> Option<&Value> {
        self.files.get(&*join(directory, name))
    }

    fn attributes(&self, group: &str) -> Option<&Value> {
        match self.file(group, "zarr.json") {
            Some(json) => json.get("attributes"),
            None => self.file(group, ".zattrs"),
        }
    }

    fn array(&self, path: &str) -> Option<Result<ArrayMeta, OpenError>> {
        let json = self.file(path, "zarr.json").or_else(|| self.file(path, ".zarray"))?;
        Some(
            ArrayMeta::parse(json)
                .map_err(|error| OpenError::Array { path: path.to_owned(), error }),
        )
    }
}

/// Joins two paths inside the store.
fn join(directory: &str, name: &str) -> String {
    let parts = directory.split('/').chain(name.split('/'));
    parts.filter(|part| !part.is_empty() && *part != ".").collect::<Vec<_>>().join("/")
}

/// Reads the array of every level. Level 0 must be there and readable. A coarser level that
/// does not match it only makes loading slower, so it is left out.
fn open_levels<'a>(
    store: &Store<'_>,
    group: &str,
    image: &'a Image,
    notes: &mut Vec<String>,
) -> Result<Vec<(LevelArray, &'a LevelMeta)>, OpenError> {
    let mut levels: Vec<(LevelArray, &LevelMeta)> = Vec::new();
    for (number, level) in image.levels.iter().take(SourceInfo::MAX_LEVELS).enumerate() {
        let path = join(group, &level.path);
        let array = match store.array(&path) {
            Some(Ok(meta)) => open_array(path, meta, store.cut, image, notes),
            Some(Err(error)) => Err(error),
            None => Err(OpenError::NoImage(path)),
        };
        let Some((base, _)) = levels.first() else {
            levels.push((array?, level));
            continue;
        };
        match array {
            Ok(array) if array.matches(base) => levels.push((array, level)),
            _ => notes.push(format!("level:ignored:{number}")),
        }
    }
    Ok(levels)
}

fn open_array(
    path: String,
    mut meta: ArrayMeta,
    cut: Cut,
    image: &Image,
    notes: &mut Vec<String>,
) -> Result<LevelArray, OpenError> {
    let refuse = |text: String| {
        Err(OpenError::Array { path: path.clone(), error: ArrayError::Unsupported(text) })
    };
    if meta.chunk_bytes() > MAX_CHUNK_BYTES {
        return refuse(format!("a chunk of {} MB", meta.chunk_bytes() >> 20));
    }
    if let Some(&samples) = meta.shape.iter().find(|&&n| n > u64::from(SourceInfo::MAX_AXIS)) {
        return refuse(format!("an axis with {samples} samples"));
    }
    if meta.shape.contains(&0) {
        return refuse("an array without samples".to_owned());
    }
    let roles = roles(image.axes.as_deref(), &meta, notes)?;
    let is_in_plane = |dimension| matches!(roles.get(dimension), Some(Role::X | Role::Y));
    if let Some(piece) = cut.pieces(&meta, is_in_plane) {
        meta.division = Division::Container(piece);
    }
    Ok(LevelArray { path, meta, roles })
}

impl LevelArray {
    /// The dimension with this role.
    pub(crate) fn dimension(&self, role: Role) -> Option<usize> {
        self.roles.iter().position(|&r| r == role)
    }

    /// Samples along an axis; 1 if the array does not have it.
    pub(crate) fn size(&self, role: Role) -> u64 {
        self.dimension(role).and_then(|d| self.meta.shape.get(d)).copied().unwrap_or(1)
    }

    /// What a box with these samples along each dimension has along the axes.
    fn shape(&self, samples: &[u64]) -> ChunkShape {
        // A chunk at the edge is stored in full. What lies outside is of no use.
        let along = |role| {
            let samples = self.dimension(role).and_then(|d| samples.get(d)).copied();
            u32::try_from(samples.unwrap_or(1).min(self.size(role))).unwrap_or(u32::MAX)
        };
        ChunkShape {
            x: along(Role::X),
            y: along(Role::Y),
            z: along(Role::Z),
            c: along(Role::C),
            t: along(Role::T),
        }
    }

    fn matches(&self, base: &Self) -> bool {
        self.roles == base.roles
            && self.meta.data_type == base.meta.data_type
            && self.size(Role::C) == base.size(Role::C)
            && self.size(Role::T) == base.size(Role::T)
    }

    /// The numbers of x, y and z out of one number for every dimension.
    fn spatial(&self, numbers: &[f64], default: f64) -> DVec3 {
        let along =
            |role| self.dimension(role).and_then(|d| numbers.get(d)).copied().unwrap_or(default);
        DVec3::new(along(Role::X), along(Role::Y), along(Role::Z))
    }

    fn grid(&self) -> UVec3 {
        let along = |role| u32::try_from(self.size(role)).unwrap_or(u32::MAX);
        UVec3::new(along(Role::X), along(Role::Y), along(Role::Z))
    }
}

/// Finds out what each dimension means.
///
/// Names come first, because files with right names and wrong types exist. Types come
/// second. What is left is not guessed: an axis with one sample is ignored, another one is
/// shown as channels if there are none, and the interface says so.
fn roles(
    axes: Option<&[AxisMeta]>,
    meta: &ArrayMeta,
    notes: &mut Vec<String>,
) -> Result<Vec<Role>, OpenError> {
    let dimensions = meta.shape.len();
    let from_array: Option<Vec<AxisMeta>> = meta.names.as_ref().map(|names| {
        names.iter().map(|name| AxisMeta { name: name.clone(), kind: None, unit: None }).collect()
    });
    let axes = match (axes, &from_array) {
        (Some(axes), _) => axes,
        (None, Some(axes)) => axes,
        // The first versions knew only one order.
        (None, None) if dimensions == 5 => {
            return Ok(vec![Role::T, Role::C, Role::Z, Role::Y, Role::X]);
        }
        (None, None) => return Err(OpenError::Axes("the axes have no names".to_owned())),
    };
    if axes.len() != dimensions {
        return Err(OpenError::Axes(format!(
            "{} axes are described, the array has {dimensions}",
            axes.len()
        )));
    }

    let mut roles: Vec<Option<Role>> = axes
        .iter()
        .map(|axis| match axis.name.to_ascii_lowercase().as_str() {
            "t" | "time" => Some(Role::T),
            "c" | "ch" | "channel" | "channels" => Some(Role::C),
            "z" => Some(Role::Z),
            "y" => Some(Role::Y),
            "x" => Some(Role::X),
            _ => None,
        })
        .collect();
    for (kind, free) in [
        ("time", &[Role::T][..]),
        ("channel", &[Role::C][..]),
        ("space", &[Role::X, Role::Y, Role::Z][..]),
    ] {
        let mut free: Vec<Role> =
            free.iter().copied().filter(|role| !roles.contains(&Some(*role))).rev().collect();
        // The last spatial axis is x.
        for (role, axis) in roles.iter_mut().zip(axes).rev() {
            if role.is_none() && axis.kind.as_deref() == Some(kind) {
                *role = free.pop();
            }
        }
    }
    let mut out = Vec::with_capacity(dimensions);
    for ((role, axis), &size) in roles.iter().zip(axes).zip(&meta.shape) {
        out.push(match role {
            Some(role) => *role,
            None if size == 1 => Role::Fixed,
            None if !roles.contains(&Some(Role::C)) && !out.contains(&Role::C) => {
                notes.push("axis:as-channels".to_owned());
                Role::C
            }
            None => {
                return Err(OpenError::Axes(format!(
                    "the axis {:?} with {size} samples has no known meaning",
                    axis.name
                )));
            }
        });
    }
    for role in [Role::T, Role::C, Role::Z, Role::Y, Role::X] {
        if out.iter().filter(|&&r| r == role).count() > 1 {
            return Err(OpenError::Axes(format!("two axes mean {role:?}")));
        }
    }
    if !out.contains(&Role::X) || !out.contains(&Role::Y) {
        return Err(OpenError::Axes("a picture needs the axes x and y".to_owned()));
    }
    Ok(out)
}

/// What the numbers are, as far as the file lets on. No writer says that three channels are the
/// red, green and blue of a photograph. Those have 8 bits and one plane.
fn semantics(is_labels: bool, base: &LevelArray, channels: &[ChannelInfo]) -> Semantics {
    let data_type = base.meta.data_type;
    if is_labels && !data_type.is_float() {
        Semantics::Labels
    } else if data_type == DataType::U8
        && base.size(Role::Z) == 1
        && are_red_green_and_blue(channels)
    {
        Semantics::Rgb
    } else {
        Semantics::Intensity
    }
}

/// The type of the bricks, and whether it holds every number of the file exactly.
fn voxel_type(data_type: DataType, semantics: Semantics) -> (VoxelType, bool) {
    let labels = semantics == Semantics::Labels;
    match data_type {
        DataType::Bool | DataType::U8 => (VoxelType::U8, true),
        DataType::I8 | DataType::I16 => (VoxelType::I16, true),
        DataType::U16 => (VoxelType::U16, true),
        DataType::I32 | DataType::U32 if labels => (VoxelType::U32, true),
        DataType::I64 | DataType::U64 if labels => (VoxelType::U32, false),
        DataType::F16 | DataType::F32 => (VoxelType::F32, true),
        // Whole numbers above 2^24 are rounded.
        DataType::I32 | DataType::U32 | DataType::I64 | DataType::U64 | DataType::F64 => {
            (VoxelType::F32, false)
        }
    }
}

/// Places every level in the grid of level 0.
///
/// The transforms in the file decide. A file without translations does not say whether a
/// coarse sample is an average or a copy; averages are assumed, and the result says that it
/// is an assumption.
fn place_levels(levels: &[(LevelArray, &LevelMeta)]) -> (Vec<LevelGeometry>, Registration) {
    let Some((base, first)) = levels.first() else { return (Vec::new(), Registration::Assumed) };
    let base_size = base.grid();
    let scale_of = |array: &LevelArray, level: &LevelMeta| {
        level.place.as_ref().map(|place| array.spatial(&place.scale, 1.0))
    };
    let shift_of = |array: &LevelArray, level: &LevelMeta| {
        let shift = level.place.as_ref()?.translation.as_ref()?;
        Some(array.spatial(shift, 0.0))
    };
    let base_scale = scale_of(base, first);
    let base_shift = shift_of(base, first).unwrap_or(DVec3::ZERO);
    let has_shifts = levels.iter().any(|(array, level)| shift_of(array, level).is_some());

    // Some writers give every level the scale of the first one.
    let believable = |scale: DVec3, size: UVec3| {
        let covered = scale * size.as_dvec3();
        covered.cmpge(base_size.as_dvec3() * 0.6).all()
    };
    let declared: Option<Vec<DVec3>> = levels
        .iter()
        .map(|(array, level)| {
            let ratio = scale_of(array, level)? / base_scale?;
            believable(ratio, array.grid()).then_some(ratio)
        })
        .collect();

    let geometries = levels
        .iter()
        .enumerate()
        .map(|(i, (array, level))| {
            let size = array.grid();
            let from_sizes = || {
                DVec3::new(
                    reduction(base_size.x, size.x),
                    reduction(base_size.y, size.y),
                    reduction(base_size.z, size.z),
                )
            };
            let scale = declared
                .as_ref()
                .and_then(|scales| scales.get(i))
                .copied()
                .unwrap_or_else(from_sizes);
            let offset = match (&declared, base_scale) {
                (Some(_), Some(base_scale)) if has_shifts => {
                    (shift_of(array, level).unwrap_or(DVec3::ZERO) - base_shift) / base_scale
                }
                _ => (scale - 1.0) / 2.0,
            };
            LevelGeometry { size, scale, offset }
        })
        .collect();
    let registration = match declared {
        Some(_) if has_shifts => Registration::Declared,
        _ => Registration::Assumed,
    };
    (geometries, registration)
}

/// How many samples became one, judged by the sizes. Halving 1025 gives 512 or 513, and in
/// both cases the answer is 2.
fn reduction(full: u32, reduced: u32) -> f64 {
    let exact = f64::from(full) / f64::from(reduced.max(1));
    let whole = exact.round().max(1.0);
    let made = f64::from(full) / whole;
    let fits = (made.floor()..=made.ceil()).contains(&f64::from(reduced));
    if fits { whole } else { exact.max(1.0) }
}

/// Leaves out levels that are finer than the one before on some axis, which happens in
/// files that list two pyramids as one.
fn drop_useless_levels(info: &mut SourceInfo, arrays: &mut Vec<LevelArray>) {
    let mut previous: Option<DVec3> = None;
    let keep: Vec<bool> = info
        .levels
        .iter()
        .map(|level| {
            let scale = level.geometry.scale;
            let useful = previous
                .is_none_or(|p| scale.cmpge(p * 0.999).all() && scale.cmpgt(p * 1.001).any());
            if useful {
                previous = Some(scale);
            }
            useful
        })
        .collect();
    let mut kept = keep.iter();
    info.levels.retain(|_| kept.next().copied().unwrap_or(true));
    let mut kept = keep.iter();
    arrays.retain(|_| kept.next().copied().unwrap_or(true));
}

/// Opens the arrays with level 0 in chunks for slices across x and y, and returns their numbers.
/// Without one loading is only slower, so one that does not match level 0 is left out.
fn open_across(
    store: &Store<'_>,
    document: &Document,
    image: &Image,
    info: &mut SourceInfo,
    arrays: &mut Vec<LevelArray>,
) -> [Option<usize>; 3] {
    let open = |path: &str| {
        let path = join(&document.image, path);
        let meta = store.array(&path)?.ok()?;
        open_array(path, meta, store.cut, image, &mut Vec::new()).ok()
    };
    let AcrossFacts { x, y } = &document.ultra.across;
    let mut across = [None; 3];
    for (axis, path) in [x, y].into_iter().enumerate() {
        let Some(array) = path.as_deref().and_then(open) else { continue };
        let Some((base, level)) = arrays.first().zip(info.levels.first_mut()) else { continue };
        if array.matches(base) && array.grid() == base.grid() {
            level.across[axis] = Some(array.shape(array.meta.chunk()));
            across[axis] = Some(arrays.len());
            arrays.push(array);
        }
    }
    across
}

/// A spatial axis as the file describes it.
#[derive(Clone, Copy)]
struct Axis<'a> {
    name: char,
    samples: u64,
    /// How far apart they are.
    step: f64,
    unit: Option<&'a str>,
}

/// The unit that the axes share, and the factor that brings the numbers of each to it. `None` if
/// there is no such unit.
///
/// Files with a pixel size and no distance between planes are common. They state 1 without a
/// unit for it. Such planes are taken to be as close as the pixels are, and `notes` says so.
/// An axis with a single sample has no distances.
#[expect(clippy::float_cmp, reason = "the numbers are written by a program, not measured")]
fn common_unit(axes: [Axis<'_>; 3], notes: &mut Vec<String>) -> Option<(String, DVec3)> {
    let first = axes.iter().filter(|axis| axis.samples > 1).find_map(|axis| axis.unit)?;
    let factor = |axis: &Axis<'_>| match axis.unit? {
        unit if unit == first => Some(1.0),
        unit => Some(length_in_metres(unit)? / length_in_metres(first)?),
    };
    let factors = axes.map(|axis| factor(&axis));
    let known = axes.iter().zip(factors).filter_map(|(axis, factor)| Some(axis.step * factor?));
    let finest = known.fold(f64::INFINITY, f64::min);
    let mut all = [1.0; 3];
    for ((value, factor), axis) in all.iter_mut().zip(factors).zip(axes) {
        *value = match (factor, axis.unit) {
            (Some(factor), _) => factor,
            (None, Some(_)) if axis.samples > 1 => return None,
            _ if axis.step == 1.0 => finest,
            _ => 1.0,
        };
        if factor.is_none() && axis.samples > 1 {
            notes.push(format!("space:assumed:{}", axis.name));
        }
    }
    Some((first.to_owned(), DVec3::from(all)))
}

fn space(
    facts: &Facts,
    base: &LevelArray,
    levels: &[(LevelArray, &LevelMeta)],
    axes: Option<&[AxisMeta]>,
    notes: &mut Vec<String>,
) -> Space {
    if let Some(space) = &facts.space {
        let [a, b, c, tx, d, e, f, ty, g, h, i, tz] = space.index_to_world;
        let matrix = DMat3::from_cols_array(&[a, d, g, b, e, h, c, f, i]);
        let index_to_world = DAffine3::from_mat3_translation(matrix, DVec3::new(tx, ty, tz));
        let unit = space.unit.clone().filter(|unit| !unit.trim().is_empty());
        let space = Space { index_to_world, unit, frame: space.frame };
        if space.is_usable() {
            return space;
        }
    }
    let place = levels.first().and_then(|(_, level)| level.place.as_ref());
    let scale = place.map_or(DVec3::ONE, |place| base.spatial(&place.scale, 1.0));
    let shift = place
        .and_then(|place| place.translation.as_ref())
        .map_or(DVec3::ZERO, |shift| base.spatial(shift, 0.0));
    let axis = |name, role, step| Axis {
        name,
        samples: base.size(role),
        step,
        unit: base.dimension(role).and_then(|d| axes?.get(d)?.unit.as_deref()),
    };
    let described =
        [axis('x', Role::X, scale.x), axis('y', Role::Y, scale.y), axis('z', Role::Z, scale.z)];
    let (unit, factors) = match common_unit(described, notes) {
        Some((unit, factors)) => (Some(unit), factors),
        None => (None, DVec3::ONE),
    };
    let mut space = Space::from_spacing(scale * factors, unit);
    space.index_to_world.translation = shift * factors;
    space.frame = SpaceFrame::Image;
    space
}

fn time_axis(
    facts: &Facts,
    base: &LevelArray,
    levels: &[(LevelArray, &LevelMeta)],
    axes: Option<&[AxisMeta]>,
) -> Option<TimeAxis> {
    if let Some(time) = &facts.time {
        let usable = time.step.is_finite() && time.step > 0.0;
        return usable.then(|| TimeAxis { step: time.step, unit: time.unit.clone() });
    }
    let dimension = base.dimension(Role::T)?;
    let step = *levels.first()?.1.place.as_ref()?.scale.get(dimension)?;
    let unit = axes?.get(dimension)?.unit.clone();
    // A step of 1 without a unit is a writer's way to say nothing.
    unit.is_some().then_some(TimeAxis { step, unit })
}

/// One for every time point, and none before the one ahead of it. Others say nothing.
fn moments(facts: &Facts, times: u32) -> Option<Vec<f64>> {
    let moments = facts.time.as_ref()?.at.as_ref()?;
    let is_right = moments.len() == times as usize
        && moments.iter().all(|moment| moment.is_finite())
        && moments.is_sorted();
    is_right.then(|| moments.clone())
}

/// Whether a window is one that writers state for every file, without a look at the numbers. Two
/// are common: 0 to 255 for more than 8 bits, and 0 to 1 for whole numbers. Either would show
/// a white picture.
#[expect(clippy::float_cmp, reason = "the numbers are written by a program, not measured")]
fn says_nothing(window: &OmeroWindow, data_type: DataType) -> bool {
    let is_of_8_bits = window.start == 0.0 && window.end == 255.0 && window.max == Some(255.0);
    (is_of_8_bits && data_type.size() > 1)
        || (!data_type.is_float() && window.end - window.start <= 1.0)
}

fn channel_infos(
    count: u32,
    facts: &Facts,
    from_file: &[ChannelMeta],
    data_type: DataType,
) -> Vec<ChannelInfo> {
    let count = count as usize;
    // A list of the wrong length belongs to other channels.
    let facts: &[ChannelFacts] =
        facts.channels.as_deref().filter(|list| list.len() == count).unwrap_or_default();
    let from_file = if from_file.len() == count { from_file } else { &[] };
    (0..count)
        .map(|i| {
            let fact = facts.get(i).cloned().unwrap_or_default();
            let file = from_file.get(i).cloned().unwrap_or_default();
            let scale = ValueScale::new(fact.slope.unwrap_or(1.0), fact.intercept.unwrap_or(0.0))
                .unwrap_or_default();
            let stated = fact.window.filter(|w| w.iter().all(|v| v.is_finite()));
            let in_file = file.window.filter(|window| !says_nothing(window, data_type));
            let window = match (stated, in_file) {
                (Some([low, high]), _) => Some(Window::new(low, high)),
                (None, Some(w)) => scale
                    .physical(w.start)
                    .zip(scale.physical(w.end))
                    .map(|(low, high)| Window::new(low, high)),
                (None, None) => None,
            };
            ChannelInfo {
                name: fact.name.or(file.name),
                color: fact.color.and_then(full_color).or(file.color),
                window,
                active: fact.active.or(file.active),
                invert: fact.inverted.unwrap_or(file.invert),
                scale,
                unit: fact.unit,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests;
