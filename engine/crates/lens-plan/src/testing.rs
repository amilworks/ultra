//! Sources and views that several tests share.

use lens_core::{
    Axis, ChannelInfo, Level, LevelGeometry, Reduction, Semantics, SourceInfo, Space, VoxelType,
    Window,
    camera::Extent,
    color::Rgb,
    glam::{DVec2, DVec3, UVec2, UVec3},
    source::{ChunkShape, Registration},
    view::{Look, Stage, View, Viewport},
};

use crate::{loading::LoadLimits, planner::Limits};

/// Levels that halve every axis.
pub(crate) const ROUND: [UVec3; 4] =
    [UVec3::ONE, UVec3::splat(2), UVec3::splat(4), UVec3::splat(8)];

/// One channel of 16-bit samples in chunks of 64³, with averaged levels.
pub(crate) fn source(size: UVec3, factors: &[UVec3]) -> SourceInfo {
    let chunk = ChunkShape { x: 64, y: 64, z: 64, c: 1, t: 1 };
    SourceInfo {
        voxel: VoxelType::U16,
        exact: true,
        semantics: Semantics::Intensity,
        levels: factors
            .iter()
            .map(|&factor| Level {
                geometry: LevelGeometry::averaged(size, factor),
                chunk,
                container: None,
                across: [None; 3],
                reduction: if factor == UVec3::ONE { Reduction::None } else { Reduction::Mean },
                computed: false,
            })
            .collect(),
        registration: Registration::Declared,
        channels: vec![ChannelInfo::default()],
        times: 1,
        time_axis: None,
        is_film: false,
        space: Space::from_spacing(DVec3::ONE, None),
        no_data: None,
        initial_time: 0,
        initial_index: size / 2,
    }
}

/// The same, stored in tiles of single slices. The server computes the smaller levels, in boxes.
pub(crate) fn computed(size: UVec3, factors: &[UVec3]) -> SourceInfo {
    let mut info = source(size, factors);
    for (level, number) in info.levels.iter_mut().zip(0..) {
        level.computed = number > 0;
        let (edge, depth) = if level.computed { (128, 32) } else { (256, 1) };
        level.chunk = ChunkShape { x: edge, y: edge, z: depth, c: 1, t: 1 };
    }
    info
}

/// The same with level 0 once more in chunks for slices across x and y.
pub(crate) fn with_flat_chunks(mut info: SourceInfo) -> SourceInfo {
    let flat = |axis: Axis| {
        let mut edges = UVec3::splat(256);
        edges[axis.index()] = 8;
        let UVec3 { x, y, z } = edges.min(info.size());
        Some(ChunkShape { x, y, z, c: 1, t: 1 })
    };
    info.levels[0].across = [flat(Axis::X), flat(Axis::Y), None];
    info
}

/// A viewport on a screen with one device pixel per logical pixel.
pub(crate) fn extent(width: f64, height: f64) -> Extent {
    Extent { logical: DVec2::new(width, height), pixel_ratio: 1.0 }
}

/// What a small machine allows, with this many MiB for bricks.
pub(crate) fn limits(gpu_mib: u64) -> Limits {
    Limits {
        gpu_bytes: gpu_mib << 20,
        slices_bytes: None,
        texture_edge: 2048,
        cube_edge: 64,
        block_bytes: 2 << 20,
        loading: LoadLimits { jobs: 6, bytes: 16 << 20 },
    }
}

/// Viewports of 400 × 300 pixels side by side, showing the middle of a source.
pub(crate) fn look_at(info: &SourceInfo, looks: &[Look]) -> (View, Stage) {
    let mut view = View::first(info);
    for channel in &mut view.channels {
        channel.window = Some(Window::new(0.0, 100.0));
    }
    (view, stage(looks))
}

/// Viewports of 400 × 300 pixels side by side.
pub(crate) fn stage(looks: &[Look]) -> Stage {
    Stage {
        size: UVec2::new(400 * u32::try_from(looks.len()).unwrap(), 300),
        pixel_ratio: 1.0,
        background: Rgb::BLACK,
        pending: Rgb::BLACK,
        lines: Rgb([115, 223, 255]),
        viewports: looks
            .iter()
            .zip(0_u32..)
            .map(|(&look, id)| Viewport {
                id,
                look,
                x: f64::from(id) * 400.0,
                y: 0.0,
                width: 400.0,
                height: 300.0,
                background: Rgb::BLACK,
            })
            .collect(),
    }
}
