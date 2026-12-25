//! Views with plain settings.

use lens_core::{
    SourceInfo, Window,
    camera::Extent,
    color::{ColorMap, Rgb},
    geometry::Convention,
    glam::{DVec2, UVec2},
    view::{
        ChannelColor, ChannelView, Interpolation, Look, Mixing, Slab, Stage, View, Viewport,
        VolumeStyle,
    },
};

/// Shows every channel of a source: one in grey, several in plain colours.
#[must_use]
pub fn view(info: &SourceInfo, window: Window) -> View {
    let colors = [[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0]];
    let several = info.channels.len() > 1;
    View {
        time: info.initial_time,
        focus: info.initial_index.as_dvec3(),
        channels: (0..)
            .zip(&info.channels)
            .zip(colors.iter().cycle())
            .take(View::MAX_CHANNELS)
            .map(|((channel, _), color)| ChannelView {
                channel,
                window: Some(window),
                gamma: 1.0,
                invert: false,
                color: match several {
                    true => ChannelColor::Solid(Rgb(*color)),
                    false => ChannelColor::Map(ColorMap::Gray),
                },
            })
            .collect(),
        mixing: Mixing::Add,
        interpolation: Interpolation::Linear,
        convention: Convention::AsStored,
        slab: Slab::default(),
        volume: VolumeStyle::default(),
        crosshair: false,
    }
}

/// A background that no data has.
pub const BACKGROUND: Rgb = Rgb([9, 17, 33]);
/// A colour for places without a value that no data has either.
pub const PENDING: Rgb = Rgb([60, 20, 60]);
/// Another one, for what lies between viewports.
pub const BETWEEN: Rgb = Rgb([33, 60, 9]);

/// A viewport that fills a canvas of this size in device pixels.
#[must_use]
pub fn viewport(look: Look, size: UVec2, pixel_ratio: f64) -> Viewport {
    let DVec2 { x: width, y: height } = size.as_dvec2() / pixel_ratio;
    Viewport { id: 1, look, x: 0.0, y: 0.0, width, height, background: BACKGROUND }
}

/// A canvas with these viewports, one device pixel per logical pixel.
#[must_use]
pub fn stage(width: u32, height: u32, viewports: Vec<Viewport>) -> Stage {
    let size = UVec2::new(width, height);
    Stage {
        size,
        pixel_ratio: 1.0,
        background: BETWEEN,
        pending: PENDING,
        lines: Rgb::WHITE,
        viewports,
    }
}

/// A viewport of this size in device pixels.
#[must_use]
pub fn extent(width: f64, height: f64) -> Extent {
    Extent { logical: DVec2::new(width, height), pixel_ratio: 1.0 }
}
