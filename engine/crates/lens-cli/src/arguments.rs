//! The command line.

use std::path::PathBuf;

use clap::{
    Arg, ArgAction, ArgMatches, Command,
    builder::{PossibleValuesParser, TypedValueParser},
    error::ErrorKind,
    value_parser,
};
use lens_core::{
    Window,
    color::Rgb,
    glam::{DVec3, UVec2},
    view::{Look, VolumeMode},
};
use serde::de::DeserializeOwned;

/// The longest edge of a picture. A larger one could not be read back from every GPU in one
/// piece.
const MAX_EDGE: u32 = 8192;

/// What the program is asked to do.
#[derive(Debug)]
pub(crate) enum Task {
    Info(Info),
    Render(Render),
}

/// `lens info`
#[derive(Debug)]
pub(crate) struct Info {
    pub(crate) folder: PathBuf,
    /// The path of a picture in the store. "" is the store itself, or the first one in it.
    pub(crate) image: String,
    pub(crate) as_json: bool,
}

/// `lens render`
#[derive(Debug)]
pub(crate) struct Render {
    pub(crate) folder: PathBuf,
    pub(crate) picture: PathBuf,
    pub(crate) look: Look,
    pub(crate) size: UVec2,
    /// A file with a [`lens_core::view::View`] as JSON.
    pub(crate) view: Option<PathBuf>,
    pub(crate) time: Option<u32>,
    pub(crate) at: Option<DVec3>,
    /// If there are any, no other channel is shown.
    pub(crate) channels: Vec<Channel>,
    pub(crate) mode: Option<VolumeMode>,
    pub(crate) by_reference: bool,
    pub(crate) with_stats: bool,
}

/// A channel to show. What is left out stays as it is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Channel {
    pub(crate) number: u32,
    pub(crate) window: Option<Window>,
    pub(crate) color: Option<Rgb>,
}

/// Reads the command line. Ends the program if it makes no sense, or if it asks for help.
pub(crate) fn read() -> Task {
    let mut command = command();
    let matches = command.get_matches_mut();
    let mut wrong = |kind, message: &str| command.error(kind, message).exit();
    match matches.subcommand() {
        Some(("info", options)) => Task::Info(info(options)),
        Some(("render", options)) => {
            let render = render(options);
            if render.mode.is_some() && render.look != Look::Volume {
                wrong(ErrorKind::ArgumentConflict, "'--mode' needs '--look volume'");
            }
            Task::Render(render)
        }
        _ => wrong(ErrorKind::MissingSubcommand, "there is nothing to do"),
    }
}

fn command() -> Command {
    let folder = || {
        let help = "The folder of an OME-Zarr store, or of one of the pictures in it";
        Arg::new("folder").required(true).value_parser(value_parser!(PathBuf)).help(help)
    };
    let info = Command::new("info").about("Says what a store holds").args([
        folder(),
        option("image", "PATH", "The picture at this path in the store, if it holds several"),
        flag("json", "Everything that is known, as JSON"),
    ]);
    let render = Command::new("render")
        .about("Draws a picture")
        .after_help(
            "Without further options it shows what the interface shows first. A channel whose \
             file states no window gets one from its samples.",
        )
        .args([
            folder(),
            Arg::new("picture")
                .required(true)
                .value_parser(value_parser!(PathBuf))
                .help("The PNG file to write"),
            option("look", "LOOK", "The slice across z, y or x, or the volume")
                .value_parser(named::<Look>(&["z", "y", "x", "volume"]))
                .default_value("z"),
            option("size", "WIDTHxHEIGHT", "The size of the picture in pixels")
                .value_parser(size)
                .default_value("1024x768"),
            option("time", "NUMBER", "The time point, from 0").value_parser(value_parser!(u32)),
            option("at", "X,Y,Z", "The sample of level 0 that the slices go through, from 0")
                .value_parser(position),
            option("channel", "NUMBER[:LOW:HIGH][:#RRGGBB]", "Shows this channel, from 0")
                .long_help(
                    "Shows this channel, from 0, in this window and this colour. May be repeated. \
                     Channels that are not named are not shown.",
                )
                .value_parser(channel)
                .action(ArgAction::Append),
            option("mode", "MODE", "How the volume is drawn").value_parser(named::<VolumeMode>(&[
                "maximum",
                "mean",
                "composite",
                "surface",
            ])),
            option("view", "FILE", "A view of the engine as JSON. Other options change it")
                .value_parser(value_parser!(PathBuf)),
            flag("reference", "Draws with the slow renderer that defines the picture. No GPU"),
            flag("stats", "Prints times and amounts as JSON"),
        ]);
    Command::new("lens")
        .version(env!("CARGO_PKG_VERSION"))
        .about("Looks at an OME-Zarr folder and draws it as a PNG")
        .subcommand_required(true)
        .arg_required_else_help(true)
        .subcommands([info, render])
}

fn option(name: &'static str, value: &'static str, help: &'static str) -> Arg {
    Arg::new(name).long(name).value_name(value).help(help)
}

fn flag(name: &'static str, help: &'static str) -> Arg {
    Arg::new(name).long(name).action(ArgAction::SetTrue).help(help)
}

fn info(options: &ArgMatches) -> Info {
    Info {
        folder: one(options, "folder").unwrap_or_default(),
        image: one(options, "image").unwrap_or_default(),
        as_json: options.get_flag("json"),
    }
}

fn render(options: &ArgMatches) -> Render {
    Render {
        folder: one(options, "folder").unwrap_or_default(),
        picture: one(options, "picture").unwrap_or_default(),
        look: one(options, "look").unwrap_or(Look::Z),
        size: one(options, "size").unwrap_or_default(),
        view: one(options, "view"),
        time: one(options, "time"),
        at: one(options, "at"),
        channels: options.get_many("channel").into_iter().flatten().copied().collect(),
        mode: one(options, "mode"),
        by_reference: options.get_flag("reference"),
        with_stats: options.get_flag("stats"),
    }
}

fn one<T: Clone + Send + Sync + 'static>(options: &ArgMatches, name: &str) -> Option<T> {
    options.get_one(name).cloned()
}

/// A value by the name that it has in a view as JSON.
fn named<T: DeserializeOwned + Clone + Send + Sync + 'static>(
    names: &'static [&'static str],
) -> impl TypedValueParser<Value = T> {
    PossibleValuesParser::new(names).try_map(|name| serde_json::from_value(name.into()))
}

fn size(text: &str) -> Result<UVec2, String> {
    let edge = |text: &str| text.parse().ok().filter(|edge| (1..=MAX_EDGE).contains(edge));
    let edges = text.split_once('x').and_then(|(x, y)| edge(x).zip(edge(y)));
    let (x, y) =
        edges.ok_or_else(|| format!("it is two numbers from 1 to {MAX_EDGE}: 1024x768"))?;
    Ok(UVec2::new(x, y))
}

fn position(text: &str) -> Result<DVec3, String> {
    let numbers: Option<Vec<f64>> = text.split(',').map(number).collect();
    match numbers.as_deref() {
        Some(&[x, y, z]) => Ok(DVec3::new(x, y, z)),
        _ => Err("it is three numbers: 512,512,20".to_owned()),
    }
}

fn channel(text: &str) -> Result<Channel, String> {
    let wrong = || "it is a number, a window and a colour: 0, 0:100:4000 or 0:100:4000:#00ff00";
    let parts: Vec<&str> = text.split(':').collect();
    let (channel, window, color) = match parts.as_slice() {
        [channel] => (channel, None, None),
        [channel, color] if color.starts_with('#') => (channel, None, Some(color)),
        [channel, low, high] => (channel, Some((low, high)), None),
        [channel, low, high, color] => (channel, Some((low, high)), Some(color)),
        _ => return Err(wrong().to_owned()),
    };
    let window = window.map(|(low, high)| {
        // One that runs backwards is meant so: it exchanges dark and bright.
        number(low).zip(number(high)).map(|(low, high)| Window { low, high }).ok_or_else(wrong)
    });
    let color = color.map(|color| Rgb::try_from((*color).to_owned()));
    Ok(Channel {
        number: channel.parse().map_err(|_| wrong())?,
        window: window.transpose()?,
        color: color.transpose().map_err(|error| error.to_string())?,
    })
}

fn number(text: &str) -> Option<f64> {
    text.parse().ok().filter(|number: &f64| number.is_finite())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_channel_has_a_window_and_a_colour_if_they_are_named() {
        let window = Some(Window { low: -160.0, high: 240.5 });
        let color = Some(Rgb([0x1e, 0x90, 0xff]));
        for (text, window, color) in [
            ("7", None, None),
            ("7:#1e90ff", None, color),
            ("7:-160:240.5", window, None),
            ("7:-160:240.5:#1e90ff", window, color),
        ] {
            assert_eq!(channel(text), Ok(Channel { number: 7, window, color }), "{text}");
        }
        for text in ["", "a", "-1", "7:", "7:1", "7:1:", "7:1:nan", "7:1:2:3", "7:1:2:#1e90ff:"] {
            assert!(channel(text).is_err(), "{text}");
        }
    }

    #[test]
    fn sizes_and_positions_have_the_right_number_of_parts() {
        assert_eq!(size("1x8192"), Ok(UVec2::new(1, MAX_EDGE)));
        assert_eq!(position("0,1.5,-2"), Ok(DVec3::new(0.0, 1.5, -2.0)));
        for text in ["", "5", "5x", "0x5", "5x8193", "5x5x5", "-5x5", "5,5"] {
            assert!(size(text).is_err(), "{text}");
        }
        for text in ["", "1,2", "1,2,3,4", "1,2,", "1,2,inf", "1x2x3"] {
            assert!(position(text).is_err(), "{text}");
        }
    }

    #[test]
    fn the_command_line_is_put_together_correctly() {
        command().debug_assert();
        let line = "lens render a b --look volume --mode mean --channel 1 --channel 0 --stats";
        let matches = command().try_get_matches_from(line.split(' ')).unwrap();
        let options = render(matches.subcommand().unwrap().1);
        assert_eq!((options.look, options.mode), (Look::Volume, Some(VolumeMode::Mean)));
        assert_eq!(options.channels.iter().map(|c| c.number).collect::<Vec<_>>(), [1, 0]);
        assert_eq!(options.size, UVec2::new(1024, 768));
        assert!(options.with_stats && !options.by_reference);
    }
}
