//! The picture metadata of OME-Zarr 0.1 to 0.6, brought into one form.
//!
//! Optional parts that make no sense are left out and noted, because a picture without a
//! scale bar is better than none. Nothing is filled in from the pixels.

use lens_core::{Reduction, color::Rgb};
use serde::Deserialize;
use serde_json::Value;

/// One picture, as its group describes it.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Image {
    pub(crate) name: Option<String>,
    /// One entry for every dimension of the arrays, or `None` if the file has none.
    pub(crate) axes: Option<Vec<AxisMeta>>,
    /// Finest first, as the file lists them.
    pub(crate) levels: Vec<LevelMeta>,
    pub(crate) channels: Vec<ChannelMeta>,
    pub(crate) first_time: Option<u32>,
    pub(crate) first_z: Option<u32>,
    /// The group says that its numbers name objects.
    pub(crate) is_labels: bool,
    /// How the levels after the first were made.
    pub(crate) reduction: Reduction,
    pub(crate) notes: Vec<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(default)]
pub(crate) struct AxisMeta {
    pub(crate) name: String,
    #[serde(rename = "type")]
    pub(crate) kind: Option<String>,
    pub(crate) unit: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct LevelMeta {
    /// Relative to the group.
    pub(crate) path: String,
    pub(crate) place: Option<Place>,
}

/// `world = scale · index + translation`, for each dimension.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Place {
    /// Empty until a scale is given, which means 1.
    pub(crate) scale: Vec<f64>,
    /// `None` if the file does not mention a translation.
    pub(crate) translation: Option<Vec<f64>>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct ChannelMeta {
    pub(crate) name: Option<String>,
    pub(crate) color: Option<Rgb>,
    pub(crate) window: Option<OmeroWindow>,
    pub(crate) active: Option<bool>,
    pub(crate) invert: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
pub(crate) struct OmeroWindow {
    pub(crate) start: f64,
    pub(crate) end: f64,
    #[serde(default)]
    pub(crate) max: Option<f64>,
}

impl Image {
    /// Reads the attributes of a group: the content of `.zattrs`, or `attributes` in
    /// `zarr.json`. `None` if the group holds no picture.
    pub(crate) fn parse(attributes: &Value) -> Option<Self> {
        // From version 0.5 on everything is below `ome`.
        let ome = attributes.get("ome").unwrap_or(attributes);
        let multiscale = ome.get("multiscales")?.as_array()?.first()?;
        let mut image = Self {
            name: text(multiscale, "name"),
            is_labels: ome.get("image-label").is_some(),
            reduction: reduction(multiscale),
            ..Self::default()
        };
        let datasets = multiscale.get("datasets")?.as_array()?;
        let systems = multiscale.get("coordinateSystems").and_then(Value::as_array);
        image.axes = match systems {
            Some(systems) => axes_of_system(systems, datasets),
            None => multiscale.get("axes").and_then(axes),
        };

        // Up to 0.5 these act on every level. From 0.6 on they lead to other coordinate
        // systems, while pictures are shown in their own.
        let mut common = list(multiscale, "coordinateTransformations");
        if systems.is_some() {
            for transform in common.drain(..) {
                image.note_ignored(transform);
            }
        }

        for dataset in datasets {
            let Some(path) = text(dataset, "path") else { continue };
            let mut place = Place::default();
            let mut transforms = list(dataset, "coordinateTransformations");
            let is_placed = !transforms.is_empty();
            transforms.extend(common.iter().copied());
            let mut usable = true;
            for transform in transforms {
                if !place.apply(transform, 0) {
                    image.note_ignored(transform);
                    usable = false;
                }
            }
            image.levels.push(LevelMeta { path, place: (usable && is_placed).then_some(place) });
        }
        // One level that cannot be placed says that the others may be wrong as well.
        if image.levels.iter().any(|level| level.place.is_none()) {
            for level in &mut image.levels {
                level.place = None;
            }
        }
        if let Some(omero) = ome.get("omero") {
            image.read_omero(omero);
        }
        Some(image)
    }

    fn note_ignored(&mut self, transform: &Value) {
        let kind = transform.get("type").and_then(Value::as_str).unwrap_or("unknown");
        if kind == "identity" {
            return;
        }
        let kind: String = kind.chars().filter(char::is_ascii_alphanumeric).take(24).collect();
        let note = format!("transform:ignored:{kind}");
        if !self.notes.contains(&note) {
            self.notes.push(note);
        }
    }

    fn read_omero(&mut self, omero: &Value) {
        let default = |key: &str| {
            let value = omero.get("rdefs")?.get(key)?.as_u64()?;
            u32::try_from(value).ok()
        };
        self.first_time = default("defaultT");
        self.first_z = default("defaultZ");
        let model = omero.get("rdefs").and_then(|settings| text(settings, "model"));
        let is_grey = model.is_some_and(|model| model.eq_ignore_ascii_case("greyscale"));
        self.channels = list(omero, "channels")
            .into_iter()
            .map(|channel| ChannelMeta {
                name: text(channel, "label"),
                color: text(channel, "color")
                    .filter(|_| !is_grey)
                    .and_then(|color| Rgb::try_from(color).ok())
                    .and_then(full_color),
                window: channel
                    .get("window")
                    .and_then(|window| OmeroWindow::deserialize(window).ok())
                    .filter(|window| {
                        window.start.is_finite()
                            && window.end.is_finite()
                            && window.start < window.end
                    }),
                active: channel.get("active").and_then(Value::as_bool),
                invert: channel.get("inverted").and_then(Value::as_bool).unwrap_or(false),
            })
            .collect();
    }
}

impl Place {
    /// Adds a transform that acts after the present ones. Returns false for a kind that
    /// does not keep the axes apart, or for numbers that cannot be used.
    fn apply(&mut self, transform: &Value, depth: usize) -> bool {
        let numbers = |key: &str| -> Option<Vec<f64>> {
            let values = transform.get(key)?.as_array()?;
            values.iter().map(|value| value.as_f64().filter(|v| v.is_finite())).collect()
        };
        match transform.get("type").and_then(Value::as_str) {
            Some("identity") => true,
            Some("scale") => {
                let Some(factors) = numbers("scale").filter(|s| s.iter().all(|&s| s > 0.0)) else {
                    return false;
                };
                multiply(&mut self.scale, &factors)
                    && self.translation.as_mut().is_none_or(|t| multiply(t, &factors))
            }
            Some("translation") => {
                let Some(shift) = numbers("translation") else { return false };
                let translation = self.translation.get_or_insert_with(|| vec![0.0; shift.len()]);
                if translation.len() != shift.len() {
                    return false;
                }
                for (value, shift) in translation.iter_mut().zip(shift) {
                    *value += shift;
                }
                true
            }
            Some("sequence") if depth < 4 => list(transform, "transformations")
                .into_iter()
                .all(|step| self.apply(step, depth + 1)),
            _ => false,
        }
    }
}

/// What a writer means by the color of a channel. Grey stands for a picture in grey, not for one
/// of half the brightness, and black for a color that nobody chose.
pub(crate) fn full_color(color: Rgb) -> Option<Rgb> {
    match color.0 {
        [0, 0, 0] => None,
        [red, green, blue] if red == green && green == blue => Some(Rgb([255; 3])),
        _ => Some(color),
    }
}

/// Multiplies element by element. An empty list stands for ones.
fn multiply(values: &mut Vec<f64>, factors: &[f64]) -> bool {
    if values.is_empty() {
        values.extend_from_slice(factors);
        return true;
    }
    for (value, factor) in values.iter_mut().zip(factors) {
        *value *= factor;
    }
    values.len() == factors.len()
}

/// How the file says that its coarser levels were made. There is no fixed list of names, so
/// this looks for the words that writers use.
fn reduction(multiscale: &Value) -> Reduction {
    const WORDS: [(Reduction, &[&str]); 4] = [
        (Reduction::Mode, &["mode", "majority", "label"]),
        (Reduction::Maximum, &["max"]),
        (
            Reduction::Mean,
            &["mean", "average", "gauss", "area", "bin_shrink", "linear", "cubic", "lanczos"],
        ),
        (Reduction::Sample, &["nearest", "simple", "subsampl", "stride", "decimat"]),
    ];
    let method = || multiscale.get("metadata").and_then(|metadata| text(metadata, "method"));
    let name = text(multiscale, "type").or_else(method).unwrap_or_default().to_ascii_lowercase();
    WORDS
        .into_iter()
        .find(|(_, words)| words.iter().any(|word| name.contains(word)))
        .map_or(Reduction::Unknown, |(reduction, _)| reduction)
}

fn text(value: &Value, key: &str) -> Option<String> {
    let text = value.get(key)?.as_str()?.trim();
    (!text.is_empty()).then(|| text.to_owned())
}

fn list<'a>(value: &'a Value, key: &str) -> Vec<&'a Value> {
    value.get(key).and_then(Value::as_array).map(|items| items.iter().collect()).unwrap_or_default()
}

/// Axes are objects since 0.4 and were plain names in 0.3.
fn axes(value: &Value) -> Option<Vec<AxisMeta>> {
    value
        .as_array()?
        .iter()
        .map(|axis| match axis.as_str() {
            Some(name) => Some(AxisMeta { name: name.to_owned(), ..AxisMeta::default() }),
            None => AxisMeta::deserialize(axis).ok(),
        })
        .collect()
}

/// The axes of the coordinate system that the levels are placed in.
fn axes_of_system(systems: &[Value], datasets: &[Value]) -> Option<Vec<AxisMeta>> {
    let target = datasets.first().and_then(|dataset| {
        let transform = list(dataset, "coordinateTransformations").into_iter().next()?;
        transform.get("output")?.get("name")?.as_str()
    });
    let named = |system: &&Value| system.get("name").and_then(Value::as_str) == target;
    let system = systems.iter().find(named).or_else(|| systems.first())?;
    axes(system.get("axes")?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn place(scale: &[f64], translation: Option<&[f64]>) -> Place {
        Place { scale: scale.to_vec(), translation: translation.map(<[f64]>::to_vec) }
    }

    /// Contract C41, with the numbers of the platform's own reader test.
    #[test]
    fn transforms_of_the_picture_act_after_those_of_the_level() {
        let image = Image::parse(&json!({"multiscales": [{
            "version": "0.4",
            "axes": [{"name": "y", "type": "space"}, {"name": "x", "type": "space"}],
            "datasets": [{"path": "0", "coordinateTransformations": [
                {"type": "scale", "scale": [2, 3]}, {"type": "translation", "translation": [5, 7]},
            ]}],
            "coordinateTransformations": [
                {"type": "scale", "scale": [10, 0.5]},
                {"type": "translation", "translation": [-1, 4]},
            ],
        }]}))
        .unwrap();
        let expected = place(&[20.0, 1.5], Some(&[49.0, 7.5]));
        assert_eq!(image.levels[0].place, Some(expected));
    }

    #[test]
    fn version_0_6_is_understood() {
        let system = |name: &str, unit: &str| {
            json!({"name": name, "axes": [
                {"name": "y", "type": "space", "unit": unit},
                {"name": "x", "type": "space", "unit": unit},
            ]})
        };
        let image = Image::parse(&json!({"ome": {"version": "0.6", "multiscales": [{
            "coordinateSystems": [system("atlas", "millimeter"), system("intrinsic", "micrometer")],
            "datasets": [
                {"path": "s0", "coordinateTransformations": [{
                    "type": "scale", "scale": [0.5, 0.5],
                    "input": {"path": "s0"}, "output": {"name": "intrinsic"},
                }]},
                {"path": "s1", "coordinateTransformations": [{
                    "type": "sequence",
                    "input": {"path": "s1"}, "output": {"name": "intrinsic"},
                    "transformations": [
                        {"type": "scale", "scale": [1.0, 1.0]},
                        {"type": "translation", "translation": [0.25, 0.25]},
                    ],
                }]},
            ],
            "coordinateTransformations": [
                {"type": "affine", "input": {"name": "intrinsic"}, "output": {"name": "atlas"}},
            ],
        }]}}))
        .unwrap();
        assert_eq!(image.axes.unwrap()[0].unit.as_deref(), Some("micrometer"));
        assert_eq!(image.levels[0].place, Some(place(&[0.5, 0.5], None)));
        assert_eq!(image.levels[1].place, Some(place(&[1.0, 1.0], Some(&[0.25, 0.25]))));
        assert_eq!(image.notes, ["transform:ignored:affine"]);
    }

    #[test]
    fn early_versions_had_names_only() {
        let image = Image::parse(&json!({"multiscales": [{
            "version": "0.3", "axes": ["z", "y", "x"], "datasets": [{"path": "a"}, {"path": "b"}],
        }]}))
        .unwrap();
        assert_eq!(image.axes.unwrap()[2].name, "x");
        assert!(image.levels.iter().all(|level| level.place.is_none()));
        let image = Image::parse(
            &json!({"multiscales": [{"version": "0.1", "datasets": [{"path": "0"}]}]}),
        );
        assert_eq!(image.unwrap().axes, None);
    }

    #[test]
    fn numbers_that_cannot_be_used_leave_every_level_unplaced() {
        let with = |second: Value| {
            Image::parse(&json!({"multiscales": [{
                "axes": ["y", "x"],
                "datasets": [
                    {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1, 1]}]},
                    {"path": "1", "coordinateTransformations": [second]},
                ],
            }]}))
            .unwrap()
        };
        for bad in [
            json!({"type": "scale", "scale": [0, 2]}),
            json!({"type": "scale", "scale": ["2", 2]}),
            json!({"type": "scale", "path": "elsewhere"}),
            json!({"type": "rotation", "rotation": [[0, 1], [1, 0]]}),
        ] {
            let image = with(bad);
            assert!(image.levels.iter().all(|level| level.place.is_none()));
            assert_eq!(image.notes.len(), 1);
        }
        assert!(with(json!({"type": "scale", "scale": [2, 2]})).notes.is_empty());
    }

    #[test]
    fn channel_settings_are_read_as_far_as_they_make_sense() {
        let image = Image::parse(&json!({
            "multiscales": [{"datasets": []}],
            "omero": {
                "rdefs": {"defaultT": 2, "defaultZ": 11},
                "channels": [
                    {"label": "DAPI", "color": "0000FF", "active": true, "inverted": true,
                     "window": {"start": 100, "end": 1500, "min": 0, "max": 65535}},
                    {"label": " ", "color": "blue", "window": {"start": 9, "end": 9}, "inverted": 1},
                    {"window": "none"},
                    {"window": {"start": 1, "end": 9, "min": "0", "max": 100}},
                ],
            },
        }))
        .unwrap();
        assert_eq!((image.first_time, image.first_z), (Some(2), Some(11)));
        let [first, second, third, fourth] = image.channels.as_slice() else { panic!() };
        assert_eq!(first.name.as_deref(), Some("DAPI"));
        assert_eq!(first.color, Some(Rgb([0, 0, 255])));
        assert_eq!(first.window.unwrap().end, 1500.0);
        assert_eq!((first.active, first.invert), (Some(true), true));
        assert_eq!((second, third), (&ChannelMeta::default(), &ChannelMeta::default()));
        // Nothing needs `min`, so it may be anything.
        assert_eq!(fourth.window.unwrap().max, Some(100.0));
    }

    #[test]
    fn grey_is_no_darker_than_white() {
        let colors = |model: &str, colors: &[&str]| -> Vec<Option<Rgb>> {
            let channels: Value = colors.iter().map(|color| json!({"color": color})).collect();
            let image = Image::parse(&json!({
                "multiscales": [{"datasets": []}],
                "omero": {"rdefs": {"model": model}, "channels": channels},
            }));
            image.unwrap().channels.iter().map(|channel| channel.color).collect()
        };
        assert_eq!(colors("greyscale", &["808080"]), [None], "bioformats2raw");
        assert_eq!(colors("greyscale", &["FF0000"]), [None]);
        let white = Some(Rgb([255; 3]));
        assert_eq!(
            colors("color", &["808080", "FFFFFF", "000000", "800000"]),
            [white, white, None, Some(Rgb([128, 0, 0]))]
        );
    }

    #[test]
    fn how_levels_were_made_is_read_from_the_words_of_known_writers() {
        let of = |kind: Value, method: Value| {
            let image = json!({"multiscales": [{
                "datasets": [], "type": kind, "metadata": {"method": method},
            }]});
            Image::parse(&image).unwrap().reduction
        };
        assert_eq!(of(json!("Simple"), json!(null)), Reduction::Sample, "bioformats2raw");
        assert_eq!(of(json!("gaussian"), json!("skimage")), Reduction::Mean);
        assert_eq!(of(json!(null), json!("ome_zarr.scale.Scaler.nearest")), Reduction::Sample);
        assert_eq!(of(json!("itkwasm_bin_shrink"), json!(null)), Reduction::Mean);
        assert_eq!(of(json!("mode"), json!(null)), Reduction::Mode);
        for unknown in [json!("laplacian"), json!("downsample"), json!(7), json!(null)] {
            assert_eq!(of(unknown, json!(null)), Reduction::Unknown);
        }
    }

    #[test]
    fn a_group_without_a_picture_is_none() {
        assert_eq!(Image::parse(&json!({"bioformats2raw.layout": 3})), None);
        assert_eq!(Image::parse(&json!({"multiscales": []})), None);
        assert_eq!(Image::parse(&json!({"multiscales": 7})), None);
        assert_eq!(Image::parse(&json!(null)), None);
    }
}
