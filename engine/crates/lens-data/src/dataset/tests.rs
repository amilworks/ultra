use lens_core::{
    color::Rgb,
    view::{ChannelColor, ChannelView},
};
use serde_json::json;

use super::*;

fn array_v2(shape: &[u64], chunks: &[u64], dtype: &str) -> Value {
    json!({
        "zarr_format": 2, "shape": shape, "chunks": chunks, "dtype": dtype,
        "compressor": null, "fill_value": 0, "filters": null, "order": "C",
        "dimension_separator": "/",
    })
}

fn document(attributes: Value, arrays: &[(&str, Value)], ultra: Value) -> Document {
    let mut metadata = BTreeMap::from([(".zattrs".to_owned(), attributes.to_string())]);
    metadata
        .extend(arrays.iter().map(|(path, json)| (format!("{path}/.zarray"), json.to_string())));
    serde_json::from_value(json!({
        "format": "ultra-lens", "version": 1, "store": "s/", "metadata": metadata, "ultra": ultra,
    }))
    .unwrap()
}

fn axes(names: &[(&str, &str, Option<&str>)]) -> Value {
    names
        .iter()
        .map(|(name, kind, unit)| json!({"name": name, "type": kind, "unit": unit}))
        .collect()
}

fn scale(numbers: &[f64]) -> Value {
    json!([{"type": "scale", "scale": numbers}])
}

const MICRO: Option<&str> = Some("micrometer");

/// A store as the platform has them: right names, wrong types, an 8-bit window on 16-bit
/// data, three time points per chunk, and a last level that is not exactly 16 times
/// smaller.
fn real_store() -> Document {
    document(
        json!({
            "multiscales": [{
                "version": "0.4",
                "axes": axes(&[
                    ("t", "channel", None), ("c", "space", None),
                    ("y", "space", MICRO), ("x", "space", MICRO),
                ]),
                "datasets": [
                    {"path": "0", "coordinateTransformations": scale(&[1.0, 1.0, 0.54167, 0.54167])},
                    {"path": "1", "coordinateTransformations": scale(&[1.0, 1.0, 8.6667, 8.6293])},
                ],
            }],
            "omero": {"channels": [
                {"label": "a", "window": {"min": 0, "max": 255, "start": 0, "end": 255}},
                {"label": "b", "window": {"min": 0, "max": 65535, "start": 90, "end": 1200}},
            ]},
        }),
        &[
            ("0", array_v2(&[21, 2, 1200, 1848], &[3, 1, 1200, 1848], "<u2")),
            ("1", array_v2(&[21, 2, 75, 116], &[3, 1, 75, 116], "<u2")),
        ],
        json!({}),
    )
}

#[test]
fn names_are_trusted_before_types() {
    let dataset = Dataset::open(&real_store()).unwrap();
    let info = dataset.info();
    assert_eq!((info.times, info.channels.len()), (21, 2));
    assert_eq!(info.size(), UVec3::new(1848, 1200, 1));
    assert_eq!(info.levels[0].chunk, ChunkShape { x: 1848, y: 1200, z: 1, c: 1, t: 3 });
    assert_eq!(info.space.unit.as_deref(), Some("micrometer"));
    assert!((info.space.spacing().x - 0.54167).abs() < 1e-12);
}

#[test]
fn levels_lie_where_the_file_says() {
    let dataset = Dataset::open(&real_store()).unwrap();
    let level = dataset.info().levels[1].geometry;
    assert!((level.scale.x - 8.6293 / 0.54167).abs() < 1e-9, "15.93, not 16");
    assert!((level.scale.y - 8.6667 / 0.54167).abs() < 1e-9);
    assert_eq!(level.scale.z, 1.0);
}

#[test]
fn an_8_bit_window_on_16_bit_data_is_not_believed() {
    let dataset = Dataset::open(&real_store()).unwrap();
    let [a, b] = dataset.info().channels.as_slice() else { panic!() };
    assert_eq!(a.window, None);
    assert_eq!(b.window, Some(Window::new(90.0, 1200.0)));
}

/// AICSImageIO states 0 to 1 for every channel, whatever is in it.
#[test]
fn a_window_from_0_to_1_is_believed_for_fractions_only() {
    let window = |dtype: &str, end: f64| {
        let attributes = json!({
            "multiscales": [{"axes": ["y", "x"], "datasets": [{"path": "0"}]}],
            "omero": {"channels": [{"window": {"min": 0, "max": end, "start": 0, "end": end}}]},
        });
        let arrays = [("0", array_v2(&[4, 4], &[4, 4], dtype))];
        let dataset = Dataset::open(&document(attributes, &arrays, json!({}))).unwrap();
        dataset.info().channels[0].window
    };
    assert_eq!(window("<u2", 1.0), None);
    assert_eq!(window("|u1", 1.0), None);
    assert_eq!(window("<u2", 2.0), Some(Window::new(0.0, 2.0)));
    assert_eq!(window("<f4", 1.0), Some(Window::new(0.0, 1.0)));
}

fn pyramid(datasets: Value, second: &[u64]) -> Result<Dataset, OpenError> {
    let attributes = json!({"multiscales": [{
        "axes": axes(&[("z", "space", MICRO), ("y", "space", MICRO), ("x", "space", MICRO)]),
        "datasets": datasets,
    }]});
    let arrays = [
        ("0", array_v2(&[40, 1000, 1025], &[1, 256, 256], "|u1")),
        ("1", array_v2(second, &[1, 256, 256], "|u1")),
    ];
    Dataset::open(&document(attributes, &arrays, json!({})))
}

/// Contract C41: an averaged level is shifted by `(f - 1) / 2`, a strided one is not.
#[test]
fn translations_decide_between_averages_and_copies() {
    let at = |shift: [f64; 3]| {
        let level = |path: &str, s: [f64; 3], t: [f64; 3]| {
            json!({"path": path, "coordinateTransformations": [
                {"type": "scale", "scale": s}, {"type": "translation", "translation": t},
            ]})
        };
        let datasets =
            json!([level("0", [2.0, 0.5, 0.5], [0.0; 3]), level("1", [2.0, 1.0, 1.0], shift)]);
        let dataset = pyramid(datasets, &[40, 500, 512]).unwrap();
        assert_eq!(dataset.info().registration, Registration::Declared);
        assert!(!dataset.notes().iter().any(|note| note == "levels:assumed"));
        dataset.info().levels[1].geometry.offset
    };
    assert_eq!(at([0.0, 0.25, 0.25]), DVec3::new(0.5, 0.5, 0.0));
    assert_eq!(at([0.0; 3]), DVec3::ZERO);
}

#[test]
fn without_translations_averages_are_assumed_and_said() {
    let datasets = json!([
        {"path": "0", "coordinateTransformations": scale(&[2.0, 0.5, 0.5])},
        {"path": "1", "coordinateTransformations": scale(&[2.0, 1.0, 1.0])},
    ]);
    let dataset = pyramid(datasets, &[40, 500, 513]).unwrap();
    assert_eq!(dataset.info().levels[1].geometry.offset, DVec3::new(0.5, 0.5, 0.0));
    assert_eq!(dataset.info().registration, Registration::Assumed);
    assert_eq!(dataset.notes(), ["levels:assumed"]);
}

#[test]
fn sizes_decide_when_the_scales_say_nothing() {
    // No transforms at all, and a writer that repeats the scale of the first level.
    let same = scale(&[2.0, 0.5, 0.5]);
    for datasets in [
        json!([{"path": "0"}, {"path": "1"}]),
        json!([
            {"path": "0", "coordinateTransformations": same},
            {"path": "1", "coordinateTransformations": same},
        ]),
    ] {
        for rounded in [512, 513] {
            let dataset = pyramid(datasets.clone(), &[20, 500, rounded]).unwrap();
            let level = dataset.info().levels[1].geometry;
            assert_eq!(level.scale, DVec3::splat(2.0));
            assert_eq!(level.offset, DVec3::splat(0.5));
        }
    }
}

/// It counts the levels of the file, also those that do not fit and are left out.
#[test]
fn the_server_says_which_levels_it_computes() {
    let attributes = json!({"multiscales": [{
        "axes": ["z", "y", "x"],
        "datasets": [{"path": "0"}, {"path": "no"}, {"path": "2"}, {"path": "3"}],
    }]});
    let computed = |[z, y, x]: [u64; 3], facts: Value| -> Vec<bool> {
        let arrays = [("0", 1), ("2", 4), ("3", 8)].map(|(path, factor)| {
            let shape = [z, y.div_ceil(factor), x.div_ceil(factor)];
            (path, array_v2(&shape, &[1, 64, 64], "|u1"))
        });
        let dataset = Dataset::open(&document(attributes.clone(), &arrays, facts)).unwrap();
        dataset.info().levels.iter().map(|level| level.computed).collect()
    };
    let stack = [2, 400, 400];
    assert_eq!(computed(stack, json!({})), [false; 3]);
    assert_eq!(computed(stack, json!({"computed_from": 1})), [false, true, true]);
    assert_eq!(computed(stack, json!({"computed_from": 3})), [false, false, true]);
    assert_eq!(computed(stack, json!({"computed_from": 0})), [false, true, true], "from what?");
    assert_eq!(computed(stack, json!({"computed_from": 9})), [false; 3]);
    for slice in [[1, 400, 400], [400, 1, 400]] {
        assert_eq!(computed(slice, json!({"computed_from": 1})), [false; 3], "it needs all anyway");
    }
}

/// Whatever is wrong with them, the picture is shown without them.
#[test]
fn level_0_is_taken_from_other_chunks_only_if_they_have_the_same_samples() {
    let attributes = json!({"multiscales": [{
        "axes": ["z", "y", "x"], "datasets": [{"path": "0"}, {"path": "1"}],
    }]});
    let across = |shape: [u64; 3], dtype: &str| {
        let arrays = [
            ("a/0", array_v2(&[40, 1000, 1024], &[1, 1000, 1024], "<u2")),
            ("a/1", array_v2(&[20, 500, 512], &[1, 500, 512], "<u2")),
            ("a/flat/y", array_v2(&shape, &[256, 8, 256], dtype)),
        ];
        let ultra = json!({"across": {"x": "nowhere", "y": "flat/y"}});
        let mut document = document(json!({}), &arrays, ultra);
        document.metadata.insert("a/.zattrs".to_owned(), attributes.to_string());
        document.image = "a".to_owned();
        let dataset = Dataset::open(&document).unwrap();
        let info = dataset.info();
        assert_eq!((info.levels.len(), info.levels[1].across), (2, [None; 3]));
        let array = |level, normal| dataset.arrays[dataset.array(level, normal)].path.clone();
        for level in [0, 1] {
            for normal in [Some(lens_core::Axis::X), Some(lens_core::Axis::Z), None] {
                assert_eq!(array(level, normal), format!("a/{level}"));
            }
        }
        assert_eq!(array(1, Some(lens_core::Axis::Y)), "a/1");
        (info.levels[0].across, array(0, Some(lens_core::Axis::Y)))
    };
    let chunk = ChunkShape { x: 256, y: 8, z: 40, c: 1, t: 1 };
    let flat = ([None, Some(chunk), None], "a/flat/y".to_owned());
    assert_eq!(across([40, 1000, 1024], "<u2"), flat);
    assert_eq!(across([40, 1000, 1024], ">u2"), flat, "whatever the order of its bytes");
    let none = ([None; 3], "a/0".to_owned());
    assert_eq!(across([39, 1000, 1024], "<u2"), none);
    assert_eq!(across([40, 1000, 1024], "<i2"), none);
}

#[test]
fn a_level_that_does_not_fit_is_left_out() {
    let datasets = json!([{"path": "0"}, {"path": "no"}, {"path": "1"}, {"path": "neither"}]);
    let dataset = pyramid(datasets, &[40, 500, 512]).unwrap();
    assert_eq!(dataset.info().levels.len(), 2);
    let ignored = dataset.notes().iter().filter(|note| note.starts_with("level:"));
    assert_eq!(ignored.collect::<Vec<_>>(), ["level:ignored:1", "level:ignored:3"]);
    // The first one has to be there.
    let error = pyramid(json!([{"path": "missing"}]), &[1, 1, 1]).unwrap_err();
    assert_eq!(error, OpenError::NoImage("missing".to_owned()));
}

fn opened_axes(names: &[(&str, &str, Option<&str>)], shape: &[u64]) -> Result<Dataset, OpenError> {
    let attributes = json!({"multiscales": [{"axes": axes(names), "datasets": [{"path": "0"}]}]});
    let array = array_v2(shape, &vec![1; shape.len()], "<f4");
    Dataset::open(&document(attributes, &[("0", array)], json!({})))
}

#[test]
fn axes_without_known_names_go_by_type_or_are_said() {
    let dataset = opened_axes(
        &[("k", "space", None), ("j", "space", None), ("i", "space", None)],
        &[4, 5, 6],
    );
    assert_eq!(dataset.unwrap().info().size(), UVec3::new(6, 5, 4));

    let dataset = opened_axes(&[("QQ", "", None), ("y", "", None), ("x", "", None)], &[3, 5, 6]);
    let dataset = dataset.unwrap();
    assert_eq!(dataset.info().channels.len(), 3);
    assert!(dataset.notes().contains(&"axis:as-channels".to_owned()));

    let dataset = opened_axes(&[("QQ", "", None), ("y", "", None), ("x", "", None)], &[1, 5, 6]);
    assert_eq!(dataset.unwrap().arrays[0].roles, [Role::Fixed, Role::Y, Role::X]);

    for (names, shape) in [
        (
            &[("a", "", None), ("b", "", None), ("y", "", None), ("x", "", None)][..],
            &[3, 4, 5, 6][..],
        ),
        (&[("y", "", None), ("Y", "", None), ("x", "", None)][..], &[4, 5, 6][..]),
        (&[("z", "", None), ("x", "", None)][..], &[5, 6][..]),
        (&[("y", "", None), ("x", "", None)][..], &[4, 5, 6][..]),
    ] {
        assert!(matches!(opened_axes(names, shape), Err(OpenError::Axes(_))), "{names:?}");
    }
}

#[test]
fn columns_may_be_stored_before_rows() {
    let dataset = opened_axes(&[("x", "space", None), ("y", "space", None)], &[60, 50]).unwrap();
    assert_eq!(dataset.info().size(), UVec3::new(60, 50, 1));
    assert_eq!(dataset.arrays[0].dimension(Role::X), Some(0));
}

/// The spacing and the unit of a stack, and what is said about them. Its rows and columns are
/// 0.5 apart.
fn spaced(
    z: Option<&str>,
    xy: Option<&str>,
    planes: u64,
    step: f64,
) -> (DVec3, Option<String>, Vec<String>) {
    let attributes = json!({"multiscales": [{
        "axes": axes(&[("z", "space", z), ("y", "space", xy), ("x", "space", xy)]),
        "datasets": [{"path": "0", "coordinateTransformations": scale(&[step, 0.5, 0.5])}],
    }]});
    let arrays = [("0", array_v2(&[planes, 5, 6], &[1, 5, 6], "<f4"))];
    let dataset = Dataset::open(&document(attributes, &arrays, json!({}))).unwrap();
    let space = &dataset.info().space;
    (space.spacing(), space.unit.clone(), dataset.notes().to_vec())
}

#[test]
fn units_of_different_axes_are_brought_together() {
    let (spacing, unit, _) = spaced(Some("nanometer"), MICRO, 4, 300.0);
    assert_eq!(unit.as_deref(), Some("micrometer"));
    assert!(spacing.abs_diff_eq(DVec3::new(0.5, 0.5, 0.3), 1e-12));
    let (_, unit, notes) = spaced(Some("second"), MICRO, 4, 1.0);
    assert_eq!(unit, None, "no length across unlike axes");
    assert_eq!(notes, ["space:none"]);
    let (spacing, unit, notes) = spaced(MICRO, MICRO, 4, 1.0);
    assert_eq!((spacing, unit.as_deref()), (DVec3::new(0.5, 0.5, 1.0), MICRO));
    assert!(notes.is_empty());
}

#[test]
fn planes_at_an_unknown_distance_are_as_close_as_pixels_and_it_is_said() {
    let (spacing, unit, notes) = spaced(None, MICRO, 4, 1.0);
    assert_eq!((spacing, unit.as_deref()), (DVec3::splat(0.5), MICRO));
    assert_eq!(notes, ["space:assumed:z"]);
    // A number other than 1 was written by somebody who knew it.
    let (spacing, unit, notes) = spaced(None, MICRO, 4, 2.0);
    assert_eq!((spacing, unit.as_deref()), (DVec3::new(0.5, 0.5, 2.0), MICRO));
    assert_eq!(notes, ["space:assumed:z"]);
}

#[test]
fn a_single_plane_needs_no_distance() {
    for (z, step) in [(None, 1.0), (None, 7.0), (Some("second"), 1.0), (Some("nanometer"), 9.0)] {
        let (spacing, unit, notes) = spaced(z, MICRO, 1, step);
        assert_eq!((spacing.x, spacing.y, unit.as_deref()), (0.5, 0.5, MICRO));
        assert!(notes.is_empty(), "{notes:?}");
    }
    // Nor does it give one to the others.
    let (spacing, unit, _) = spaced(MICRO, None, 1, 2.0);
    assert_eq!((spacing.x, unit), (0.5, None));
}

#[test]
fn facts_of_the_server_win() {
    let attributes = json!({"multiscales": [{
        "axes": axes(&[("z", "space", MICRO), ("y", "space", MICRO), ("x", "space", MICRO)]),
        "datasets": [{"path": "0"}],
    }]});
    let array = array_v2(&[30, 20, 10], &[1, 20, 10], "<i2");
    let facts = json!({
        "name": "brain.nii",
        "space": {
            "index_to_world": [-2, 0, 0, 90, 0, 0, 3, -126, 0, 4, 0, -72],
            "unit": "millimeter", "frame": "patient",
        },
        "channels": [{
            "name": "CT", "color": "#ff8800", "window": [-160, 240],
            "slope": 0.5, "intercept": -1024, "unit": "HU",
        }],
        "no_data": -32768,
        "notes": ["space:sform"],
        "video": {"codec": "vp8"},
    });
    let dataset = Dataset::open(&document(attributes, &[("0", array)], facts)).unwrap();
    let info = dataset.info();
    assert_eq!(dataset.name(), Some("brain.nii"));
    assert_eq!(dataset.notes(), ["space:sform"]);
    let world = info.space.index_to_world.transform_point3(DVec3::new(1.0, 2.0, 3.0));
    assert_eq!(world, DVec3::new(88.0, 9.0 - 126.0, 8.0 - 72.0));
    assert_eq!(info.space.frame, SpaceFrame::Patient);
    let channel = &info.channels[0];
    assert_eq!(channel.color, Some(Rgb([255, 136, 0])));
    assert_eq!(channel.scale.physical(2048.0), Some(0.0));
    assert_eq!(channel.window, Some(Window::new(-160.0, 240.0)));
    assert_eq!((info.voxel, info.exact, info.no_data), (VoxelType::I16, true, Some(-32768.0)));
    assert!(info.is_film);
}

#[test]
fn time_points_may_come_at_uneven_moments() {
    let moments = |at: Value| {
        let attributes = json!({"multiscales": [{
            "axes": axes(&[("t", "time", None), ("y", "space", None), ("x", "space", None)]),
            "datasets": [{"path": "0"}],
        }]});
        let array = array_v2(&[3, 20, 10], &[1, 20, 10], "|u1");
        let facts = json!({"time": {"step": 0.04, "unit": "second", "at": at}});
        let dataset = Dataset::open(&document(attributes, &[("0", array)], facts)).unwrap();
        assert_eq!(dataset.info().time_axis.as_ref().map(|axis| axis.step), Some(0.04));
        dataset.moments().map(<[f64]>::to_vec)
    };
    assert_eq!(moments(json!([0.0, 0.04, 0.5])), Some(vec![0.0, 0.04, 0.5]));
    assert_eq!(moments(json!([0.0, 0.0, 0.5])), Some(vec![0.0, 0.0, 0.5]), "two at once");
    assert_eq!(moments(Value::Null), None);
    assert_eq!(moments(json!([0.0, 0.04])), None, "one is missing");
    assert_eq!(moments(json!([0.0, 0.5, 0.04])), None, "time goes back");
}

#[test]
fn label_images_keep_whole_numbers() {
    let attributes = json!({
        "multiscales": [{"axes": ["y", "x"], "datasets": [{"path": "0"}]}],
        "image-label": {"version": "0.4"},
    });
    let open = |dtype: &str| {
        let array = array_v2(&[4, 4], &[4, 4], dtype);
        Dataset::open(&document(attributes.clone(), &[("0", array)], json!({}))).unwrap()
    };
    let info = |dtype: &str| open(dtype).info().clone();
    assert_eq!(info("<u4").semantics, Semantics::Labels);
    assert_eq!((info("<u4").voxel, info("<u4").exact), (VoxelType::U32, true));
    assert_eq!((info("<i8").voxel, info("<i8").exact), (VoxelType::U32, false));
    assert_eq!(info("<f4").semantics, Semantics::Intensity, "floats name nothing");
}

/// Contract C16.
#[test]
fn a_code_that_the_type_cannot_hold_is_that_of_no_sample() {
    let no_data = |dtype: &str, code: f64| {
        with_facts(&[1, 1, 4, 4], dtype, json!([]), json!({"no_data": code})).no_data
    };
    for (dtype, code) in [
        ("|b1", 2.0),
        ("|i1", 128.0),
        ("|u1", -9999.0),
        ("|u1", 0.5),
        ("<i2", 65_535.0),
        ("<u2", -1.0),
        ("<i4", 4_294_957_297.0),
        ("<u4", -9999.0),
        ("<i8", 1e19),
        ("<u8", -1.0),
    ] {
        assert_eq!(no_data(dtype, code), None, "{dtype} {code}");
    }
    for (dtype, code) in [
        ("|b1", 0.0),
        ("|i1", -128.0),
        ("|u1", 255.0),
        ("<i2", -9999.0),
        ("<u2", 65_535.0),
        ("<i4", -9999.0),
        ("<u4", 4_294_967_295.0),
        // The largest numbers of 64 bits, as `f64` has them.
        ("<i8", 2_f64.powi(63)),
        ("<u8", 2_f64.powi(64)),
        ("<f4", -9999.1),
    ] {
        assert_eq!(no_data(dtype, code), Some(code), "{dtype} {code}");
    }
}

/// What the file's numbers are taken to be, if nobody says it.
fn meaning(shape: &[u64], dtype: &str, channels: Value) -> Semantics {
    with_channels(shape, dtype, channels).semantics
}

fn with_channels(shape: &[u64], dtype: &str, channels: Value) -> SourceInfo {
    with_facts(shape, dtype, channels, json!({}))
}

fn with_facts(shape: &[u64], dtype: &str, channels: Value, facts: Value) -> SourceInfo {
    let axes = axes(&[
        ("c", "channel", None),
        ("z", "space", None),
        ("y", "space", None),
        ("x", "space", None),
    ]);
    let attributes = json!({
        "multiscales": [{"axes": axes, "datasets": [{"path": "0"}]}],
        "omero": {"channels": channels},
    });
    let arrays = [("0", array_v2(shape, &[1, 1, 4, 4], dtype))];
    Dataset::open(&document(attributes, &arrays, facts)).unwrap().info().clone()
}

#[test]
fn a_store_may_say_where_to_start() {
    let first = |time: u32, z: u32| {
        let attributes = json!({
            "multiscales": [{"axes": ["t", "z", "y", "x"], "datasets": [{"path": "0"}]}],
            "omero": {"rdefs": {"defaultT": time, "defaultZ": z}},
        });
        let array = array_v2(&[5, 30, 20, 10], &[1, 1, 20, 10], "|u1");
        let dataset = Dataset::open(&document(attributes, &[("0", array)], json!({}))).unwrap();
        (dataset.info().initial_time, dataset.info().initial_index)
    };
    assert_eq!(first(2, 11), (2, UVec3::new(5, 10, 11)));
    assert_eq!(first(9, 900), (4, UVec3::new(5, 10, 29)), "limited to the grid");
}

#[test]
fn a_scan_in_which_0_is_white_is_marked() {
    let info = with_channels(&[1, 1, 4, 4], "|u1", json!([{"inverted": true}]));
    assert!(info.channels[0].invert);
    assert!(!with_channels(&[1, 1, 4, 4], "|u1", json!([{}])).channels[0].invert);
    let of_the_server = json!({"channels": [{"inverted": true}]});
    assert!(with_facts(&[1, 1, 4, 4], "|u1", json!([{}]), of_the_server).channels[0].invert);
}

/// Most files say nothing by black, and mean a picture in grey by grey, whoever reads them.
#[test]
fn a_colour_of_the_server_means_the_same_as_one_of_a_store() {
    let colors = ["#808080", "#000000", "#0000ff"];
    let of_a_store: Value = colors.iter().map(|color| json!({"color": color})).collect();
    let of_the_server = json!({"channels": of_a_store});
    for info in [
        with_channels(&[3, 1, 4, 4], "<u2", of_a_store),
        with_facts(&[3, 1, 4, 4], "<u2", json!([]), of_the_server),
    ] {
        let colors: Vec<_> = info.channels.iter().map(|channel| channel.color).collect();
        assert_eq!(colors, [Some(Rgb([255; 3])), None, Some(Rgb([0, 0, 255]))]);
    }
}

#[test]
fn a_photograph_is_recognised_by_what_does_not_speak_against_it() {
    const PLANE: [u64; 4] = [3, 1, 4, 4];
    let named = |names: [&str; 3], colors: [&str; 3]| -> Value {
        names.iter().zip(colors).map(|(n, c)| json!({"label": n, "color": c})).collect()
    };
    let primary = ["FF0000", "00FF00", "0000FF"];
    for channels in [
        json!([]),
        named(["Red", "Green", "Blue"], ["", "", ""]),
        named(["r", "g", "b"], primary),
        named(["Channel 0", "Channel 1", "Channel 2"], primary),
        named(["Channel:0:0", "Channel:0:1", "Channel:0:2"], ["", "", ""]),
        named(["", "", ""], primary),
    ] {
        assert_eq!(meaning(&PLANE, "|u1", channels.clone()), Semantics::Rgb, "{channels}");
    }
    for channels in [
        named(["DAPI", "GFP", "mCherry"], primary),
        named(["Channel 0", "Channel 1", "Channel 2"], ["0000FF", "00FF00", "FF0000"]),
        named(["blue", "green", "red"], ["", "", ""]),
        named(["", "", "c-Myc"], ["", "", ""]),
        named(["561", "488", "405"], ["", "", ""]),
    ] {
        assert_eq!(meaning(&PLANE, "|u1", channels.clone()), Semantics::Intensity, "{channels}");
    }
    assert_eq!(meaning(&PLANE, "<u2", json!([])), Semantics::Intensity, "16 bits");
    assert_eq!(meaning(&[3, 5, 4, 4], "|u1", json!([])), Semantics::Intensity, "a stack");
    assert_eq!(meaning(&[4, 1, 4, 4], "|u1", json!([])), Semantics::Intensity, "four channels");
    // The server knows better than the store.
    for channels in [
        json!([{"name": "DAPI"}, {"name": "GFP"}, {"name": "mCherry"}]),
        json!([{"color": "#00ffff"}, {"color": "#ffff00"}, {"color": "#ff00ff"}]),
    ] {
        let (stored, facts) = (named(["", "", ""], primary), json!({"channels": channels}));
        assert_eq!(with_facts(&PLANE, "|u1", stored, facts).semantics, Semantics::Intensity);
    }
}

/// Contract C33. The server says that they are measured if somebody has set it.
#[test]
fn three_stains_of_8_bits_have_the_contrast_of_the_file() {
    let stains = [([255, 0, 0], 100.0), ([0, 255, 0], 120.0), ([0, 0, 255], 90.0)];
    let channels: Value = stains.iter().map(|(_, bright)| json!({"window": [0, bright]})).collect();
    let facts = json!({"semantics": "intensity", "channels": channels});
    let info = with_facts(&[3, 1, 4, 4], "|u1", json!([]), facts);
    assert!(info.has_windows());
    let shown = ChannelView::first_of_each(&info).into_iter().map(|view| (view.color, view.window));
    let expected = stains
        .map(|(color, bright)| (ChannelColor::Solid(Rgb(color)), Some(Window::new(0.0, bright))));
    assert_eq!(shown.collect::<Vec<_>>(), expected);
}

/// A label between two others belongs to a third object.
#[test]
fn averages_are_not_used_for_labels() {
    let open = |kind: &str, semantics: &str| {
        let attributes = json!({"multiscales": [{
            "type": kind, "axes": ["y", "x"], "datasets": [{"path": "0"}, {"path": "1"}],
        }]});
        let arrays =
            [("0", array_v2(&[8, 8], &[8, 8], "<u2")), ("1", array_v2(&[4, 4], &[4, 4], "<u2"))];
        let facts = json!({"semantics": semantics});
        let dataset = Dataset::open(&document(attributes, &arrays, facts)).unwrap();
        let said = dataset.notes().iter().any(|note| note == "levels:averages");
        (dataset.info().levels.len(), said)
    };
    assert_eq!(open("gaussian", "labels"), (1, true));
    assert_eq!(open("gaussian", "intensity"), (2, false));
    assert_eq!(open("mode", "labels"), (2, false));
    assert_eq!(open("", "labels"), (2, false));
}

#[test]
fn hostile_documents_are_refused() {
    let open = |shape: &[u64], chunks: &[u64]| {
        let attributes =
            json!({"multiscales": [{"axes": ["y", "x"], "datasets": [{"path": "0"}]}]});
        let array = array_v2(shape, chunks, "<f8");
        Dataset::open(&document(attributes, &[("0", array)], json!({}))).unwrap_err().to_string()
    };
    assert_eq!(
        open(&[1 << 20, 1 << 20], &[1 << 14, 1 << 14]),
        "0: a chunk of 2048 MB is not supported"
    );
    assert!(open(&[1, 1 << 30], &[1, 256]).contains("an axis with 1073741824 samples"));
    assert!(open(&[0, 10], &[1, 1]).contains("without samples"));
    let many = opened_axes(
        &[("c", "channel", None), ("y", "space", None), ("x", "space", None)],
        &[1 << 24, 1, 1],
    );
    assert!(many.unwrap_err().to_string().contains("16777216 channels"));
    let mut newer = real_store();
    newer.version = 2;
    assert!(matches!(Dataset::open(&newer), Err(OpenError::Format { version: 2, .. })));
}

#[test]
fn zarr_3_with_version_0_5_is_understood() {
    let group = json!({"zarr_format": 3, "node_type": "group", "attributes": {"ome": {
        "version": "0.5",
        "multiscales": [{"axes": axes(&[("y", "space", MICRO), ("x", "space", MICRO)]),
                         "datasets": [{"path": "s0"}]}],
    }}});
    let array = json!({
        "zarr_format": 3, "node_type": "array", "shape": [300, 400], "data_type": "float32",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [512, 512]}},
        "chunk_key_encoding": {"name": "default"}, "fill_value": "NaN",
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
    });
    let document: Document = serde_json::from_value(json!({
        "format": "ultra-lens", "version": 1, "store": "s/", "image": "/A/1/",
        "metadata": {"A/1/zarr.json": group.to_string(), "A/1/s0/zarr.json": array.to_string()},
    }))
    .unwrap();
    let dataset = Dataset::open(&document).unwrap();
    assert_eq!(dataset.info().size(), UVec3::new(400, 300, 1));
    assert_eq!(dataset.info().levels[0].chunk.x, 400, "a chunk ends where the data ends");
    assert_eq!(dataset.arrays[0].path, "A/1/s0");
}
