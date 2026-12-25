//! What `lens info` says.

use lens_core::{SourceInfo, VoxelType, glam::uvec3};
use lens_testkit::{Phantom, Recipe};
use serde_json::{Value, json};

use crate::{Folder, lens, read, run, set};

/// Writes a store of the older format, Zarr v2, with two pictures.
fn save_two_pictures(folder: &Folder) -> String {
    let axes = [("t", "time", "second"), ("c", "channel", ""), ("y", "space", "micrometer")];
    let axes = axes.into_iter().chain([("x", "space", "micrometer")]);
    let axes: Vec<_> = axes
        .map(|(name, kind, unit)| json!({ "name": name, "type": kind, "unit": unit }))
        .collect();
    let level = |path: &str, scale: [f64; 4]| json!({ "path": path, "coordinateTransformations": [{ "type": "scale", "scale": scale }] });
    let array = |shape: [u32; 4]| {
        json!({
            "zarr_format": 2, "shape": shape, "chunks": [1, 1, 32, 32], "dtype": "<u2",
            "compressor": null, "filters": null, "fill_value": 0, "order": "C",
        })
    };
    let group = json!({ "zarr_format": 2 }).to_string();
    folder.write("store/.zgroup", &group);
    folder.write("store/.zattrs", json!({ "bioformats2raw.layout": 3 }).to_string());
    for (number, name) in ["first", "second\u{1b}[2J"].into_iter().enumerate() {
        let file = |path: &str| format!("store/{number}/{path}");
        let attributes = json!({
            "multiscales": [{
                "name": name, "version": "0.4", "axes": axes,
                "datasets": [level("0", [2.5, 1.0, 0.5, 0.25]), level("1", [2.5, 1.0, 1.0, 0.5])],
            }],
            "omero": { "channels": [
                { "label": "DAPI", "color": "0000FF", "window": { "start": 100, "end": 900 } },
                { "label": "say \"a\"" },
            ] },
            "written by Python": "NUMBER",
        });
        folder.write(&file(".zgroup"), &group);
        folder.write(&file(".zattrs"), attributes.to_string().replace("\"NUMBER\"", "-Infinity"));
        folder.write(&file("0/.zarray"), array([3, 2, 60, 40]).to_string());
        folder.write(&file("1/.zarray"), array([3, 2, 30, 20]).to_string());
        for chunk in ["0/0.0.0.0", "0/0.0.0.1", "0/0.0.1.0", "0/0.0.1.1", "1/0.0.0.0"] {
            let code = u16::try_from(number * 800 + 100).unwrap();
            folder.write(&file(chunk), code.to_le_bytes().repeat(32 * 32));
        }
    }
    folder.path("store")
}

#[test]
fn the_text_says_what_the_store_holds() {
    let folder = Folder::new("text");
    let store = save_two_pictures(&folder);
    let expected = "\
name      first
samples   uint16, measured values
spacing   0.25 x 0.5 µm
time      3 points, 2.5 s apart
levels    0  40 x 60 x 1 in chunks of 32 x 32 x 1
          1  20 x 30 x 1 in chunks of 20 x 30 x 1
channels  0  \"DAPI\", #0000ff, 100 to 900
          1  \"say \\\"a\\\"\", no colour, no window
notes     levels:assumed
pictures  0  \"first\"
          1  \"second\\u{1b}[2J\"
";
    assert_eq!(lens(&["info", &store]), (expected.to_owned(), String::new()));
}

#[test]
fn one_of_several_pictures_is_named_by_its_path() {
    let folder = Folder::new("several");
    let store = save_two_pictures(&folder);
    let (text, _) = lens(&["info", &store, "--image", "1/"]);
    assert!(text.starts_with("name      second\u{fffd}[2J\n"), "{text}");
    // It can also be drawn, as a folder of its own.
    let picture = folder.path("picture.png");
    for (store, code) in [(store.clone(), 0), (format!("{store}/1"), 255)] {
        let window = ["--channel", "0:100:900:#ffffff"];
        lens(&[&["render", &store, &picture][..], &window].concat());
        assert_eq!(read(&picture).get(512, 384), Some([code, code, code, 255]), "{store}");
    }
    for (path, says) in [("2", "no OME-Zarr picture at \"2\""), ("../store/0", "leads out of it")] {
        let output = run(&["info", &store, "--image", path]);
        let error = String::from_utf8(output.stderr).unwrap();
        assert!(output.status.code() == Some(1) && error.contains(says), "{error}");
    }
}

#[test]
fn of_too_many_levels_the_first_are_used_and_a_note_says_so() {
    let folder = Folder::new("many-levels");
    Phantom::shapes(&Recipe::default()).save(folder.path("store").as_ref());
    let levels: Vec<_> = (0..SourceInfo::MAX_LEVELS + 4)
        .map(|number| {
            let path = if number < SourceInfo::MAX_LEVELS { "0" } else { "../outside" };
            let scale = json!([{ "type": "scale", "scale": [1, 1, 1, 1, 1] }]);
            json!({ "path": path, "coordinateTransformations": scale })
        })
        .collect();
    set(&folder, "store/zarr.json", "/attributes/ome/multiscales/0/datasets", json!(levels));
    let (text, _) = lens(&["info", &folder.path("store")]);
    assert!(text.contains(&format!("level:ignored:{}", SourceInfo::MAX_LEVELS)), "{text}");
}

#[test]
fn json_has_everything_that_the_engine_is_told() {
    let folder = Folder::new("json");
    let recipe = Recipe {
        size: uvec3(40, 30, 20),
        voxel: VoxelType::I16,
        channels: 2,
        times: 3,
        factors: vec![uvec3(2, 2, 1)],
        ..Recipe::default()
    };
    let phantom = Phantom::shapes(&recipe);
    phantom.save(folder.path("store").as_ref());
    let (text, _) = lens(&["info", &folder.path("store"), "--json"]);
    let opened: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(opened["dataType"], "int16");
    assert_eq!((&opened["name"], &opened["images"]), (&Value::Null, &json!([])));
    assert_eq!(opened["notes"], json!(["space:none"]));
    let info: SourceInfo = serde_json::from_value(opened["info"].clone()).unwrap();
    assert_eq!(info, phantom.info);
}
