//! Stores that are broken, incomplete, or made to do harm.

use std::{fs, path::Path};

use lens_core::{VoxelType, glam::uvec3};
use lens_testkit::{Phantom, Recipe};
use serde_json::{Value, json};

use crate::{Folder, lens, read, run, set};

const CHUNK: &str = "0/c/0/0/0/0/0";
/// Where the path of the first level stands in `zarr.json`.
const LEVEL: &str = "/attributes/ome/multiscales/0/datasets/0/path";
/// Where the size of a chunk stands in the metadata of a level.
const CHUNK_SHAPE: &str = "/chunk_grid/configuration/chunk_shape";
/// A window, so that the samples are first read for the picture.
const WINDOW: [&str; 2] = ["--channel", "0:0:255"];

fn save(store: &str) {
    Phantom::shapes(&Recipe::default()).save(store.as_ref());
}

/// Runs the program, which must fail with one sentence that names the store and says this.
fn fails(folder: &Folder, options: &[&str], says: &str) {
    let store = folder.path("store");
    let output = run(options);
    let error = String::from_utf8(output.stderr).unwrap();
    assert_eq!(output.status.code(), Some(1), "{options:?}: {error}");
    assert!(error.contains(&store) && error.contains(says), "{error:?} does not say {says:?}");
    assert_eq!(error.lines().count(), 1, "{error}");
    assert!(output.stdout.is_empty() && !Path::new(&folder.path("picture.png")).exists());
}

/// Tries to draw a store in every way.
fn cannot_be_drawn(folder: &Folder, says: &str) {
    let (store, picture) = (folder.path("store"), folder.path("picture.png"));
    for options in [&WINDOW[..], &[], &["--look", "volume", "--channel", "0:0:255"]] {
        for reference in [None, Some("--reference")] {
            let command = ["render", &store, &picture];
            fails(folder, &[&command, options, reference.as_slice()].concat(), says);
        }
    }
}

/// One thing that is wrong with a store.
type Harm = fn(&Folder);

/// More samples than there are numbers for.
fn endless() -> Value {
    json!([1, 1, 1_u64 << 40, 1 << 30, 1 << 30])
}

#[test]
fn a_store_that_makes_no_sense_is_refused() {
    let harms: [(&str, Harm); 16] = [
        ("there is no OME-Zarr picture in it", |folder| {
            fs::remove_file(folder.path("store/zarr.json")).unwrap();
        }),
        ("there is no OME-Zarr picture in it", |folder| {
            folder.write("store/zarr.json", "[1, 2]");
        }),
        ("zarr.json is no JSON", |folder| {
            folder.write("store/zarr.json", "{{{");
        }),
        ("zarr.json is no text", |folder| {
            folder.write("store/zarr.json", [0xff, 0xfe, 0, 1]);
        }),
        ("zarr.json: it has 1048577 bytes", |folder| {
            folder.write("store/zarr.json", vec![b' '; (1 << 20) + 1]);
        }),
        ("0/zarr.json is no JSON", |folder| {
            folder.write("store/0/zarr.json", "[1,");
        }),
        ("there is no picture at \"0\"", |folder| {
            fs::remove_file(folder.path("store/0/zarr.json")).unwrap();
        }),
        ("\"../outside/0\" leads out of it", |folder| {
            set(folder, "store/zarr.json", LEVEL, json!("../outside/0"));
        }),
        ("\"0/../../outside/0\" leads out of it", |folder| {
            set(folder, "store/zarr.json", LEVEL, json!("0/../../outside/0"));
        }),
        ("outside/0\" leads out of it", |folder| {
            set(folder, "store/zarr.json", LEVEL, json!(folder.path("outside/0")));
        }),
        ("too large to address", |folder| {
            set(folder, "store/0/zarr.json", "/shape", endless());
        }),
        ("too large to address", |folder| {
            set(folder, "store/0/zarr.json", CHUNK_SHAPE, endless());
        }),
        ("0: a chunk of 600 MB is not supported", |folder| {
            set(folder, "store/0/zarr.json", CHUNK_SHAPE, json!([1, 1, 600, 1024, 1024]));
        }),
        ("even its smallest level has more than 512 MiB", |folder| {
            set(folder, "store/0/zarr.json", "/shape", json!([1, 1, 1000, 1000, 1000]));
        }),
        ("without samples", |folder| {
            set(folder, "store/0/zarr.json", "/shape", json!([1, 1, 0, 1, 1]));
        }),
        ("codec jpeg3000 is not supported", |folder| {
            set(folder, "store/0/zarr.json", "/codecs", json!([{ "name": "jpeg3000" }]));
        }),
    ];
    for (number, (says, harm)) in harms.into_iter().enumerate() {
        let folder = Folder::new(&format!("refused-{number}"));
        save(&folder.path("store"));
        save(&folder.path("outside"));
        harm(&folder);
        fails(&folder, &["info", &folder.path("store")], says);
        cannot_be_drawn(&folder, says);
    }
}

#[test]
fn a_folder_that_is_none_is_refused() {
    let folder = Folder::new("no-folder");
    fails(&folder, &["info", &folder.path("store")], "No such file");
    folder.write("store", "text");
    fails(&folder, &["info", &folder.path("store")], "it is not a folder");
}

/// Contract C17: data that cannot be read never looks like data.
#[test]
fn a_chunk_that_cannot_be_read_leaves_no_picture() {
    let harms: [(&str, Harm); 3] = [
        ("0/c/0/0/0/0/0: a chunk has 3 bytes", |folder| {
            folder.write(&format!("store/{CHUNK}"), [1, 2, 3]);
        }),
        ("0/c/0/0/0/0/0 is not a file", |folder| {
            fs::remove_file(folder.path(&format!("store/{CHUNK}"))).unwrap();
            fs::create_dir(folder.path(&format!("store/{CHUNK}"))).unwrap();
        }),
        ("0/c/0/0/0/0/0: gzip data is damaged", |folder| {
            let codecs = json!([
                { "name": "bytes" },
                { "name": "gzip", "configuration": { "level": 1 } },
            ]);
            set(folder, "store/0/zarr.json", "/codecs", codecs);
        }),
    ];
    for (number, (says, harm)) in harms.into_iter().enumerate() {
        let folder = Folder::new(&format!("damaged-{number}"));
        save(&folder.path("store"));
        harm(&folder);
        cannot_be_drawn(&folder, says);
    }
}

#[cfg(unix)]
#[test]
fn nothing_behind_a_link_is_read() {
    for linked in ["zarr.json", "0/zarr.json", "0", CHUNK, "0/c/0"] {
        let folder = Folder::new("links");
        save(&folder.path("store"));
        save(&folder.path("outside"));
        let place = folder.path(&format!("store/{linked}"));
        fs::rename(&place, folder.path("moved")).unwrap();
        std::os::unix::fs::symlink(folder.path(&format!("outside/{linked}")), &place).unwrap();
        cannot_be_drawn(&folder, "is behind a link");
        // The user's own path may lead over one.
        fs::rename(folder.path("store"), folder.path("elsewhere")).unwrap();
        fs::remove_file(folder.path(&format!("elsewhere/{linked}"))).unwrap();
        fs::rename(folder.path("moved"), folder.path(&format!("elsewhere/{linked}"))).unwrap();
        std::os::unix::fs::symlink(folder.path("elsewhere"), folder.path("store")).unwrap();
        lens(&["info", &folder.path("store")]);
    }
}

#[test]
fn a_place_without_a_chunk_shows_the_fill_value_and_a_remark_says_so() {
    let folder = Folder::new("gaps");
    save(&folder.path("store"));
    fs::remove_file(folder.path(&format!("store/{CHUNK}"))).unwrap();
    set(&folder, "store/0/zarr.json", "/fill_value", json!(255));
    let (store, picture) = (folder.path("store"), folder.path("picture.png"));
    for reference in [None, Some("--reference")] {
        let command = ["render", &store, &picture, "--size", "70x50"];
        let (_, remarks) = lens(&[&command[..], &WINDOW, reference.as_slice()].concat());
        assert!(remarks.contains("no data for some places in this picture"), "{remarks}");
        assert_eq!(read(&picture).get(5, 25), Some([255; 4]), "white is the fill value");
    }
}

#[test]
fn a_black_picture_does_not_come_without_a_word() {
    let folder = Folder::new("black");
    save(&folder.path("store"));
    let command = ["render", &folder.path("store"), &folder.path("picture.png"), "--channel"];
    let (_, remarks) = lens(&[&command[..], &["0:1000:2000"]].concat());
    assert_eq!(remarks, "lens: the picture is black everywhere\n");
}

#[test]
fn what_the_picture_does_not_need_may_be_broken() {
    let folder = Folder::new("unneeded");
    let recipe = Recipe { size: uvec3(60, 50, 130), ..Recipe::default() };
    Phantom::shapes(&recipe).save(folder.path("store").as_ref());
    folder.write("store/0/c/0/0/1/0/0", "broken");
    let (store, picture) = (folder.path("store"), folder.path("picture.png"));
    let at = |z| ["render", &store, &picture, "--channel", "0:0:255", "--at", z];
    assert_eq!(lens(&at("0,0,63")), Default::default());
    fs::remove_file(&picture).unwrap();
    fails(&folder, &at("0,0,64"), "0/c/0/0/1/0/0: a chunk has 6 bytes");
}

/// None of these has a chunk, so nothing of this size is ever read. The first one has too many
/// bricks to find out that all of them are empty.
#[test]
fn a_volume_that_does_not_fit_shows_a_coarser_level_or_is_refused() {
    let folder = Folder::new("large");
    let recipe = Recipe { factors: vec![uvec3(4, 4, 4)], ..Recipe::default() };
    Phantom::shapes(&recipe).save(folder.path("store").as_ref());
    for level in ["0", "1"] {
        fs::remove_dir_all(folder.path(&format!("store/{level}/c"))).unwrap();
    }
    set(&folder, "store/0/zarr.json", "/shape", json!([1, 1, 1400, 1400, 1400]));
    set(&folder, "store/1/zarr.json", "/shape", json!([1, 1, 350, 350, 350]));
    let (store, picture) = (folder.path("store"), folder.path("picture.png"));
    let options = ["--look", "volume", "--size", "1500x1500", "--channel", "0:0:255"];
    let command = [&["render", &store, &picture][..], &options].concat();
    let (_, remarks) = lens(&command);
    assert!(remarks.contains("shows level 1, because a finer one needs too much"), "{remarks}");

    fs::remove_file(&picture).unwrap();
    set(&folder, "store/zarr.json", "/attributes/ome/multiscales/0/datasets/1", Value::Null);
    set(&folder, "store/0/zarr.json", "/shape", json!([1, 1, 800, 800, 800]));
    fails(&folder, &command, "more than 512 MiB of GPU memory");
    // More bricks than the engine can keep a list of.
    set(&folder, "store/0/zarr.json", "/shape", json!([1, 1, 2, 2, 4_200_000]));
    fails(&folder, &command, "more than 512 MiB of GPU memory");
}

/// A shard is a file with many chunks. A list at its end says where each begins.
#[test]
fn chunks_are_found_inside_a_shard() {
    let folder = Folder::new("shards");
    let recipe = Recipe { size: uvec3(64, 64, 2), voxel: VoxelType::U8, ..Recipe::default() };
    Phantom::new(&recipe, |at| at.unit.z * 200.0 + 50.0).save(folder.path("store").as_ref());
    let sharding = json!([{
        "name": "sharding_indexed",
        "configuration": {
            "chunk_shape": [1, 1, 1, 64, 64],
            "codecs": [{ "name": "bytes" }],
            "index_codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
            "index_location": "end",
        },
    }]);
    set(&folder, "store/0/zarr.json", "/codecs", sharding);
    let shard = |second: u64| {
        let list = [4096_u64, 4096, second, 4096].map(u64::to_le_bytes).concat();
        [vec![250; 4096], vec![50; 4096], list].concat()
    };
    let (store, picture) = (folder.path("store"), folder.path("picture.png"));
    folder.write(&format!("store/{CHUNK}"), shard(0));
    for (slice, code) in [("0,0,0", 50), ("0,0,1", 250)] {
        let command = ["render", &store, &picture, "--channel", "0:0:255", "--at", slice];
        assert_eq!(lens(&command), Default::default());
        assert_eq!(read(&picture).get(512, 384), Some([code, code, code, 255]));
    }
    fs::remove_file(&picture).unwrap();
    folder.write(&format!("store/{CHUNK}"), shard(u64::MAX - 4096));
    let command = ["render", &store, &picture, "--channel", "0:0:255", "--at", "0,0,1"];
    fails(&folder, &command, CHUNK);
}
