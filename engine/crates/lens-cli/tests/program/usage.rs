//! Command lines that make no sense, and pictures that cannot be.

use std::fs;

use lens_core::{Semantics, glam::uvec3};
use lens_testkit::{Phantom, Recipe};

use crate::{Folder, lens, run};

#[test]
fn a_command_line_that_makes_no_sense_ends_with_2() {
    let folder = Folder::new("usage");
    let (store, picture) = (folder.path("store"), folder.path("picture.png"));
    Phantom::shapes(&Recipe::default()).save(store.as_ref());
    for (line, says) in [
        ("", "Usage"),
        ("paint STORE PICTURE", "'paint'"),
        ("info", "<folder>"),
        ("render STORE", "<picture>"),
        ("render STORE PICTURE --look w", "[possible values: z, y, x, volume]"),
        ("render STORE PICTURE --size 0x5", "from 1 to 8192"),
        ("render STORE PICTURE --channel 0:5", "0:100:4000"),
        ("render STORE PICTURE --at 1,2", "three numbers"),
        ("render STORE PICTURE --mode mean", "'--look volume'"),
        ("render STORE PICTURE --mode mist --look volume", "[possible values: maximum,"),
        ("render STORE PICTURE --quality best", "'--quality'"),
        ("info STORE --stats", "'--stats'"),
    ] {
        let line = line.replace("STORE", &store).replace("PICTURE", &picture);
        let output = run(&line.split_whitespace().collect::<Vec<_>>());
        let error = String::from_utf8(output.stderr).unwrap();
        assert_eq!(output.status.code(), Some(2), "{line}: {error}");
        assert!(error.contains(says) && output.stdout.is_empty(), "{line}: {error}");
        assert!(fs::metadata(&picture).is_err(), "{line}");
    }
}

#[test]
fn what_cannot_be_drawn_ends_with_1_and_one_sentence() {
    let folder = Folder::new("impossible");
    let picture = folder.path("picture.png");
    let recipe = Recipe { channels: 2, ..Recipe::default() };
    for (name, recipe) in [
        ("labels", Recipe { semantics: Semantics::Labels, ..recipe.clone() }),
        ("flat", Recipe { size: uvec3(70, 50, 1), ..recipe.clone() }),
        ("store", recipe),
    ] {
        Phantom::shapes(&recipe).save(folder.path(name).as_ref());
    }
    folder.write("wrong.json", r#"{"time": 0, "colour": "red"}"#);
    for (line, says) in [
        ("store --time 1", "there is no time point 1, because the data has 1"),
        ("store --at 70,0,0", "there is no sample 70,0,0, because the data has 70 x 50 x 33"),
        ("store --at 0,0,-1", "there is no sample 0,0,-1"),
        ("store --channel 0 --channel 2", "there is no channel 2, because the data has 2"),
        ("store --channel 1 --channel 1:0:9", "channel 1 is chosen twice"),
        ("labels --channel 1 --channel 0", "labels are shown one channel at a time"),
        ("flat --look volume", "one sample thick and makes no volume"),
        ("flat --look volume --reference", "one sample thick and makes no volume"),
        ("store --view FOLDER/none.json", "none.json: No such file"),
        ("store --view FOLDER/wrong.json", "wrong.json: unknown field `colour`"),
    ] {
        let line = format!("render FOLDER/{line}").replace("FOLDER", &folder.path(""));
        let output = run(&line.split(' ').chain([&*picture]).collect::<Vec<_>>());
        let error = String::from_utf8(output.stderr).unwrap();
        assert_eq!((output.status.code(), error.lines().count()), (Some(1), 1), "{error}");
        assert!(error.contains(says) && output.stdout.is_empty(), "{line}: {error}");
        assert!(fs::metadata(&picture).is_err(), "{line}");
    }
    let output = run(&["render", &folder.path("store"), &folder.path("none/picture.png")]);
    let error = String::from_utf8(output.stderr).unwrap();
    assert_eq!(output.status.code(), Some(1), "{error}");
    assert!(error.starts_with("lens: cannot write ") && error.contains("none/picture.png"));
}

#[test]
fn help_is_no_mistake() {
    for command in ["info", "render"] {
        let (text, remarks) = lens(&[command, "--help"]);
        assert!(text.contains("OME-Zarr") && remarks.is_empty(), "{text}");
    }
}
