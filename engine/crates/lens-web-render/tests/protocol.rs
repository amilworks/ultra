//! The engine and its host in the browser mean the same types.
//!
//! This test writes one example of everything that crosses the border into a TypeScript
//! file, where every example has the host's own type with nothing optional. A field or a
//! variant that only one side has then does not compile, there or here.

#![expect(clippy::unwrap_used, reason = "tests")]

use std::{fmt::Write as _, path::Path};

use lens_core::{
    Anatomy, Axis, ChannelInfo, Convention, Direction, Failure, Level, LevelGeometry, Reduction,
    Semantics, Space, SpaceFrame, ValueScale, VoxelType, Window,
    camera::{PlaneCamera, PlaneFrame, Viewpoint, VolumeCamera},
    color::{ColorMap, Rgb},
    glam::{DAffine3, DQuat, DVec3, IVec3, UVec2, UVec3},
    histogram::Histogram,
    scale_bar::ScaleBar,
    source::{ChunkShape, Registration, SourceInfo, TimeAxis},
    view::{
        Camera, ChannelColor, ChannelView, Detail, Gesture, Ignored, Interpolation, Look, Mixing,
        Playing, Projection, Slab, Stage, View, Viewport, VolumeMode, VolumeStyle,
    },
};
use lens_data::{Contrast, Otsu, Value, document::ImageRef};
use lens_engine::{
    Caps, ChannelReport, DetailReport, Interface, Machine, Moment, PlaneReport, Report, Saving,
    State, ViewportReport,
};
use lens_web_data::{EventMessage, Opened, Units};
use lens_web_render::{GpuDescription, JobMessage, TickMessage, Trouble};
use lens_web_video::StepMessage;
use serde::Serialize;
use serde_json::Value as Json;

const FILE: &str = "../../../frontend/src/lens/engine/protocol.examples.ts";

const HEADER: &str = r#"// Written by `WRITE_EXAMPLES=1 cargo test -p lens-web-render --test protocol` in `engine/`.
// If something here does not compile, `protocol.ts` and the types of the engine differ.
import type * as P from "./protocol";

/** Nothing is optional. */
type Whole<T> = T extends object ? { [K in keyof T]-?: Whole<T[K]> } : T;
/** One member for every name. */
type Names<T extends string> = { [K in T]: K };
/** One member for every kind. */
type Kinds<T extends { kind: string }> = { [K in T["kind"]]: Whole<Extract<T, { kind: K }>> };
"#;

fn json(value: impl Serialize) -> Json {
    serde_json::to_value(value).unwrap()
}

/// One example of every variant, by its name. A variant that is missing does not compile.
macro_rules! every {
    ($type:ident: $($variant:ident $({ $($field:tt: $value:expr),+ })?),+ $(,)?) => {{
        let _ = |value: $type| match value { $($type::$variant { .. } => (),)+ };
        let all = [$(json($type::$variant $({ $($field: $value),+ })?)),+];
        let name = |example: &Json| match example {
            Json::String(name) => name.clone(),
            other => other["kind"].as_str().unwrap().to_owned(),
        };
        Json::Object(all.into_iter().map(|example| (name(&example), example)).collect())
    }};
}

const SIZE: UVec3 = UVec3::new(512, 384, 40);

fn plane() -> PlaneCamera {
    PlaneCamera { normal: Axis::Z, center: DVec3::splat(20.0), scale: 0.5 }
}

fn volume() -> VolumeCamera {
    VolumeCamera {
        orientation: DQuat::IDENTITY,
        center: DVec3::splat(20.0),
        scale: 0.5,
        field_of_view: Some(30.0),
    }
}

fn source() -> SourceInfo {
    let chunk = ChunkShape { x: 64, y: 64, z: 1, c: 1, t: 1 };
    let level = |factor: UVec3, container, reduction| Level {
        geometry: LevelGeometry::averaged(SIZE, factor),
        chunk,
        container,
        across: [container, None, None],
        reduction,
        computed: factor != UVec3::ONE,
    };
    SourceInfo {
        voxel: VoxelType::I16,
        exact: true,
        semantics: Semantics::Intensity,
        levels: vec![
            level(UVec3::ONE, Some(ChunkShape { z: 16, ..chunk }), Reduction::None),
            level(UVec3::new(2, 2, 1), None, Reduction::Mean),
        ],
        registration: Registration::Declared,
        channels: vec![ChannelInfo {
            name: Some("CT".to_owned()),
            color: Some(Rgb::WHITE),
            window: Some(Window::new(-160.0, 240.0)),
            active: Some(true),
            invert: false,
            scale: ValueScale::new(1.0, -1024.0).unwrap(),
            unit: Some("HU".to_owned()),
        }],
        times: 3,
        time_axis: Some(TimeAxis { step: 0.5, unit: Some("second".to_owned()) }),
        is_film: false,
        space: Space {
            index_to_world: DAffine3::IDENTITY,
            unit: Some("millimeter".to_owned()),
            frame: SpaceFrame::Patient,
        },
        no_data: Some(-1024.0),
        initial_time: 0,
        initial_index: SIZE / 2,
    }
}

fn channel() -> ChannelView {
    ChannelView {
        channel: 0,
        window: Some(Window::new(-160.0, 240.0)),
        gamma: 1.0,
        invert: false,
        color: ChannelColor::Map(ColorMap::Gray),
        marks: false,
    }
}

fn view() -> View {
    View {
        time: 1,
        focus: DVec3::splat(20.0),
        channels: vec![channel()],
        mixing: Mixing::Add,
        interpolation: Interpolation::Linear,
        convention: Convention::Neurological,
        slab: Slab::default(),
        slice_detail: Detail::Full,
        volume: VolumeStyle::default(),
        crosshair: true,
        playing: Some(Playing::Time),
        step_ms: Some(100.0),
    }
}

fn report() -> Report {
    let ends = PlaneFrame { origin: DVec3::ZERO, du: DVec3::X, dv: DVec3::Y };
    Report {
        viewports: vec![ViewportReport {
            id: 1,
            state: State::Complete,
            exact: true,
            camera: Camera::Plane(plane()),
            fitted: false,
            from: Some(Viewpoint::Front),
            zoom: 2.0,
            scale_bar: Some(ScaleBar { label: "50 mm".to_owned(), pixels: 100.0 }),
            detail: DetailReport {
                level: 0,
                factor: [1.0; 3],
                reduction: Reduction::None,
                limited: false,
                saving: Some(Saving::On),
                keeps_pace: true,
            },
            plane: Some(PlaneReport {
                frame: ends,
                slices: [20, 1],
                edges: Some([Direction::R, Direction::L, Direction::A, Direction::P]),
                from_volume: true,
            }),
            channels: vec![ChannelReport {
                channel: 0,
                wanted: 6,
                pending: 1,
                failed: 1,
                left_out: 0,
                absent: 2,
                gaps: false,
                covered: true,
                range: Some([-1024.0, 3071.0]),
            }],
        }],
        shown: Moment { time: 1, slices: IVec3::splat(20) },
        channels: vec![0],
        ignored: vec![Ignored::Time],
        loading: 1,
        problem: Some(Failure::Server),
        keeps_picture: false,
    }
}

fn examples() -> Vec<(&'static str, &'static str, Json)> {
    let info = source();
    let opened = Opened {
        info: &info,
        data_type: "int16",
        units: Units { length: "mm", time: Some("s") },
        anatomy: [Some(Anatomy::Sagittal), Some(Anatomy::Coronal), Some(Anatomy::Axial)],
        moments: Some(&[0.0, 0.5]),
        name: Some("scan"),
        images: &[ImageRef { path: "0".to_owned(), name: Some("first".to_owned()) }],
        notes: &["store:unpacked".to_owned()],
        view: view(),
        channels: vec![channel()],
    };
    let caps = Caps {
        interface: Interface::WebGpu,
        software: false,
        texture_edge: 8192,
        cube_edge: 2048,
        canvas: None,
        name: "a GPU".to_owned(),
    };
    let rectangle = Viewport {
        id: 1,
        look: Look::Z,
        x: 0.0,
        y: 0.0,
        width: 400.0,
        height: 300.0,
        background: Rgb::BLACK,
    };
    let stage = Stage {
        size: UVec2::new(800, 600),
        pixel_ratio: 2.0,
        background: Rgb::BLACK,
        pending: Rgb::BLACK,
        lines: Rgb::WHITE,
        viewports: vec![rectangle],
    };
    let tick = TickMessage {
        start: vec![JobMessage { id: 1, affinity: 7, rank: 0, request: "{}".to_owned() }],
        cancel: vec![2],
        report: Some(report()),
        wake: Some(1000.5),
        trouble: Some(Trouble::Lost("gone".to_owned())),
    };
    let colors = [ChannelColor::Solid(Rgb::WHITE), ChannelColor::Map(ColorMap::Viridis)];
    let path = || "0/c/0".to_owned();
    let (window, range) = (Window::new(20.0, 900.0), Window::new(0.0, 4095.0));
    let (middle, outside) = (Some(UVec3::new(12, 30, 4)), Some(0.0));
    let (is_final, looks_like_labels) = (true, Some(true));
    let contrast = Contrast { window, range, is_final, middle, outside, looks_like_labels };
    let planes = vec![0, 2, 4];
    let otsu = Otsu { code: 1310.0, samples: 1 << 20, planes, is_exact: false, is_usual: true };
    vec![
        // From the engine to the host.
        ("opened", "Whole<P.Opened>", json(opened)),
        ("gpu", "Whole<P.GpuDescription>", json(GpuDescription::new(&caps))),
        ("tick", "Whole<P.TickMessage>", json(tick)),
        (
            "troubles",
            "Kinds<P.Trouble>",
            every!(Trouble: Lost { 0: path() }, Memory { 0: path() }, Fault { 0: path() }),
        ),
        (
            "readerEvents",
            "Kinds<P.ReaderEvent>",
            every!(EventMessage:
                Fetch {
                    id: 1,
                    path: path(),
                    range: Some("bytes=-20".to_owned()),
                    limit: 20,
                    samples: 4096,
                    is_fresh: true
                },
                Abort { id: 1 },
                Block { job: 1 },
                Values { job: 1, values: vec![Value { code: Some(path()), physical: Some(1.5) }] },
                Histogram { job: 1, histogram: Histogram::of([1.0, 2.0].into_iter(), 2) },
                Contrast { job: 1, contrast: Some(contrast) },
                Otsu { job: 1, otsu: Some(otsu) },
                Failed { job: 1, failure: Failure::Damaged, message: path() },
                Working,
                Idle,
            ),
        ),
        (
            "videoSteps",
            "Kinds<P.VideoStep>",
            every!(StepMessage:
                Fetch { part: Some(1), limit: 20, is_fresh: true },
                Abort { part: Some(1) },
                Start { is_in_software: true },
                Decode { stamp: 1, is_key: true },
                Finish,
                Chunk { id: 1 },
                Failed { id: 1, failure: Failure::Damaged },
                Idle,
            ),
        ),
        ("states", "Names<P.ViewportState>", every!(State: Loading, Preview, Complete, Incomplete)),
        (
            "savings",
            r#"Names<NonNullable<P.ViewportReport["detail"]["saving"]>>"#,
            every!(Saving: On, Off),
        ),
        (
            "ignored",
            "Kinds<P.Ignored>",
            every!(Ignored: Time, Focus, UnknownChannel { channel: 9 },
                RepeatedChannel { channel: 1 }, SurplusChannel { channel: 2 }),
        ),
        ("directions", "Names<P.Direction>", every!(Direction: R, L, A, P, S, I)),
        (
            "anatomies",
            r#"Names<NonNullable<P.Opened["anatomy"][0]>>"#,
            every!(Anatomy: Axial, Coronal, Sagittal),
        ),
        ("voxels", "Names<P.VoxelType>", every!(VoxelType: U8, U16, I16, U32, F32)),
        ("semantics", "Names<P.Semantics>", every!(Semantics: Intensity, Labels, Rgb)),
        (
            "reductions",
            "Names<P.Reduction>",
            every!(Reduction: Unknown, None, Mean, Sample, Maximum, Mode),
        ),
        (
            "registrations",
            r#"Names<P.SourceInfo["registration"]>"#,
            every!(Registration: Declared, Assumed),
        ),
        ("frames", r#"Names<P.SourceInfo["space"]["frame"]>"#, every!(SpaceFrame: Image, Patient)),
        // From the host to the engine.
        (
            "failures",
            "Names<P.Failure>",
            every!(Failure: Server, Damaged, Offline, NotAllowed, SignedOut, Changed),
        ),
        (
            "machine",
            "Whole<P.Machine>",
            json(Machine { memory_gb: Some(8.0), handheld: false, workers: 4 }),
        ),
        ("stage", "Whole<P.Stage>", json(stage)),
        ("view", "Whole<P.View>", json(view())),
        ("colors", r#"P.ChannelView["color"][]"#, json(colors)),
        (
            "gestures",
            "Kinds<P.Gesture>",
            every!(Gesture:
                Pan { dx: 1.0, dy: 2.0 },
                Zoom { factor: 2.0, x: 1.0, y: 2.0 },
                Orbit { dx: 1.0, dy: 2.0 },
                Fit,
                Look { from: Viewpoint::Front },
                Perspective { field_of_view: Some(30.0) },
                Place { camera: Camera::Plane(plane()), fitted: true },
            ),
        ),
        (
            "cameras",
            "Kinds<P.Camera>",
            every!(Camera: Plane { 0: plane() }, Volume { 0: volume() }),
        ),
        (
            "viewpoints",
            r#"Names<Extract<P.Gesture, { kind: "look" }>["from"]>"#,
            every!(Viewpoint: Front, Top, Side, Tilted),
        ),
        ("looks", "Names<P.Look>", every!(Look: X, Y, Z, Volume)),
        ("modes", "Names<P.VolumeMode>", every!(VolumeMode: Maximum, Mean, Composite, Surface)),
        ("details", r#"Names<P.VolumeStyle["detail"]>"#, every!(Detail: Screen, Full)),
        ("projections", "Names<P.Projection>", every!(Projection: Maximum, Minimum, Mean)),
        ("mixings", r#"Names<NonNullable<P.View["mixing"]>>"#, every!(Mixing: Add, Maximum)),
        (
            "interpolations",
            r#"Names<NonNullable<P.View["interpolation"]>>"#,
            every!(Interpolation: Nearest, Linear),
        ),
        (
            "conventions",
            r#"Names<NonNullable<P.View["convention"]>>"#,
            every!(Convention: Neurological, Radiological, AsStored),
        ),
        ("playings", r#"Names<NonNullable<P.View["playing"]>>"#, every!(Playing: X, Y, Z, Time)),
        (
            "colorMaps",
            "Names<P.ColorMapName>",
            every!(ColorMap: Gray, Viridis, Magma, Inferno, Plasma, Cividis, Coolwarm),
        ),
    ]
}

/// The random scenes take one of them.
#[test]
fn the_list_of_all_colour_maps_is_complete() {
    let (.., maps) = examples().into_iter().find(|(name, ..)| *name == "colorMaps").unwrap();
    assert_eq!(maps.as_object().unwrap().len(), ColorMap::ALL.len());
}

#[test]
fn the_host_has_the_same_types() {
    let mut text = HEADER.to_owned();
    for (name, host_type, example) in examples() {
        let example = serde_json::to_string_pretty(&example).unwrap();
        writeln!(text, "\nexport const {name}: {host_type} = {example};").unwrap();
    }
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(FILE);
    if std::env::var_os("WRITE_EXAMPLES").is_some() {
        std::fs::write(&path, &text).unwrap();
    }
    let present = std::fs::read_to_string(&path).unwrap_or_default();
    assert!(present == text, "{FILE} is out of date. Its first line says how to write it anew.");
}
