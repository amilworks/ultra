/**
 * What the threads of the Lens engine say to each other.
 *
 * The first part mirrors types of the Rust engine (`engine/crates`). They travel as JSON.
 * The second part is the messages between the main thread and the workers.
 */

export type Vec2 = [number, number];
export type Vec3 = [number, number, number];

// ---------------------------------------------------------------------------
// The source: what a file contains. `engine/crates/lens-core/src/source.rs`
// ---------------------------------------------------------------------------

export type VoxelType = "u8" | "u16" | "i16" | "u32" | "f32";
export type Semantics = "intensity" | "labels" | "rgb";

export interface LevelGeometry {
  /** Samples along x, y and z. */
  size: Vec3;
  /** Level-0 samples per sample of this level. */
  scale: Vec3;
  /** Level-0 position of this level's first sample. */
  offset: Vec3;
}

/** How the samples of a coarser level were made from the finer ones. */
export type Reduction = "unknown" | "none" | "mean" | "sample" | "maximum" | "mode";

export interface ChunkShape {
  x: number;
  y: number;
  z: number;
  c: number;
  t: number;
}

export interface SourceLevel {
  geometry: LevelGeometry;
  /** The unit in which the file can be read. */
  chunk: ChunkShape;
  /** What holds several of them and arrives as a whole if most are needed, if there is such. */
  container: ChunkShape | null;
  /** Chunks in which the same samples are there again for slices across x, y and z. `null` if such
   * a slice is cut from the others. */
  across: [ChunkShape | null, ChunkShape | null, ChunkShape | null];
  reduction: Reduction;
  /** Whether the server computes it from a stack when somebody asks for a part. */
  computed: boolean;
}

export interface DisplayWindow {
  /** The physical value shown darkest. */
  low: number;
  /** The physical value shown brightest. */
  high: number;
}

export interface SourceChannel {
  name: string | null;
  /** Such as `#00ff66`. */
  color: string | null;
  window: DisplayWindow | null;
  active: boolean | null;
  /** Whether dark and bright change places, as in a scan in which 0 is white. */
  invert: boolean;
  /** `physical = slope * code + intercept`. */
  scale: { slope: number; intercept: number };
  unit: string | null;
}

export interface SourceInfo {
  voxel: VoxelType;
  /** Whether bricks hold the file's numbers exactly. */
  exact: boolean;
  semantics: Semantics;
  /** Finest first. */
  levels: SourceLevel[];
  registration: "declared" | "assumed";
  channels: SourceChannel[];
  times: number;
  timeAxis: { step: number; unit: string | null } | null;
  /** Whether the time points are the pictures of a video. */
  isFilm: boolean;
  space: {
    /** Column by column: three columns of the matrix, then the translation. */
    indexToWorld: number[];
    unit: string | null;
    frame: "image" | "patient";
  };
  noData: number | null;
  initialTime: number;
  initialIndex: Vec3;
}

/** What a slice is called in a patient. */
export type Anatomy = "axial" | "coronal" | "sagittal";

/** What a data worker knows after reading a document. */
export interface Opened {
  info: SourceInfo;
  /** The type of the samples in the file, such as `uint16`. */
  dataType: string;
  /** In their short form. `length` is `px`, `voxels` or `units` if the file names none. */
  units: { length: string; time: string | null };
  /** For slices across x, y and z. */
  anatomy: [Anatomy | null, Anatomy | null, Anatomy | null];
  /** When each time point begins, in the unit of time, if the steps are not all alike. */
  moments: number[] | null;
  name: string | null;
  /** The pictures of a store that holds several. */
  images: { path: string; name: string | null }[];
  /** Codes from `engine/docs/wire.md`, section 4. */
  notes: string[];
  /** A view to start with. It says everything about a volume. */
  view: View & { volume: VolumeStyle };
  /** How each channel is shown at first, in the view or not. */
  channels: ChannelView[];
}

/** Why data does not arrive. `engine/crates/lens-core/src/failure.rs` */
export type Failure =
  /** Something is wrong with the server, or it says nothing more. Tried again a few times. */
  | "server"
  /** It cannot be decoded. Also the answer to a question about a place outside the data. */
  | "damaged"
  /** The server cannot be reached. Everything waits, and is tried again. */
  | "offline"
  /** Nothing more is requested. */
  | "not-allowed"
  /** Nothing more is requested until somebody has signed in and `retry()` is called. */
  | "signed-out"
  /** The file was replaced since it was opened. It has to be opened again. */
  | "changed";

// ---------------------------------------------------------------------------
// The view: what is shown, and the stage: where. `engine/crates/lens-core/src/view.rs`
//
// Numbers of channels, time points, slices, viewports and pixels are whole. Colours are
// `#rrggbb`. A view, stage or gesture with an unknown field or a wrong type changes nothing,
// and only `onFault` says so.
// ---------------------------------------------------------------------------

export type ColorMapName =
  | "gray"
  | "viridis"
  | "magma"
  | "inferno"
  | "plasma"
  | "cividis"
  | "coolwarm";

export interface ChannelView {
  channel: number;
  /** In physical units. Without one the channel is loaded but not drawn, and the viewport stays
   * `loading`. `low` above `high` swaps dark and bright. */
  window: DisplayWindow | null;
  /** Above 1 the middle is brighter. 0.05 to 8, and 1 if left out. */
  gamma?: number;
  invert?: boolean;
  color: { solid: string } | { map: ColorMapName };
  /** Whether slices mark what is darker or brighter than the window. `false`, if left out. */
  marks?: boolean;
}

export type VolumeMode = "maximum" | "mean" | "composite" | "surface";
export type Projection = "maximum" | "minimum" | "mean";

/** Brightness runs from 0 to 1 in the display window. */
export interface VolumeStyle {
  /** `maximum`, if left out. */
  mode: VolumeMode;
  /** For `composite`: over one finest sample distance the brightest value has the opacity
   * `1 - exp(-density)`. 0 to 1000, and 0.1 if left out. */
  density: number;
  /** For `composite`: the brightness below which nothing is seen. 0 to 0.999, and 0.08 if left
   * out. */
  floor: number;
  /** For `surface`: its brightness. 0 to 1, and 0.5 if left out. */
  surface: number;
  /** From 0, which is flat, to 1, and 0.6 if left out. Never for `maximum` and `mean`. */
  lighting: number;
  /** The visible part along x, y and z, from 0 to 1. */
  clip: [Vec2, Vec2, Vec2];
  /** For `composite`: whether a cut shows the slice it exposes. `true`, if left out. */
  cutFaces: boolean;
  /** `screen`, if left out: as fine as the screen. `full`: the finest level that fits into
   * memory. */
  detail: "screen" | "full";
  /** `linear`, if left out. */
  interpolation: "nearest" | "linear";
}

/** Labels are never linear and have no slab, and only the first of their channels is shown.
 * Colour pictures are always red, green and blue, and a volume of them is `mean` or
 * `composite`. */
export interface View {
  time: number;
  /** The point all slices pass through, in level-0 samples. Sample `i` reaches from `i - 0.5` to
   * `i + 0.5`. */
  focus: Vec3;
  /** Drawn in this order. At most 8. */
  channels: ChannelView[];
  /** `add`, if left out. */
  mixing?: "add" | "maximum";
  /** Between the samples of a slice. `linear`, if left out. */
  interpolation?: "nearest" | "linear";
  /** `neurological`, if left out. What is not a patient is always shown as it is stored. */
  convention?: "as-stored" | "neurological" | "radiological";
  /** Slices that are shown as one, for pictures across x, y and z. The focus is in the middle. */
  slab?: { slices: Vec3; projection: Projection };
  /** Beside other pictures on a phone. `full`: slices are never shown coarser to load less.
   * `screen`, if left out. */
  sliceDetail?: "screen" | "full";
  volume?: Partial<VolumeStyle>;
  /** Lines where the other slices on the stage are. `false`, if left out. */
  crosshair?: boolean;
  /** What the page goes through step by step, by itself: the slices across an axis, or time. The
   * next steps are loaded ahead, after the last one the first. The step before stays on screen
   * until the next one has no holes. */
  playing?: "x" | "y" | "z" | "time" | null;
  /** How long each of these steps is meant to stay on screen, in milliseconds. What plays may then
   * be coarser than the screen, so that it comes in time. If left out, each step takes as long as
   * all its details need. */
  stepMs?: number | null;
}

/** What a view asks for and the source does not have. */
export type Ignored =
  /** There is no such time point. The last one is shown. */
  | { kind: "time" }
  /** It is outside the data. The nearest place inside is shown. */
  | { kind: "focus" }
  /** There is no such channel. */
  | { kind: "unknown-channel"; channel: number }
  /** It is in the list twice. The first entry counts. */
  | { kind: "repeated-channel"; channel: number }
  /** More channels than can be drawn at once. */
  | { kind: "surplus-channel"; channel: number };

export type Look = "x" | "y" | "z" | "volume";

/** A rectangle of the canvas, in CSS pixels. */
export interface Viewport {
  /** Stable while the viewport is the same one. */
  id: number;
  look: Look;
  x: number;
  y: number;
  width: number;
  height: number;
  /** Shown where there is no data. */
  background: string;
}

export interface Stage {
  /** The canvas in device pixels, which are whole. One larger than `GpuDescription.textureEdge`
   * gets fewer pixels. */
  size: Vec2;
  /** Device pixels per CSS pixel. */
  pixelRatio: number;
  /** Shown between the viewports. */
  background: string;
  /** Shown in slices where data has not arrived yet. */
  pending: string;
  /** The colour of all lines. */
  lines: string;
  /** They do not overlap. At most 8. */
  viewports: Viewport[];
}

export interface PlaneCamera {
  kind: "plane";
  normal: "x" | "y" | "z";
  center: Vec3;
  /** World units per CSS pixel. */
  scale: number;
}

export interface VolumeCamera {
  kind: "volume";
  orientation: [number, number, number, number];
  center: Vec3;
  scale: number;
  fieldOfView: number | null;
}

export type Camera = PlaneCamera | VolumeCamera;

/** Standard places to see a volume from. */
export type Viewpoint = "tilted" | "front" | "top" | "side";

/** A camera movement in a viewport on the stage. Positions and distances are CSS pixels of the
 * canvas. */
export type Gesture =
  | { kind: "pan"; dx: number; dy: number }
  | { kind: "zoom"; factor: number; x: number; y: number }
  | { kind: "orbit"; dx: number; dy: number }
  | { kind: "fit" }
  | { kind: "look"; from: Viewpoint }
  /** In degrees, from 1 to 120. `null` stands for parallel rays. */
  | { kind: "perspective"; fieldOfView: number | null }
  /** Puts back a camera from a report, in whichever viewport. There is one for all slices and one
   * for the volume. */
  | { kind: "place"; camera: Camera; fitted: boolean };

// ---------------------------------------------------------------------------
// The report: what is on screen. `engine/crates/lens-plan/src/report.rs`
// ---------------------------------------------------------------------------

export interface Report {
  /** One for every viewport that has pixels. They tell about what the view asks for, which may
   * not have arrived. */
  viewports: ViewportReport[];
  /** The time point and the slices on screen. While others load or are drawn, the previous ones. */
  shown: { time: number; slices: Vec3 };
  /** The channels that are drawn, in all viewports or in some of them. Others are missing until
   * they can be shown without holes. */
  channels: number[];
  ignored: Ignored[];
  /** Requests in progress. */
  loading: number;
  /** The most serious reason why something in sight does not arrive. */
  problem: Failure | null;
  /** Whether the canvas still has the picture of a source that was left, and nothing of this
   * one. */
  keepsPicture: boolean;
}

export type ViewportState =
  /** Some of it has nothing to show yet, or nothing has been drawn. */
  | "loading"
  /** Coarser data stands in for some of it. */
  | "preview"
  /** Everything has arrived. */
  | "complete"
  /** Nothing more will arrive, although something is missing. */
  | "incomplete";

export interface ViewportReport {
  id: number;
  state: ViewportState;
  /** Whether it is the exact picture. Before that it is a preview, drawn faster, or the picture of
   * the step before. */
  exact: boolean;
  camera: Camera;
  /** Whether the camera shows everything and follows the size of the viewport. */
  fitted: boolean;
  /** Only for a volume: the standard viewpoint it is seen from, until somebody turns it. */
  from: Viewpoint | null;
  /** Device pixels per level-0 sample, along the axis with the finest samples. */
  zoom: number;
  /** A length to draw next to the picture, in CSS pixels. `null` in perspective, where it would be
   * right at one depth only. */
  scaleBar: { label: string; pixels: number } | null;
  detail: {
    /** The level that is shown once everything has arrived. */
    level: number;
    /** Level-0 samples per sample of `level`. */
    factor: Vec3;
    reduction: Reduction;
    /** Whether a finer level would suit the pixels but does not fit into memory. */
    limited: boolean;
    /** Whether a slice is shown coarser than its pixels ask for, so that a phone loads less. `off`:
     * it would be, but the view asks for all of it. */
    saving: "on" | "off" | null;
    /** Whether it is shown coarser than otherwise because it plays, so that every step comes in
     * time. */
    keepsPace: boolean;
  };
  /** Only for slices. */
  plane: PlaneReport | null;
  channels: ChannelReport[];
}

/** A direction in the patient. */
export type Direction = "R" | "L" | "A" | "P" | "S" | "I";

export interface PlaneReport {
  /** The level-0 position under every CSS pixel of the canvas: `origin + x * du + y * dv`, counted
   * from the corner of the canvas. */
  frame: { origin: Vec3; du: Vec3; dv: Vec3 };
  /** The level-0 slices that the picture stands for: the first one and their number. `[0, 0]`
   * where the level on screen has no samples. */
  slices: Vec2;
  /** What lies at the left, right, top and bottom edge. */
  edges: [Direction, Direction, Direction, Direction] | null;
  /** Whether it is cut from what the volume has brought of level 0, and not from the chunks that
   * are there for slices across this axis. Only the usual chunks have been loaded then. */
  fromVolume: boolean;
}

/** The bricks of one channel in sight. */
export interface ChannelReport {
  channel: number;
  wanted: number;
  /** Those that will still arrive. */
  pending: number;
  /** Those that could not be loaded. */
  failed: number;
  /** Those that do not fit into memory. */
  leftOut: number;
  /** Those for which the file has no data in some places. Its fill value stands there. */
  absent: number;
  /** Whether some samples in those that have arrived have no value. */
  gaps: boolean;
  /** Whether there is something of it to show everywhere, be it coarser than wanted. */
  covered: boolean;
  /** The smallest and the largest physical value in those that have arrived, and in the coarser
   * ones that stand in for the others. They reach a little beyond the picture. */
  range: Vec2 | null;
}

/** What the browser knows about the machine. `engine/crates/lens-engine/src/machine.rs` */
export interface Machine {
  memoryGb: number | null;
  handheld: boolean;
  workers: number;
}

export interface GpuDescription {
  interface: "webgpu" | "webgl" | "native";
  /** Whether a program imitates the GPU. */
  software: boolean;
  /** Often empty. */
  name: string;
  /** The longest edge of a canvas. */
  textureEdge: number;
}

/** `engine/crates/lens-web-render/src/message.rs` */
export type Trouble =
  /** The device is gone. */
  | { kind: "lost"; message: string }
  /** There is not enough memory. */
  | { kind: "memory"; message: string }
  /** A command failed. The picture may be wrong. */
  | { kind: "fault"; message: string };

export interface TickMessage {
  /** Blocks to read. Those with the same `affinity` need the same chunk. */
  start?: { id: number; affinity: number; rank: number; request: string }[];
  cancel?: number[];
  report?: Report;
  /** When to tick again, on the clock of `performance.now()`. */
  wake?: number;
  trouble?: Trouble;
}

/** One sample of one channel, exactly as it is stored. */
export interface SampleValue {
  /** All digits. `null` if the sample has no value. */
  code: string | null;
  physical: number | null;
}

/** How often values occur, in equal bins from `low` to `high`. */
export interface Histogram {
  low: number;
  high: number;
  counts: number[];
}

/** How to show a channel, judged by its samples. `engine/crates/lens-data/src/contrast.rs` */
export interface Contrast {
  window: DisplayWindow;
  /** The smallest and the largest value that was seen. The channel may hold others. */
  range: DisplayWindow;
  /** Whether there is nothing else to look at. Otherwise this is what a glance has shown. */
  isFinal: boolean;
  /** The slices across x, y and z in the middle of all in which samples differ, at the time point
   * that a file shows first, or at the nearest one that was looked at. `null` if there are none,
   * and at a glance that is not final, unless it has found labels. Nobody looks at those again. */
  middle: Vec3 | null;
  /** The median of the samples at the outer faces of the data. `null` if most of them have no
   * value, if none was looked at, and at a glance that is not final. */
  outside: number | null;
  /** Whether the samples look like labels, the numbers of objects. Only those of a file with one
   * channel can. `null` if a glance that is not final has shown too little to tell, and for what is
   * in sight. `engine/crates/lens-data/src/labels.rs` */
  looksLikeLabels: boolean | null;
}

/** What is on screen: samples of level 0 at one time point, and the level they are drawn from. */
export interface InSight {
  time: number;
  level: number;
  /** The first sample along x, y and z, and the one behind the last. */
  from: Vec3;
  to: Vec3;
}

/** The threshold that divides the samples of a channel best in two, at one time point.
 * `engine/crates/lens-data/src/otsu.rs` */
export interface Otsu {
  /** A stored number and not a value. What lies above it is the brighter part. */
  code: number;
  /** How many samples were compared. */
  samples: number;
  /** The slices across z that they are from, counted from 0. */
  planes: number[];
  /** Whether these are all samples of the time point. */
  isExact: boolean;
  /** Whether they are the ones that the previous viewer takes. In a very large file others are
   * taken, or there would be too much to load. */
  isUsual: boolean;
}

/** `engine/crates/lens-web-data/src/message.rs` */
export type ReaderEvent =
  | {
      kind: "fetch";
      id: number;
      path: string;
      range?: string;
      limit: number;
      /** How many samples of the picture it brings. */
      samples: number;
      /** Whether the server itself has to answer, because what a cache has may be no good. */
      isFresh: boolean;
    }
  | { kind: "abort"; id: number }
  | { kind: "block"; job: number }
  | { kind: "values"; job: number; values: SampleValue[] }
  | { kind: "histogram"; job: number; histogram: Histogram | null }
  | { kind: "contrast"; job: number; contrast: Contrast | null }
  | { kind: "otsu"; job: number; otsu: Otsu | null }
  | { kind: "failed"; job: number; failure: Failure; message: string }
  | { kind: "working" }
  | { kind: "idle" };

/** What the reader of videos wants next. `part` is a part of the file, or `null` for the list of its
 * pictures. `engine/crates/lens-web-video/src/message.rs` */
export type VideoStep =
  | { kind: "fetch"; part: number | null; limit: number; isFresh: boolean }
  | { kind: "abort"; part: number | null }
  /** The decoder forgets everything. */
  | { kind: "start"; isInSoftware: boolean }
  | { kind: "decode"; stamp: number; isKey: boolean }
  /** The decoder gives away what it has held back. */
  | { kind: "finish" }
  | { kind: "chunk"; id: number }
  | { kind: "failed"; id: number; failure: Failure }
  | { kind: "idle" };

// ---------------------------------------------------------------------------
// Messages between threads
// ---------------------------------------------------------------------------

/** A file, as `GET /v2/uploads/{id}/lens` describes it. */
export interface LensDocument {
  /** The answer, unread. */
  text: string;
  /** The absolute address it came from. The store's address is relative to it. */
  url: string;
  /** Headers for every request, such as an API key. */
  headers: Record<string, string>;
}

export type GraphicsInterface = "webgpu" | "webgl";

export type RenderCommand =
  /** Loads its part of the program already, while the module is still on its way. */
  | { kind: "prepare"; graphics: GraphicsInterface }
  | {
      kind: "init";
      module: WebAssembly.Module;
      graphics: GraphicsInterface;
      canvas: OffscreenCanvas;
      /** One to every data worker. */
      ports: MessagePort[];
      machine: Machine;
      /** How often the GPU was lost before. */
      retreat: number;
      /** Whether programs may be compiled that nobody needs yet. Not after a renderer has stopped,
       * because one of them may have been the reason. */
      mayCompileAhead: boolean;
    }
  /** `file` is the number under which the data workers know it, and the first `readers` of them read
   * it. */
  | { kind: "open"; file: number; info: SourceInfo; readers: number }
  /** Empties the canvas. A picture that is kept stays until there is one of the next file, and for
   * a quarter of a second at most. */
  | { kind: "close"; keepsPicture: boolean }
  | { kind: "view"; view: View }
  | { kind: "stage"; stage: Stage }
  | { kind: "gesture"; viewport: number; gesture: Gesture }
  | { kind: "retry" }
  /** Another data worker is there in the place of the one with this number. What that has not
   * answered is asked again. */
  | { kind: "reader"; index: number; port: MessagePort }
  /** Takes the picture when it is at rest, and in any case after `withinMs`. */
  | { kind: "capture"; id: number; withinMs: number };

export interface CapturedPixels {
  width: number;
  height: number;
  /** Red, green, blue and 255 for every pixel. */
  pixels: Uint8Array<ArrayBuffer>;
  /** Whether the time was up before the picture was at rest. It may be coarser than wanted, lack
   * something, or show what was asked for before. */
  isUnfinished: boolean;
}

export type RenderEvent =
  | { kind: "ready"; gpu: GpuDescription }
  /** Comes when something in it has changed, and after every view, gesture and stage. */
  | { kind: "report"; file: number; report: Report }
  | { kind: "captured"; id: number; captured: CapturedPixels | null }
  /** A command was not understood. The engine goes on. */
  | { kind: "fault"; message: string }
  /** The worker is of no use any more. */
  | { kind: "stopped"; reason: RenderStop; message: string };

export type RenderStop =
  /** A part of the program did not arrive. */
  | "download"
  /** The GPU did not open. */
  | "no-gpu"
  | Trouble["kind"]
  /** The program has ended. */
  | "crash";

export type DataCommand =
  | { kind: "init"; module: WebAssembly.Module }
  /** The renderer asks through this port from now on. */
  | { kind: "connect"; port: MessagePort }
  | {
      kind: "open";
      /** Counted up from file to file. Named in the answer and by the renderer. */
      file: number;
      document: LensDocument;
      cacheMib: number;
      fetches: number;
      /** The same if it is a video. One decoder makes all of its chunks, so only one worker reads it.
       * The others have `null` here, and say nothing then. */
      alone: { cacheMib: number; fetches: number } | null;
    }
  | { kind: "close" }
  /** It is read from the chunks that slices across the axis `across` are cut from: 0, 1 or 2. */
  | {
      kind: "probe";
      id: number;
      time: number;
      index: Vec3;
      across: number;
      channels: number[];
    }
  | { kind: "measure"; id: number; channel: number; bins: number; range: DisplayWindow | null }
  /** A glance looks at a few places only, for the first picture. */
  | { kind: "contrast"; id: number; channel: number; isGlance: boolean }
  /** The answer is that of `contrast`. */
  | { kind: "contrastInSight"; id: number; channel: number; sight: InSight; isGlance: boolean }
  | { kind: "otsu"; id: number; time: number; channel: number }
  | { kind: "cancel"; id: number };

export type DataEvent =
  /** `isShared` says whether the other workers read it as well. */
  | { kind: "opened"; file: number; opened: Opened; isShared: boolean }
  | { kind: "refused"; file: number; message: string }
  /** No file is open. `memory` is what the module has taken until now, in bytes. It never gives any
   * back. */
  | { kind: "closed"; memory: number }
  | { kind: "values"; id: number; values: SampleValue[] }
  | { kind: "histogram"; id: number; histogram: Histogram | null }
  | { kind: "contrast"; id: number; contrast: Contrast | null }
  | { kind: "otsu"; id: number; otsu: Otsu | null }
  | { kind: "failed"; id: number; failure: Failure; message: string }
  | { kind: "stopped"; message: string };

/** From the renderer to a data worker. */
export type BlockCommand =
  | { kind: "read"; file: number; job: number; rank: number; request: string }
  | { kind: "cancel"; job: number };

/** From a data worker to the renderer. */
export type BlockEvent =
  | {
      kind: "block";
      job: number;
      stats: Float64Array;
      samples: Uint8Array;
      /** What the server has sent since the last block: so many samples. What the browser had
       * kept does not count. */
      sent: number;
      /** How long the server took to begin with an answer, in milliseconds. The shortest time
       * since the last block, if there was an answer. */
      waited?: number;
    }
  | { kind: "failed"; job: number; failure: Failure }
  /** A decoder is at work, although there is no block yet. */
  | { kind: "alive" };
