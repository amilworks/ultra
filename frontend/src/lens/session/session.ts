/**
 * One open file: what has been set, what is on screen, and what has been found out.
 *
 * It stands between the interface and the engine. The interface changes the state with an
 * `Edit` or moves the picture with a `Gesture`; the session tells the engine once per frame:
 * the stage first, then the view, then the gestures in their order. Only a new size of the stage
 * does not wait. What the engine reports goes into the stores, and each part of the screen follows
 * only what it shows.
 */
import { LensDataError, type LensEngine } from "../engine/client";
import type {
  Camera,
  CapturedPixels,
  Contrast,
  Failure,
  Gesture,
  InSight,
  Look,
  PlaneReport,
  Report,
  Stage,
  Vec2,
  Vec3,
  View,
} from "../engine/protocol";
import type { ChannelFindings } from "../model/contrast";
import { speedOf, type Course } from "../model/course";
import { inSight } from "../model/inSight";
import {
  axisOf,
  layTiles,
  middleOf,
  tileAt,
  toStage,
  VOLUME,
  type Surface,
  type Tile,
} from "../model/layout";
import { isInside, isOnTile, pixelOf, placeAt, viewportOf } from "../model/overlay";
import { nearestSample, type Axis, type LensFile } from "../model/source";
import type { Edit, LensState, Spot } from "../model/state";
import { slicesIn, toView, type Convention, type Going } from "../model/view";
import { isEnd } from "../model/words";
import { createStore, isAlike, type Store } from "../store";
import { Beginning } from "./beginning";
import { Masks, type MaskStore } from "./masks";
import { Notices } from "./notices";
import { patiently } from "./patience";
import { Player } from "./player";
import { Readings, type Place, type Reader } from "./readings";
import { Windows } from "./windows";

export type SessionEngine = Pick<
  LensEngine,
  | "setView"
  | "setStage"
  | "gesture"
  | "retry"
  | "probe"
  | "measure"
  | "contrast"
  | "contrastInSight"
  | "otsu"
  | "capture"
>;

export interface KeptCamera {
  camera: Camera;
  /** Whether it shows everything and follows the size of the stage. */
  fitted: boolean;
}

/** What is kept of a file while another one is open. */
export interface Kept {
  file: LensFile;
  state: LensState;
  cameras: KeptCamera[];
  /** What was found out about the samples of each channel. */
  findings: ChannelFindings[];
}

/** What the engine was asked about the only channel of a file before the file was shown. */
export interface Looks {
  glance?: Promise<Contrast | null>;
  full?: Promise<Contrast | null>;
}

const idsOf = (tiles: { id: number }[] = []): number[] => tiles.map(({ id }) => id);

type Ask<Answer> = (signal?: AbortSignal) => Promise<Answer>;

/** Why nothing more can be read, and a question that had no answer because of that. */
interface Loss {
  failure: Failure;
  ask: Ask<unknown>;
  /** Whether it is asked again at the moment. */
  isAsked?: boolean;
}

export class LensSession {
  /** What has been set. Only `apply` changes it. */
  readonly state: Store<LensState>;
  /** The newest words of the engine about this file. `null` until the first. */
  readonly report: Store<Report | null> = createStore<Report | null>(null);
  readonly tiles: Store<Tile[]> = createStore<Tile[]>([]);
  /** Whether a video is being made, which goes through the steps. */
  readonly isFilmed: Store<boolean> = createStore(false);
  readonly windows: Windows;
  readonly masks: Masks;
  readonly readings: Readings;
  readonly notices: Notices;
  readonly player: Player;

  private readonly beginning: Beginning | null;
  private readonly cameras = new Map<Camera["kind"], KeptCamera>();
  private convention: Convention;
  /** What is gone through step by step at the moment. */
  private course: Course | null = null;
  private surface: Surface | null = null;
  private pointer: Vec2 | null = null;
  /** The tile that the keys act on, and whether the focus came to it by keyboard. */
  private focus: { id: Tile["id"]; isByKeyboard: boolean } | null = null;
  private readonly end = new AbortController();

  /** What the engine has been told, and what it has to be told. */
  private told: { stage: Stage | null; view: View | null } = { stage: null, view: null };
  private readonly gestures: { viewport: number; gesture: Gesture }[] = [];
  private frame = 0;

  /** Set while nothing more can be read. What was loaded before still can, so only the same
   * question tells whether this is over. */
  private loss: Loss | null = null;

  constructor(
    readonly file: LensFile,
    private readonly engine: SessionEngine,
    { state, cameras, findings, looks = {}, masks = null, isNew, convention }: {
      state: LensState;
      cameras: KeptCamera[];
      findings?: ChannelFindings[];
      looks?: Looks;
      /** Where the masks of the picture are saved. */
      masks?: MaskStore | null;
      /** Whether it has not been open before. */
      isNew: boolean;
      convention: Convention;
    },
  ) {
    this.convention = convention;
    this.state = createStore(state);
    this.notices = new Notices(file);
    /** A look that has begun already. It is there once: if it fails, the engine is asked again. */
    const begun = (kind: keyof Looks) => {
      const look = looks[kind];
      looks[kind] = undefined;
      return look;
    };
    const source: Pick<
      SessionEngine,
      "probe" | "measure" | "contrast" | "contrastInSight" | "otsu"
    > = {
      probe: (time, index, across, channels, signal) => {
        const isFromVolume = viewportOf(this.report.get(), across)?.plane?.fromVolume;
        // The volume loads the chunks that slices across z are cut from.
        const like = isFromVolume ? 2 : across;
        return this.hear((until) => engine.probe(time, index, like, channels, until), signal);
      },
      measure: (channel, question, signal) =>
        this.hear((until) => engine.measure(channel, question, until), signal),
      contrast: (channel, question, signal) =>
        this.hear((until) => {
          const look = begun(question?.isGlance ? "glance" : "full");
          return look ?? engine.contrast(channel, question, until);
        }, signal),
      contrastInSight: (channel, sight, question, signal) =>
        this.hear((until) => {
          const look = question?.isGlance ? begun("glance") : undefined;
          return look ?? engine.contrastInSight(channel, sight, question, until);
        }, signal),
      otsu: (time, channel, signal) =>
        this.hear((until) => engine.otsu(time, channel, until), signal),
    };
    const apply = (edit: Edit) => this.apply(edit);
    const sights = (look?: Look) => this.sights(look);
    this.windows = new Windows(file, source, this.state, apply, sights, findings);
    const load: MaskStore["load"] = (signal) =>
      this.hear((until) => (masks ? masks.load(until) : Promise.resolve([])), signal);
    const store = masks && { ...masks, load };
    this.masks = new Masks(file, source, this.state, apply, store);
    this.beginning = isNew ? new Beginning(this) : null;
    this.windows.findings.subscribe(() => this.beginning?.update());
    this.readings = new Readings(source);
    this.player = new Player(file, this.state, this.report, (edit) => {
      this.apply(edit);
      // In the same refresh in which the step before was seen.
      this.flush();
    });
    this.player.playing.subscribe(() => {
      const course = this.player.playing.get();
      this.goThrough(course);
      this.windows.onPlaying(course !== null);
      this.readAtPlace();
      this.refreshNotices();
    });
    for (const { camera, fitted } of cameras) {
      this.cameras.set(camera.kind, { camera, fitted });
      // It does not matter in which viewport.
      this.gestures.push({ viewport: 0, gesture: { kind: "place", camera, fitted } });
    }
    this.notices.update(state, null);
  }

  /** Whether another file has taken its place. Then nothing changes any more, and nothing is
   * told: the engine would take it for the other file. */
  get isClosed(): boolean {
    return this.end.signal.aborted;
  }

  /** What keeps something from being loaded. The picture may be complete, and the engine's report
   * silent, while nothing more can be read. */
  get problem(): Failure | null {
    return this.loss?.failure ?? this.report.get()?.problem ?? null;
  }

  // --- What the interface says ---

  apply(edit: Edit): void {
    if (this.isClosed) return;
    const before = this.state.get();
    const state = edit(before, this.file);
    if (state === before) return;
    this.state.set(state);
    this.arrange();
    this.windows.onEdit();
    this.masks.onEdit();
    this.player.onEdit();
    this.beginning?.update();
    this.refreshNotices();
    this.readAtPlace();
    this.schedule();
  }

  /** Moves the camera of a tile. */
  gesture(viewport: number, gesture: Gesture): void {
    const last = this.gestures[this.gestures.length - 1];
    if (last?.viewport === viewport && "dx" in last.gesture && last.gesture.kind === gesture.kind) {
      const { kind, dx, dy } = gesture as typeof last.gesture;
      last.gesture = { kind, dx: last.gesture.dx + dx, dy: last.gesture.dy + dy };
    } else {
      this.gestures.push({ viewport, gesture });
    }
    this.schedule();
  }

  setConvention(convention: Convention): void {
    this.convention = convention;
    this.schedule();
  }

  /** Says what is gone through step by step, by the player or for a video, so that the engine loads
   * the next steps ahead. `null` when that is over. */
  goThrough(course: Course | null): void {
    this.course = course;
    this.schedule();
  }

  private going(): Going | null {
    const { file, course } = this;
    if (course === null) return null;
    const isPlayed = this.player.playing.get() === course;
    return { course, stepMs: isPlayed ? 1000 / speedOf(file, this.state.get(), course) : null };
  }

  /** The place that the pictures are drawn to. One without a size changes nothing: the stage
   * is hidden for a while. */
  setSurface(surface: Surface): void {
    if (surface.width < 1 || surface.height < 1) return;
    this.surface = surface;
    this.arrange();
    // Without a view the engine shows nothing. And the browser squeezes the picture into the new
    // size until there is another.
    this.flush();
  }

  /** Where the pointer is on the stage. `null` when it has left. */
  setPointer(pointer: Vec2 | null): void {
    this.pointer = pointer;
    this.readAtPlace();
  }

  /** A tile has the focus now. If it came by keyboard, the middle of the tile stands in for the
   * pointer, until that moves or the focus leaves (`null`). */
  setFocus(id: Tile["id"] | null, isByKeyboard = false): void {
    if (id !== null) this.focus = { id, isByKeyboard };
    else if (this.focus) this.focus.isByKeyboard = false;
    if (isByKeyboard) this.pointer = null;
    this.readAtPlace();
  }

  /** Asks again for everything that could not be loaded. */
  retry(): void {
    if (this.isClosed) return;
    this.engine.retry();
    this.readAtPlace(true);
    this.windows.retry();
    const { loss } = this;
    if (!loss || loss.isAsked) return;
    loss.isAsked = true;
    const { signal } = this.end;
    const over = () => this.setLoss(null);
    // Somebody who is told of a damaged part has been let in again. Who reaches nobody may not be.
    patiently(() => this.hear(loss.ask, signal), signal)
      .then(over, ({ failure }) => isEnd(failure) || over())
      .finally(() => (loss.isAsked = false));
  }

  // --- What is where on the stage ---

  /** The tile that the keys act on: the one that had the focus last, else the first. */
  activeTile(): Tile | undefined {
    const tiles = this.tiles.get();
    return tiles.find(({ id }) => id === this.focus?.id) ?? tiles[0];
  }

  /** Where the slice of a tile lies. The same tile has another place in another view, so this
   * is not known before the engine has reported about the tiles as they are now. */
  planeOf(tile: Tile): PlaneReport | null {
    return this.isCurrent() ? (viewportOf(this.report.get(), tile.id)?.plane ?? null) : null;
  }

  /** Whether the report is about the pictures that are on the stage now. */
  private isCurrent(): boolean {
    const [reported, present] = [this.report.get()?.viewports, this.tiles.get()].map(idsOf);
    return !this.isClosed && isAlike(reported, present);
  }

  /** The place in the data under a pixel of the stage. `null` where there is no slice, and as
   * long as nothing is known about it. */
  spotAt(pixel: Vec2): Spot | null {
    const tile = tileAt(this.tiles.get(), ...pixel);
    return tile ? this.spotIn(tile, pixel) : null;
  }

  /** The same for the slice of a certain tile, which the pixel may lie outside of. While
   * another slice is on its way, the place is in the one on screen. */
  spotIn(tile: Tile, pixel: Vec2): Spot | null {
    const report = this.report.get();
    const plane = this.planeOf(tile);
    const across = axisOf(tile);
    if (!report || !plane || across === null) return null;
    const place = placeAt(plane.frame, pixel);
    place[across] = report.shown.slices[across];
    return { place, across, time: report.shown.time };
  }

  /** The pixel at which the point is seen in a tile. `null` if it is out of sight, or if nobody
   * has put one. */
  pointIn(tile: Tile): Vec2 | null {
    const { view, isPointSet, point } = this.state.get();
    const plane = this.planeOf(tile);
    if (!plane || (view === "2d" && !isPointSet)) return null;
    const pixel = pixelOf(plane.frame, point);
    return isOnTile(tile, pixel) ? pixel : null;
  }

  /** What is on screen of every slice, or of the volume, if that is not only beside them. Or of the
   * pictures with a certain look. */
  sights(wanted?: Look): InSight[] {
    if (!this.isCurrent()) return [];
    const { view, volume } = this.state.get();
    const isMeant = ({ id, look }: Tile) =>
      wanted ? look === wanted : id !== VOLUME || view === "volume";
    const tiles = this.tiles.get().filter(isMeant);
    return tiles.flatMap((tile) => inSight(this.file, volume, this.report.get(), tile) ?? []);
  }

  /** What reads the place that is under a pixel of the stage now, wherever the pointer goes
   * meanwhile. `null` where there is no data. */
  readerAt(pixel: Vec2): Reader | null {
    const place = this.placeOfSpot(this.spotAt(pixel));
    return place && ((signal) => this.readings.take(place, signal));
  }

  /** The pixels of the stage, as soon as the exact picture is there, or after `withinMs`, else 5
   * seconds, as it is then. What plays stops at the step on screen. Fails with an `AbortError` if the
   * file is left before that. */
  async capture(patience?: { withinMs: number }): Promise<CapturedPixels> {
    this.end.signal.throwIfAborted();
    this.player.pause();
    this.flush();
    return this.engine.capture(patience);
  }

  /** What is needed to go on with this file later. */
  keep(): Kept {
    return {
      file: this.file,
      state: this.state.get(),
      cameras: [...this.cameras.values()],
      findings: this.windows.findings.get(),
    };
  }

  close(): void {
    this.end.abort();
    this.player.close();
    cancelAnimationFrame(this.frame);
    this.windows.close();
    this.masks.close();
    this.readings.close();
    this.notices.close();
  }

  // --- What the engine says ---

  onReport(report: Report): void {
    if (this.isClosed) return;
    for (const { camera, fitted } of report.viewports) {
      this.cameras.set(camera.kind, { camera, fitted });
    }
    const before = this.report.get();
    this.report.set(report);
    this.windows.onReport(report);
    this.beginning?.update();
    this.refreshNotices();
    // What could not be read may be there now.
    this.readAtPlace(Boolean(before?.problem) && !report.problem);
    this.player.onReport();
  }

  // --- Between the two ---

  private arrange(): void {
    if (!this.surface) return;
    const tiles = layTiles(this.file, this.state.get(), this.surface);
    if (!isAlike(tiles, this.tiles.get())) this.tiles.set(tiles);
  }

  private schedule(): void {
    if (this.frame) return;
    this.frame = requestAnimationFrame(() => {
      this.frame = 0;
      this.flush();
    });
  }

  /** Tells the engine what is new. Nothing is said before the stage has a size, nor after the
   * file was left. */
  private flush(): void {
    if (!this.surface || this.isClosed) return;
    const stage = toStage(this.tiles.get(), this.surface);
    const view = toView(this.file, this.state.get(), this.convention, this.going());
    const isNewStage = !isAlike(stage, this.told.stage);
    const isNewView = !isAlike(view, this.told.view);
    const gestures = this.gestures.splice(0);
    if (!isNewStage && !isNewView && gestures.length === 0) return;
    if (isNewStage) this.engine.setStage(stage);
    if (isNewView) this.engine.setView(view);
    for (const { viewport, gesture } of gestures) this.engine.gesture(viewport, gesture);
    this.told = { stage, view };
  }

  // --- What cannot be read ---

  /** Asks about the data, and remembers why there is no answer. */
  private async hear<Answer>(ask: Ask<Answer>, signal?: AbortSignal): Promise<Answer> {
    try {
      return await ask(signal);
    } catch (error) {
      if (error instanceof LensDataError && isEnd(error.failure)) {
        this.setLoss({ failure: error.failure, ask });
      }
      throw error;
    }
  }

  private setLoss(loss: Loss | null): void {
    if (this.isClosed || loss?.failure === this.loss?.failure) return;
    this.loss = loss;
    this.refreshNotices();
  }

  private refreshNotices(): void {
    if (this.isClosed) return;
    const report = this.report.get();
    const isPlaying = this.player.playing.get() !== null;
    this.notices.update(this.state.get(), report && { ...report, problem: this.problem }, isPlaying);
  }

  // --- The reading ---

  /** Reads under the pointer. While that is not over the data, in the middle of the tile whose
   * focus came by keyboard, and else at the point. Nowhere in a video that plays: the decoder would have
   * to go back for each value, because the picture on screen may be a smaller one. */
  private readAtPlace(isNew = false): void {
    if (this.isClosed) return;
    if (this.file.opened.info.isFilm && this.player.playing.get() !== null) {
      this.readings.show(null);
      return;
    }
    const pointed = this.pointer && this.spotAt(this.pointer);
    const tile = this.focus?.isByKeyboard ? this.activeTile() : undefined;
    const middle = tile ? this.spotIn(tile, middleOf(tile)) : null;
    const place = this.placeOfSpot(pointed) ?? this.placeOfSpot(middle) ?? this.placeOfPoint();
    this.readings.show(place, isNew);
  }

  private placeOfSpot(spot: Spot | null): Place | null {
    return spot && isInside(this.file, spot.place)
      ? this.placeIn(nearestSample(this.file, spot.place), spot.across, spot.time)
      : null;
  }

  private placeOfPoint(): Place | null {
    const report = this.report.get();
    const { view, isPointSet, hasCrosshair, point, across } = this.state.get();
    const isVisible = view === "2d" ? isPointSet : view === "slices" && hasCrosshair;
    if (!report || !isVisible) return null;
    const { slices, time } = report.shown;
    if (view === "2d") {
      const sample: Vec3 = [...point];
      sample[across] = slices[across];
      return this.placeIn(sample, across, time);
    }
    // The words stay in the slice where they are.
    const seenAcross = this.readings.reading.get()?.across ?? this.file.directions[0].axis;
    return this.placeIn(slices, seenAcross, time);
  }

  /** A sample as the slice across an axis shows it, with those before and behind it that are
   * shown as one. `engine/docs/picture.md` */
  private placeIn(sample: Vec3, across: Axis, time: number): Place {
    const { shown, thickness, projection } = this.state.get();
    const { size, isLabels, isRgb } = this.file;
    const place: Place = { sample, time, across, channels: shown };
    const wanted = isLabels ? 1 : slicesIn(this.file, thickness)[across];
    const start = sample[across] - Math.floor((wanted - 1) / 2);
    const first = Math.max(start, 0);
    const count = Math.min(start + wanted, size[across]) - first;
    return count > 1
      ? { ...place, thick: { first, count, projection: isRgb ? "mean" : projection } }
      : place;
  }
}
