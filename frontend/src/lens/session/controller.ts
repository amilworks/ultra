/** Opens one file after the other in one engine, and keeps what was set for each. */
import { reloadOnceForChunkError } from "@/lib/client-diagnostics";
import { LensDataError, LensRefusedError, type EngineEvents } from "../engine/client";
import { LensDocumentError, loadDocument } from "../engine/document";
import { pause } from "../engine/http";
import type { Contrast, Failure, LensDocument, Report, Vec3 } from "../engine/protocol";
import { NOTHING_FOUND, widened, type ChannelFindings } from "../model/contrast";
import { firstState } from "../model/first";
import { firstSlice, waitsForLevels } from "../model/inSight";
import { canBeSeenWhole, isBlackAndWhite, namesLabels } from "../model/labels";
import { lookWithThreshold, openSaved } from "../model/mask";
import {
  fieldFor,
  inWell,
  refusedName,
  wellOf,
  wishOf,
  type Plate,
  type Wish,
} from "../model/plate";
import { savedIn, type SavedMask } from "../model/savedMasks";
import {
  columnOf,
  describeFile,
  isSameGrid,
  isSameShape,
  type Axis,
  type LensFile,
} from "../model/source";
import { continueFrom, continueInPlate, isSameKind, type LensState } from "../model/state";
import { kindsOf, toneOf, withTones } from "../model/tone";
import { refusedField, refusedPicture } from "../model/words";
import { preferences } from "../preferences";
import { createStore, type Store } from "../store";
import type { MaskStore } from "./masks";
import type { CommonContrast, Meaning, Memory, PlateLook, Remembered } from "./memory";
import { Seat } from "./park";
import { LensSession, type Kept, type KeptCamera, type Looks } from "./session";
import { followSurface, type SurfaceWatch } from "./surface";

/** So many pictures are remembered. */
const MOST_KEPT = 200;
/** How often the server is asked how far it is with a file that it still unpacks. */
const FOLLOW_MS = 1000;
/** So long the stage keeps a picture until the next one of the same file is there. The engine has
 * the same number. */
const HOLD_MS = 250;
/** So long the first picture of a file that may hold labels waits until that is known. */
const LOOK_MS = 3000;

export interface FileRequest {
  /** Names the file. What was set is kept under this name. */
  key: string;
  /** What people call it. */
  name: string;
  /** The names of all files that are open together with it, and its own. */
  row: string[];
  /** Where its description is. */
  url: string;
  /** For every request, such as an API key. */
  headers: Record<string, string>;
  /** Saves what is said about masks with the file. */
  saveMasks?: MaskStore["save"];
  /** Whether there is more in the file than pictures. */
  hasMore?: boolean;
}

/** Why there is no picture at all. */
export type StageProblem =
  /** The server does not answer. */
  | "unavailable"
  | "signed-out"
  | "not-found"
  /** The viewer's own files cannot be loaded. */
  | "download"
  /** The graphics stopped again and again. */
  | "unstable";

export type Status =
  /** `preparing` is there while the server unpacks the file: how far it is, or `null` if it
   * does not say so. */
  | { kind: "opening"; isSameFile?: true; preparing?: { progress: number | null } }
  /** `key` names the file. `picture` is the path of the one that is open, in a store that holds
   * several. */
  | { kind: "open"; key: string; session: LensSession; picture: string }
  | { kind: "problem"; problem: StageProblem }
  /** This viewer cannot show the file, or cannot show anything in this browser. */
  | { kind: "refused"; isDamaged: boolean };

/** What of a description matters here. `engine/docs/wire.md` */
interface Facts {
  /** Names the version of the data. */
  store?: string;
  /** The path of the picture. */
  image?: string;
  ultra?: {
    /** Is not there if the engine decides what the numbers are. */
    semantics?: Meaning;
    /** Is there while the server still unpacks the file. */
    preparing?: { progress: number };
    /** Is not there if nothing is saved and whoever is signed in may not change that. */
    masks?: { source_sha256: string; may_save: boolean; saved: SavedMask[] };
    /** Is not there if the picture is in no plate. */
    plate?: Plate;
  };
}

/** Whether all files that are open together have one contrast. */
export interface Common {
  isOn: boolean;
  /** The channels of the open file of which no other has had the like, once there was another. */
  alone: number[];
}

/** The open file, and what is needed to remember it. */
interface Shown {
  session: LensSession;
  /** Names the file. */
  key: string;
  /** The contrast that it has in common with others. */
  common: CommonContrast | null;
  /** How it looked before it had that one, or would look without. */
  own: Pick<LensState, "channels" | "hasMarks"> | null;
  /** `kept` names the picture with this meaning of its numbers. For each meaning it has settings of
   * its own. `meaning` names it whatever they mean. All pictures of a plate have the same one. */
  names: { kept: string; meaning: string };
  version: string;
}

/** Pictures of a plate have settings in common if they have the same channels. */
const plateName = (key: string, { opened }: LensFile): string => {
  const { semantics, channels } = opened.info;
  return JSON.stringify([key, semantics, channels.map(({ name }) => name ?? null)]);
};

/** A camera that looks at the same samples of another picture of the plate. */
const inPicture = (before: LensFile, after: LensFile, kept: KeptCamera): KeptCamera => {
  if (kept.camera.kind === "plane") return kept;
  const [from, to] = [columnOf(before.opened, 3), columnOf(after.opened, 3)];
  const moved = (axis: Axis) => kept.camera.center[axis] - from[axis] + to[axis];
  const center: Vec3 = [moved(0), moved(1), moved(2)];
  return { ...kept, camera: { ...kept.camera, center } };
};

/** What a picture of a plate begins with: the look of the one before, and the smallest window that
 * holds those of all of them. */
const beginInPlate = (
  look: PlateLook | undefined,
  first: LensState,
  file: LensFile,
  known: ChannelFindings[] | undefined,
): { state: LensState; findings: ChannelFindings[] } => {
  // What is saved holds in all wells. This is how the server has it now.
  const state = look ? openSaved(first.saved)(continueInPlate(look)(first, file), file) : first;
  const findings = first.channels.map((_, channel) => {
    const found = known?.[channel] ?? NOTHING_FOUND;
    const own = first.channels[channel].window ?? (found.isFlat ? null : found.auto);
    return { ...found, wells: widened(look?.wells[channel] ?? null, own) };
  });
  const channels = state.channels.map((channel, number) => {
    if (channel.isChosen) return channel;
    // What is found out about the colours of a picture is kept with the first one.
    const { wells, auto } = findings[file.isRgb ? 0 : number];
    const isKnown = first.channels[number].window !== null || auto !== null;
    return { ...channel, window: isKnown ? wells : null, isProvisional: false };
  });
  return { state: { ...state, channels }, findings };
};

/** What is known about a file before anything of it is seen. */
interface Ahead {
  /** What the last look at its samples has said. `undefined` if there was no answer in time. */
  said: Contrast | null | undefined;
  /** The looks that have begun, for whoever asks the same later. */
  looks: Looks;
}

/** What is known of labels that open by themselves. The engine looks for no contrast in labels, but
 * it has looked at these before anybody knew what they are. */
const foundIn = (
  { isLabels }: LensFile,
  said: Ahead["said"],
): ChannelFindings[] | undefined => {
  if (!isLabels || !said) return undefined;
  const { range: seen, middle, outside } = said;
  return [{ ...NOTHING_FOUND, seen, places: { middle, outside } }];
};

/** Whether there is something to see in every part of the stage, be it a coarse level. */
const isDrawn = ({ viewports }: Report): boolean =>
  viewports.length > 0 && viewports.every(({ state }) => state !== "loading");

const factsOf = ({ text }: LensDocument): Facts => JSON.parse(text) as Facts;

/** Whether this page would come if it were loaded again. A network alone does not say so: while the
 * server is being updated, there would be an error page of the browser in place of the app. A
 * redirect leads to a page as well, such as one to sign in. HEAD would be enough, but not every
 * server knows it. */
const isPageThere = (): Promise<boolean> =>
  fetch(window.location.href, {
    cache: "no-store",
    redirect: "manual",
    signal: AbortSignal.timeout(3000),
  }).then(
    ({ ok, type }) => ok || type === "opaqueredirect",
    () => false,
  );

/** What it means for whoever looks at a file that its description does not come any more. */
const lossOf = (error: unknown): Failure => {
  const problem = error instanceof LensDocumentError ? error.problem : null;
  if (problem === "signed-out") return problem;
  return problem === "not-found" ? "not-allowed" : "server";
};

/** The picture that is forgotten if there are too many: the one that was left longest ago. Those of
 * plates come first, because their look is remembered with the plate. */
const leastMissed = (kept: Memory["kept"]): string => {
  const names = [...kept.keys()];
  return names.find((name) => kept.get(name)?.file.plate) ?? names[0];
};

/** Under this name a picture is remembered. */
const nameOf = (key: string, { image = "" }: Facts): string => JSON.stringify([key, image]);

/** Under this name the meaning of its numbers is remembered. All pictures of a plate have the same
 * one. */
const meaningOf = (key: string, facts: Facts): string =>
  nameOf(key, facts.ultra?.plate ? {} : facts);

const namesOf = (key: string, facts: Facts, { opened }: LensFile): Shown["names"] => ({
  kept: `${nameOf(key, facts)} ${opened.info.semantics}`,
  meaning: meaningOf(key, facts),
});

/** Looks at the samples of a file that may turn out to hold labels, before anything of it is seen.
 * What a glance leaves open, a full look says. That takes longer, and it would wait for what the
 * server still unpacks. So the picture does not wait for it then, nor if the glance has seen only
 * black and white, and for both looks it waits no more than a while. They go on beside it.
 *
 * Where the coarser levels have yet to be computed, the glance is at one slice. Whoever shows the
 * file then needs one at the slice on screen, which may be another one. */
const lookAhead = async (
  { engine }: Seat,
  file: LensFile,
  { ultra }: Facts,
  signal: AbortSignal,
): Promise<Ahead> => {
  const looks: Looks = {};
  const late = pause(LOOK_MS, signal).then(() => undefined);
  const inTime = (answer: Promise<Contrast | null>): Promise<Ahead["said"]> =>
    Promise.race([answer, late]).catch(() => undefined);
  /** What a look says, if it does so in time. */
  const look = (kind: keyof Looks): Promise<Ahead["said"]> => {
    const answer = engine.contrast(0, { isGlance: kind === "glance" }, signal);
    looks[kind] = answer;
    // Whoever asks again after a failure may have more luck.
    answer.catch(() => (looks[kind] = undefined));
    return inTime(answer);
  };
  const glance = await (waitsForLevels(file)
    ? inTime(engine.contrastInSight(0, firstSlice(file), { isGlance: true }, signal))
    : look("glance"));
  const isLeftOpen =
    glance === null || (glance?.looksLikeLabels === null && !isBlackAndWhite(file, glance));
  if (!isLeftOpen || ultra?.preparing) return { said: glance, looks };
  const full = await look("full");
  // Whoever knows what is in all of it needs no glance.
  if (full !== undefined) looks.glance = looks.full;
  return { said: full ?? glance, looks };
};

/** Where the description of a file is, for a picture in it and for what somebody says that its
 * numbers are. The server chooses what is left out. */
const addressOf = (url: string, choices: { image?: string; semantics?: Meaning }): string => {
  const chosen = Object.entries(choices).filter(([, choice]) => choice !== undefined);
  if (chosen.length === 0) return url;
  return `${url}${url.includes("?") ? "&" : "?"}${new URLSearchParams(chosen).toString()}`;
};

/** The channels of a picture of which none of the others has the like, once there is another. */
const aloneIn = (file: LensFile, others: LensFile[]): number[] => {
  if (others.length === 0) return [];
  const known = new Set(others.flatMap(kindsOf));
  return kindsOf(file).flatMap((kind, channel) => (known.has(kind) ? [] : [channel]));
};

export class LensController {
  readonly status: Store<Status> = createStore<Status>({ kind: "opening" });
  readonly common: Store<Common> = createStore<Common>({ isOn: false, alone: [] });
  /** The picture that somebody has asked for last. It may still be on its way. `null` if nobody has
   * chosen one in this file. */
  readonly asked: Store<string | null> = createStore<string | null>(null);
  /** The pictures of this file that could not be opened. Whoever goes from one to the next passes
   * them. */
  readonly lost = new Set<string>();
  /** The element of the page that the engine fills. */
  private stage: HTMLElement | null = null;
  private seat: Seat | null = null;
  private watch: SurfaceWatch | null = null;
  private request: FileRequest | null = null;
  /** The picture to open, in a store that holds several. Without one the server chooses. */
  private picture: string | undefined;
  /** The one that is opened again if that cannot be opened. */
  private before: string | undefined;
  /** The one that somebody has waited for in vain. It is named once another one is open. */
  private refused: { path: string; reason: string | null } | null = null;
  private shown: Shown | null = null;
  /** While the stage keeps a picture until the next one of the same file is there. `arrive` brings
   * the controls of that one, once they are known. */
  private step: { timer: number; arrive: (() => void) | null } | null = null;
  /** Which field somebody looks at in every well of a plate. */
  private wish: Wish | null = null;
  /** The plate with the fields of the well that was open last. */
  private plate: Plate | null = null;
  /** Ends what is being opened. */
  private opening: AbortController | null = null;
  /** Whether an engine whose own files were missing has been started again, and has not drawn
   * anything since. */
  private isStartedAgain = false;
  private stopListening: (() => void)[] = [];

  constructor(private readonly memory: Memory) {}

  /** Whether it was not the file that was refused: without a GPU none can be shown. */
  get hasNoGpu(): boolean {
    return this.status.get().kind === "refused" && this.seat?.isOver === true;
  }

  /** Puts the engine into an element of the page, which it fills. */
  attach(stage: HTMLElement): void {
    this.stage = stage;
    this.takeSeat();
    window.addEventListener("focus", this.onReturn);
    // On a phone the page is not told that it has the focus.
    document.addEventListener("visibilitychange", this.onReturn);
    const watch = followSurface(stage, (surface) => this.shown?.session.setSurface(surface));
    this.watch = watch;
    this.stopListening = [
      () => window.removeEventListener("focus", this.onReturn),
      () => document.removeEventListener("visibilitychange", this.onReturn),
      () => watch.stop(),
      preferences.subscribe(() => {
        this.shown?.session.setConvention(preferences.get().convention);
      }),
    ];
  }

  /** Leaves the page. */
  detach(): void {
    this.leaveFile();
    for (const stop of this.stopListening.splice(0)) stop();
    this.seat?.leave();
    this.seat = null;
    this.stage = null;
    this.watch = null;
  }

  /** Shows a file instead of the present one. The stage is emptied at once. */
  open(request: FileRequest): void {
    this.asked.set(null);
    this.lost.clear();
    this.wish = null;
    this.plate = null;
    this.request = request;
    this.picture = this.memory.pictures.get(request.key);
    this.before = undefined;
    this.refused = null;
    void this.load();
  }

  /** Shows no file, for as long as it is not known which one comes next. */
  close(): void {
    this.leaveFile();
    this.request = null;
  }

  /** Loads the present file again: it has changed, or something went wrong. If files of the engine
   * are missing a second time, an update has taken them away, and only a new page knows the new
   * ones. */
  async reopen(): Promise<void> {
    const status = this.status.get();
    const isMissing = status.kind === "problem" && status.problem === "download";
    const needsPage = isMissing && this.isStartedAgain && (await isPageThere());
    // Meanwhile somebody may have chosen another file.
    if (status !== this.status.get()) return;
    if (needsPage && reloadOnceForChunkError("lens engine")) return;
    this.isStartedAgain = isMissing;
    void this.load();
  }

  /** Whether the picture that was asked for last can be seen. */
  get isThere(): boolean {
    const report = this.shown?.session.report.get();
    return this.step === null && report != null && isDrawn(report);
  }

  /** Opens another picture of the store. One that is on its way comes first, for as long as the
   * stage keeps the one before: so whoever goes on quickly sees what they pass, and never an empty
   * stage. */
  openPicture(path: string): void {
    if (!this.shown && this.asked.get() === null) return;
    if (this.plate) this.noteWish(this.plate, path);
    this.asked.set(path);
    if (!this.step) this.stepTo(path);
  }

  /** Whoever chooses another field in the well that they have asked for last wants to see that one
   * in every well. Its own fields may not be known yet. Then its name is that of one in the well
   * that was open last. */
  private noteWish(plate: Plate, path: string): void {
    const [open] = plate.fields;
    const last = this.asked.get() ?? open.path;
    const field = inWell(wellOf(open.path), path);
    if (wellOf(path) !== wellOf(last) || !plate.fields.some((one) => one.path === field)) return;
    this.wish = wishOf(plate, field);
  }

  private stepTo(path: string | undefined): void {
    if (this.shown) this.before = this.picture;
    this.picture = path;
    void this.load(undefined, true);
    this.step = { timer: window.setTimeout(() => this.endStep(), HOLD_MS), arrive: null };
  }

  /** The next picture is there, or the stage does not wait for it any longer. */
  private endStep(): void {
    const { step } = this;
    if (!step) return;
    this.step = null;
    window.clearTimeout(step.timer);
    step.arrive?.();
    const asked = this.asked.get();
    if (asked !== null && asked !== this.picture) this.stepTo(asked);
  }

  /** Takes the numbers of the present picture for something else than the file says. */
  setMeaning(meaning: Meaning): void {
    if (!this.shown) return;
    this.memory.meanings.set(this.shown.names.meaning, meaning);
    void this.load(meaning);
  }

  /** Gives all files that are open together the contrast of this one from now on, or gives the
   * others their own back. What is on screen stays as it is. */
  setCommon(isOn: boolean): void {
    if (!this.shown || !this.request) return;
    const { commons } = this.memory;
    for (const [file, one] of commons) {
      if (one === this.shown.common) commons.delete(file);
    }
    const common: CommonContrast | null = isOn ? { tones: new Map(), hasMarks: false } : null;
    if (common) {
      for (const file of this.request.row) commons.set(file, common);
    }
    this.shown.common = common;
    this.shown.own = common && this.shown.session.state.get();
    this.tellCommon(this.shown);
  }

  private readonly events: EngineEvents = {
    onReport: (report) => {
      this.isStartedAgain = false;
      this.shown?.session.onReport(report);
      if (this.step?.arrive && isDrawn(report)) this.endStep();
    },
    onFault: (message) => console.warn(`Lens: ${message}`),
    onStopped: (reason) => {
      // A browser may take the GPU away for good in the middle of the work. That is said, and
      // the previous viewer does not take over without a word. Where there never was one, the
      // file may be open before that is known.
      const problem = reason === "no-gpu" && this.seat?.hadGpu ? "unstable" : reason;
      this.leaveFile();
      this.status.set(
        problem === "no-gpu" ? { kind: "refused", isDamaged: false } : { kind: "problem", problem },
      );
    },
  };

  /** Puts an engine on the stage, unless there is one. One that has given up does not come
   * back. */
  private takeSeat(): void {
    if (!this.stage || (this.seat && !this.seat.isOver)) return;
    this.seat?.leave();
    this.seat = Seat.take(this.events);
    this.stage.append(this.seat.box);
  }

  /** Empties the stage, and remembers what was on it. */
  private leaveFile(isStep = false): void {
    window.clearTimeout(this.step?.timer);
    this.step = null;
    this.opening?.abort();
    this.opening = null;
    if (this.shown) {
      const { key, names, version } = this.shown;
      const { kept } = this.memory;
      kept.delete(names.kept);
      if (kept.size === MOST_KEPT) kept.delete(leastMissed(kept));
      const now = this.keep(this.shown);
      kept.set(names.kept, { ...now, version, key, picture: names.meaning });
      if (now.file.plate) {
        const { file, state, findings } = now;
        this.memory.plates.set(plateName(key, file), {
          file,
          state,
          wells: findings.map(({ wells }) => wells),
        });
      }
      this.shown.session.close();
      this.shown = null;
    }
    this.seat?.engine.close({ keepsPicture: isStep });
    this.status.set(isStep ? { kind: "opening", isSameFile: true } : { kind: "opening" });
  }

  /** What is needed to go on with a file later. If it has the contrast of all files, they get it as
   * it is now, and what is kept is its own. */
  private keep({ session, common, own }: Shown): Kept {
    const kept = session.keep();
    if (!common || !own) return kept;
    const { file, state } = kept;
    for (const [channel, kind] of kindsOf(file).entries()) {
      if (session.windows.isSettled(channel)) {
        // A file with several channels says nothing about the colour of a single one.
        const before = common.tones.get(kind);
        const tone = toneOf(file, lookWithThreshold(file, state, channel));
        common.tones.set(kind, { ...before, ...tone });
      }
    }
    common.hasMarks = state.hasMarks;
    const channels = state.channels.map((look, n) => ({
      ...look,
      ...toneOf(file, own.channels[n]),
    }));
    return { ...kept, state: { ...state, channels, hasMarks: own.hasMarks } };
  }

  /** Opens the present file. The server is told what its numbers are, if somebody has said so,
   * because coarser levels of labels are made in another way. */
  private async load(meaning?: Meaning, isStep = false): Promise<void> {
    this.leaveFile(isStep);
    this.takeSeat();
    // Whoever goes on meanwhile wants to see this one first.
    const { request, seat, wish } = this;
    if (!request || !seat) return;
    const opening = new AbortController();
    this.opening = opening;
    const { signal } = opening;
    const ask = async (semantics: Meaning | undefined): Promise<LensDocument> => {
      const url = addressOf(request.url, { image: this.picture, semantics });
      const document = await loadDocument(url, {
        headers: request.headers,
        signal,
        onPreparing: (progress) => {
          if (signal.aborted) return;
          // A server that was started again begins anew. What is shown stays.
          if (this.shown) this.shown.session.notices.setPreparing({ progress });
          else this.status.set({ ...this.status.get(), kind: "opening", preparing: { progress } });
        },
      });
      signal.throwIfAborted();
      return document;
    };
    const describe = async (document: LensDocument): Promise<LensFile> => {
      // If the file was open as something else, the stage may still keep the picture from before.
      seat.engine.close({ keepsPicture: this.step !== null });
      const { plate, semantics } = factsOf(document).ultra ?? {};
      const about = { plate, isSaid: semantics !== undefined, hasMore: request.hasMore };
      const file = describeFile(await seat.engine.open(document), about);
      signal.throwIfAborted();
      return file;
    };
    try {
      let document = await ask(meaning);
      let facts = factsOf(document);
      // Only the well says which of its fields is the one that somebody wants to see. One that
      // cannot be opened does not keep the others from being seen.
      const { plate } = facts.ultra ?? {};
      const field = plate && wish && fieldFor(plate, wish);
      if (field && field !== facts.image && !this.lost.has(field)) {
        this.goTo(field);
        document = await ask(meaning);
        facts = factsOf(document);
      }
      // Only the answer says which picture it is, if nobody has chosen one.
      const remembered = this.memory.meanings.get(meaningOf(request.key, facts));
      const isKnown = remembered === undefined || remembered === meaning;
      let chosen = isKnown || remembered === facts.ultra?.semantics ? meaning : remembered;
      if (chosen !== meaning) document = await ask(chosen);
      let file = await describe(document);
      let ahead: Ahead | undefined;
      if (this.mayOpenAsLabels(file, facts, request)) {
        ahead = await lookAhead(seat, file, facts, signal);
        signal.throwIfAborted();
      }
      if (ahead?.said?.looksLikeLabels) {
        // Nobody has asked for labels. If they cannot be had, there still is the picture.
        const orNothing = () => {
          signal.throwIfAborted();
          return null;
        };
        const asLabels = await ask("labels").catch(orNothing);
        const labels = asLabels && (await describe(asLabels).catch(orNothing));
        if (asLabels && labels && canBeSeenWhole(labels)) {
          // From here on, everything is as if somebody had said so.
          [chosen, document, file] = ["labels", asLabels, labels];
          this.memory.meanings.set(meaningOf(request.key, facts), chosen);
        } else if (asLabels) file = await describe(document);
      }
      this.show(file, factsOf(document), request, ahead);
      // One that could not be opened is not asked for again when the file returns.
      if (this.picture === undefined) this.memory.pictures.delete(request.key);
      else this.memory.pictures.set(request.key, this.picture);
      if (factsOf(document).ultra?.preparing) await this.follow(() => ask(chosen), signal);
    } catch (error) {
      if (signal.aborted) return;
      if (this.shown) this.leaveFile();
      this.fail(error);
    }
  }

  /** The server still unpacks the file that is shown. It is asked how far it is, until it is done.
   * Only then is it known that the file is not damaged, so this fails if it is. */
  private async follow(ask: () => Promise<LensDocument>, signal: AbortSignal): Promise<void> {
    const session = this.shown?.session;
    if (!session) return;
    for (;;) {
      await pause(FOLLOW_MS, signal);
      const document = await ask().catch((error: unknown) => {
        const problem = error instanceof LensDocumentError ? error.problem : null;
        // Then the picture says why nothing more arrives, and somebody can do something about it.
        if (problem === "unavailable" || problem === "signed-out") return null;
        throw error;
      });
      if (!document) continue;
      const { preparing = null } = factsOf(document).ultra ?? {};
      session.notices.setPreparing(preparing);
      if (!preparing) break;
    }
    // The renderer has given up what took too long.
    session.retry();
  }

  /** The picture that is on its way is another one. */
  private goTo(path: string): void {
    if (this.asked.get() === this.picture) this.asked.set(path);
    this.picture = path;
  }

  /** Whether a file is opened as labels if its samples look so: it is called so, nobody has said
   * anything about its numbers, and nobody has seen them in grays. */
  private mayOpenAsLabels(file: LensFile, facts: Facts, { key, name, row }: FileRequest): boolean {
    const { opened, mayBeLabels } = file;
    const picture = opened.images.find(({ path }) => path === facts.image);
    const called = [name, opened.name, picture?.path, picture?.name];
    if (!mayBeLabels || !called.some((one) => one && namesLabels(one))) return false;
    const { kept, meanings, plates } = this.memory;
    const isSeen = kept.has(namesOf(key, facts, file).kept) || plates.has(plateName(key, file));
    const hasMask = (facts.ultra?.masks?.saved ?? []).length > 0;
    // Whoever has gone back to grays, and wants them in all files, means this one as well.
    const others = this.sharing(this.commonOf(row));
    const areGray = others.some((other) => meanings.get(other.picture) === "intensity");
    return !isSeen && !hasMask && !areGray;
  }

  private show(
    file: LensFile,
    facts: Facts,
    { key, row }: FileRequest,
    ahead: Ahead | undefined,
  ): void {
    const engine = this.seat?.engine;
    if (!engine) return;
    const { image = "", store: version = "" } = facts;
    const { images } = file.opened;
    const names = namesOf(key, facts, file);
    // What was set for this file holds. But the place is the one that was looked at last in a
    // file with its samples at the same places.
    const kept = this.memory.kept.get(names.kept);
    const own = kept && isSameKind(kept.file, file) ? kept : undefined;
    const isNear = file.plate ? isSameShape : isSameGrid;
    const near = [...this.memory.kept.values()].reverse().find((one) => isNear(one.file, file));
    const known = own?.version === version ? own.findings : foundIn(file, ahead?.said);
    const cameras = near?.cameras.map((camera) => inPicture(near.file, file, camera)) ?? [];
    const look = this.memory.plates.get(plateName(key, file));
    const saved = savedIn(file, facts.ultra?.masks?.saved ?? []);
    const first = openSaved(saved)((!file.plate && own?.state) || firstState(file), file);
    const placed = near ? continueFrom(near)(first, file) : first;
    const begun = file.plate
      ? beginInPlate(look, placed, file, known)
      : { state: placed, findings: known };
    const common = file.hasContrast ? this.commonOf(row) : null;
    const session = new LensSession(file, engine, {
      ...begun,
      state: common ? withTones(common)(begun.state, file) : begun.state,
      cameras,
      looks: ahead?.looks,
      // The next well goes on with the look of the one before, so it is no first look.
      isNew: !own && !look,
      masks: this.storeOf(facts, file),
      convention: preferences.get().convention,
    });
    const without = common && (file.plate ? begun.state : first);
    const shown = { session, key, common, own: without, names, version };
    this.shown = shown;
    const { refused } = this;
    this.refused = null;
    if (refused) {
      const listed = images.find(({ path }) => path === refused.path);
      const { path, reason } = refused;
      session.notices.tell(
        file.plate
          ? refusedField(refusedName(file.plate, path), reason)
          : refusedPicture(listed?.name || path, reason),
      );
    }
    if (file.plate) this.wish ??= wishOf(file.plate, image);
    const isOneOfSeveral = file.plate !== null || images.length > 1;
    const arrive = () => {
      this.tellCommon(shown);
      this.plate = file.plate;
      this.status.set({ kind: "open", key, session, picture: isOneOfSeveral ? image : "" });
      // Whoever has heard that has made room for the panel of the file, or taken it back.
      this.watch?.measure();
    };
    if (!this.step) return arrive();
    // The controls change together with the picture. For that the engine has to know its stage.
    this.step.arrive = arrive;
    this.watch?.measure();
  }

  /** The contrast that all files of a row have. A file that is opened beside one of them has it as
   * well. */
  private commonOf(row: string[]): CommonContrast | null {
    const { commons } = this.memory;
    const common = row.map((file) => commons.get(file)).find((one) => one);
    if (!common) return null;
    for (const file of row) commons.set(file, common);
    return common;
  }

  /** What is remembered of the pictures that have this contrast in common. */
  private sharing(common: CommonContrast | null): Remembered[] {
    const { kept, commons } = this.memory;
    return [...kept.values()].filter(({ key }) => commons.get(key) === common);
  }

  /** Says whether the open file has its contrast in common with others, and for which channels none
   * of these has one like it. Those that were open before it was switched on count as well. */
  private tellCommon({ session, common, names }: Shown): void {
    const others = this.sharing(common).filter(
      ({ file, picture }) => file.hasContrast && picture !== names.meaning,
    );
    const alone = aloneIn(session.file, others.map(({ file }) => file));
    this.common.set({ isOn: common !== null, alone });
  }

  /** Where the masks of a picture are saved. */
  private storeOf(facts: Facts, file: LensFile): MaskStore | null {
    const { request } = this;
    const { masks, semantics } = facts.ultra ?? {};
    if (!request?.saveMasks || !masks) return null;
    const { image = "", store } = facts;
    const { images } = file.opened;
    // A plate has no such list. What is saved with it holds for all of its fields.
    const isFirst = images.length < 2 || images[0].path === image;
    const url = addressOf(request.url, { ...(image && { image }), semantics });
    return {
      source: {
        sha256: masks.source_sha256,
        image: isFirst ? undefined : image,
        ...(file.plate && { field: image }),
      },
      maySave: masks.may_save,
      save: request.saveMasks,
      load: async (signal = new AbortController().signal) => {
        const how = { headers: request.headers, signal, onPreparing: () => {} };
        const document = await loadDocument(url, how).catch((error: unknown) => {
          throw new LensDataError(lossOf(error), "what is saved could not be loaded");
        });
        const now = factsOf(document);
        if (now.store !== store) throw new LensDataError("changed", "the file has changed");
        return savedIn(file, now.ultra?.masks?.saved ?? []);
      },
    };
  }

  private fail(error: unknown): void {
    const isAnswer = error instanceof LensDocumentError;
    // Nobody would see why the other viewer opens, or that something is wrong here.
    if (!isAnswer) console.warn("Lens:", error);
    const problem = isAnswer ? error.problem : "unavailable";
    const isOther = problem === "unsupported" || problem === "unreadable";
    const isRefused = isOther || error instanceof LensRefusedError;
    if (this.picture !== undefined && (isRefused || problem === "not-found")) {
      // It is only this picture. Somebody may have gone on already. Or else the one from before
      // opens again, and if that is gone as well, the one that the server chooses.
      this.refused ??= { path: this.picture, reason: isAnswer ? (error.reason ?? problem) : null };
      this.lost.add(this.picture);
      const asked = this.asked.get();
      if (asked === null || asked === this.picture) {
        // Of a field, the wells after this one are to show the one from before, too.
        if (this.plate?.fields.some(({ path }) => path === asked)) this.wish = null;
        this.asked.set(this.before ?? null);
        this.picture = this.before;
        this.before = undefined;
      } else this.picture = asked;
      const status = this.status.get();
      if (status.kind === "opening" && status.isSameFile) this.stepTo(this.picture);
      else void this.load();
      return;
    }
    this.status.set(
      isRefused
        ? { kind: "refused", isDamaged: isAnswer && error.isDamaged }
        : { kind: "problem", problem },
    );
  }

  /** Somebody comes back to the page, perhaps from signing in on another one. */
  private readonly onReturn = (): void => {
    if (document.hidden) return;
    const status = this.status.get();
    if (status.kind === "problem" && status.problem === "signed-out") void this.reopen();
    if (status.kind === "open" && status.session.problem === "signed-out") status.session.retry();
  };
}
