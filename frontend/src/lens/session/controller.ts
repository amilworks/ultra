/** Opens one file after the other in one engine, and keeps what was set for each. */
import { reloadOnceForChunkError } from "@/lib/client-diagnostics";
import { LensDataError, LensRefusedError, type EngineEvents } from "../engine/client";
import { LensDocumentError, loadDocument } from "../engine/document";
import { pause } from "../engine/http";
import type { Failure, LensDocument } from "../engine/protocol";
import { firstState } from "../model/first";
import { lookWithThreshold, openSaved } from "../model/mask";
import type { SavedMask } from "../model/savedMasks";
import { describeFile, isSameGrid, type LensFile } from "../model/source";
import { continueFrom, isSameKind, type LensState } from "../model/state";
import { kindsOf, toneOf, withTones } from "../model/tone";
import { refusedPicture } from "../model/words";
import { preferences } from "../preferences";
import { createStore, type Store } from "../store";
import type { MaskStore } from "./masks";
import type { CommonContrast, Meaning, Memory } from "./memory";
import { Seat } from "./park";
import { LensSession, type Kept } from "./session";
import { followSurface, type SurfaceWatch } from "./surface";

/** So many pictures are remembered. */
const MOST_KEPT = 200;
/** How often the server is asked how far it is with a file that it still unpacks. */
const FOLLOW_MS = 1000;

export interface FileRequest {
  /** Names the file. What was set is kept under this name. */
  key: string;
  /** The names of all files that are open together with it, and its own. */
  row: string[];
  /** Where its description is. */
  url: string;
  /** For every request, such as an API key. */
  headers: Record<string, string>;
  /** Saves what is said about masks with the file. */
  saveMasks?: MaskStore["save"];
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
  | { kind: "opening"; preparing?: { progress: number | null } }
  /** `picture` is the path of the one that is open, in a store that holds several. */
  | { kind: "open"; session: LensSession; picture: string }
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
   * its own. `picture` names it whatever they mean. */
  names: { kept: string; picture: string };
  version: string;
}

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

/** Under this name the meaning of the numbers in a picture is remembered. */
const nameOf = (key: string, { image = "" }: Facts): string => JSON.stringify([key, image]);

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

  /** Opens another picture of the store. */
  openPicture(path: string): void {
    if (!this.shown) return;
    this.before = this.picture;
    this.picture = path;
    void this.load();
  }

  /** Takes the numbers of the present picture for something else than the file says. */
  setMeaning(meaning: Meaning): void {
    if (!this.shown) return;
    this.memory.meanings.set(this.shown.names.picture, meaning);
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
  private leaveFile(): void {
    this.opening?.abort();
    this.opening = null;
    if (this.shown) {
      const { key, names, version } = this.shown;
      const { kept } = this.memory;
      kept.delete(names.kept);
      kept.set(names.kept, { ...this.keep(this.shown), version, key, picture: names.picture });
      // The one that was left longest ago is forgotten.
      if (kept.size > MOST_KEPT) kept.delete([...kept.keys()][0]);
      this.shown.session.close();
      this.shown = null;
    }
    this.seat?.engine.close();
    this.status.set({ kind: "opening" });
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
  private async load(meaning?: Meaning): Promise<void> {
    this.leaveFile();
    this.takeSeat();
    const { request, picture } = this;
    if (!request) return;
    const opening = new AbortController();
    this.opening = opening;
    const { signal } = opening;
    const ask = async (semantics: Meaning | undefined): Promise<LensDocument> => {
      const document = await loadDocument(addressOf(request.url, { image: picture, semantics }), {
        headers: request.headers,
        signal,
        onPreparing: (progress) => {
          if (signal.aborted) return;
          // A server that was started again begins anew. What is shown stays.
          if (this.shown) this.shown.session.notices.setPreparing({ progress });
          else this.status.set({ kind: "opening", preparing: { progress } });
        },
      });
      signal.throwIfAborted();
      return document;
    };
    try {
      let document = await ask(meaning);
      const facts = factsOf(document);
      // Only the answer says which picture it is, if nobody has chosen one.
      const remembered = this.memory.meanings.get(nameOf(request.key, facts));
      const isKnown = remembered === undefined || remembered === meaning;
      const chosen = isKnown || remembered === facts.ultra?.semantics ? meaning : remembered;
      if (chosen !== meaning) document = await ask(chosen);
      await this.show(document, request, signal);
      // One that could not be opened is not asked for again when the file returns.
      if (picture === undefined) this.memory.pictures.delete(request.key);
      else this.memory.pictures.set(request.key, picture);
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

  private async show(
    document: LensDocument,
    { key, row }: FileRequest,
    signal: AbortSignal,
  ): Promise<void> {
    const engine = this.seat?.engine;
    if (!engine) return;
    const facts = factsOf(document);
    const { image = "", store: version = "" } = facts;
    const file = describeFile(await engine.open(document));
    signal.throwIfAborted();

    const { images, info } = file.opened;
    const picture = nameOf(key, facts);
    const names = { kept: `${picture} ${info.semantics}`, picture };
    // What was set for this file holds. But the place is the one that was looked at last in a
    // file with its samples at the same places.
    const kept = this.memory.kept.get(names.kept);
    const own = kept && isSameKind(kept.file, file) ? kept : undefined;
    const near = [...this.memory.kept.values()].reverse().find((one) => isSameGrid(one.file, file));
    const saved = facts.ultra?.masks?.saved ?? [];
    const first = openSaved(saved)(own?.state ?? firstState(file), file);
    const placed = near ? continueFrom(near)(first, file) : first;
    const common = file.hasContrast ? this.commonOf(row) : null;
    const session = new LensSession(file, engine, {
      state: common ? withTones(common)(placed, file) : placed,
      cameras: near?.cameras ?? [],
      findings: own?.version === version ? own.findings : undefined,
      isNew: !own,
      masks: this.storeOf(facts, file),
      convention: preferences.get().convention,
    });
    const shown = { session, key, common, own: common && first, names, version };
    this.shown = shown;
    this.tellCommon(shown);
    const { refused } = this;
    this.refused = null;
    if (refused) {
      const listed = images.find(({ path }) => path === refused.path);
      session.notices.tell(refusedPicture(listed?.name || refused.path, refused.reason));
    }
    this.status.set({ kind: "open", session, picture: images.length > 1 ? image : "" });
    // Whoever has heard that has made room for the panel of the file, or taken it back.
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

  /** Says whether the open file has its contrast in common with others, and for which channels none
   * of these has one like it. Those that were open before it was switched on count as well. */
  private tellCommon({ session, common, names }: Shown): void {
    const { kept, commons } = this.memory;
    const others = [...kept.values()].filter(
      ({ file, key, picture }) =>
        file.hasContrast && picture !== names.picture && commons.get(key) === common,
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
    const isFirst = images.length < 2 || images[0].path === image;
    const url = addressOf(request.url, { ...(image && { image }), semantics });
    return {
      source: { sha256: masks.source_sha256, image: isFirst ? undefined : image },
      maySave: masks.may_save,
      save: request.saveMasks,
      load: async (signal = new AbortController().signal) => {
        const how = { headers: request.headers, signal, onPreparing: () => {} };
        const document = await loadDocument(url, how).catch((error: unknown) => {
          throw new LensDataError(lossOf(error), "what is saved could not be loaded");
        });
        const now = factsOf(document);
        if (now.store !== store) throw new LensDataError("changed", "the file has changed");
        return now.ultra?.masks?.saved ?? [];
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
      // It is only this picture. The one from before opens again, and if that is gone as well, the
      // one that the server chooses.
      this.refused ??= { path: this.picture, reason: isAnswer ? (error.reason ?? problem) : null };
      this.picture = this.before;
      this.before = undefined;
      void this.load();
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
