/** For tests: an engine that only records what it is told, what it reports, and the screen for
 * a file. */
import { cleanup, render, type RenderResult } from "@testing-library/react";
import type { ReactNode } from "react";
import { afterEach } from "vitest";
import type {
  ChannelReport,
  Contrast,
  DisplayWindow,
  Gesture,
  Histogram,
  InSight,
  Otsu,
  Report,
  SampleValue,
  Stage,
  Vec3,
  View,
  ViewportReport,
} from "./engine/protocol";
import { fileLike, SURFACE, type FileLike } from "./examples";
import type { ChannelFindings } from "./model/contrast";
import { firstState } from "./model/first";
import { axisOf, type Tile } from "./model/layout";
import type { LensFile } from "./model/source";
import type { LensState } from "./model/state";
import { LensController } from "./session/controller";
import type { MaskStore } from "./session/masks";
import { createMemory } from "./session/memory";
import { LensSession, type Looks, type SessionEngine } from "./session/session";
import { LensProvider } from "./shell/context";

export * from "./examples";

// --- The engine ---

interface Question<Answer> {
  signal: AbortSignal | undefined;
  answer: (value: Answer) => void;
  fail: (error: Error) => void;
}

const ask = <Answer, More extends object>(
  questions: (Question<Answer> & More)[],
  signal: AbortSignal | undefined,
  more: More,
): Promise<Answer> =>
  new Promise((answer, fail) => {
    questions.push({ signal, answer, fail, ...more });
    const giveUp = () => fail(new DOMException("Not needed any more", "AbortError"));
    if (signal?.aborted) giveUp();
    else signal?.addEventListener("abort", giveUp, { once: true });
  });

/** Does nothing but write down what it is told, and leaves the answers to the test. */
export class RecordingEngine implements SessionEngine {
  /** Everything it was told, in this order. */
  readonly told: (
    | { stage: Stage }
    | { view: View }
    | { viewport: number; gesture: Gesture }
    | { retry: true }
  )[] = [];
  readonly probes: (Question<SampleValue[]> & {
    time: number;
    index: Vec3;
    across: number;
    channels: number[];
  })[] = [];
  readonly measures: (Question<Histogram | null> & {
    channel: number;
    range: DisplayWindow | null;
  })[] = [];
  readonly contrasts: (Question<Contrast> & { channel: number; isGlance: boolean })[] = [];
  readonly contrastsInSight: (Question<Contrast> & {
    channel: number;
    sight: InSight;
    isGlance: boolean;
  })[] = [];
  readonly otsus: (Question<Otsu | null> & { time: number; channel: number })[] = [];

  setStage(stage: Stage): void {
    this.told.push({ stage });
  }
  setView(view: View): void {
    this.told.push({ view });
  }
  gesture(viewport: number, gesture: Gesture): void {
    this.told.push({ viewport, gesture });
  }
  retry(): void {
    this.told.push({ retry: true });
  }
  probe(time: number, index: Vec3, across: number, channels: number[], signal?: AbortSignal) {
    return ask(this.probes, signal, { time, index, across, channels });
  }
  measure(
    channel: number,
    { range = null }: { bins: number; range?: DisplayWindow | null },
    signal?: AbortSignal,
  ) {
    return ask(this.measures, signal, { channel, range });
  }
  contrast(
    channel: number,
    { isGlance = false }: { isGlance?: boolean } = {},
    signal?: AbortSignal,
  ) {
    return ask(this.contrasts, signal, { channel, isGlance });
  }
  contrastInSight(
    channel: number,
    sight: InSight,
    { isGlance = false }: { isGlance?: boolean } = {},
    signal?: AbortSignal,
  ) {
    return ask(this.contrastsInSight, signal, { channel, sight, isGlance });
  }

  otsu(time: number, channel: number, signal?: AbortSignal) {
    return ask(this.otsus, signal, { time, channel });
  }
  capture() {
    return Promise.resolve({
      width: 1,
      height: 1,
      pixels: new Uint8Array(4),
      isUnfinished: false,
    });
  }
}

/** What a look at all of a channel says. */
export const contrastLike = (window: DisplayWindow, change: Partial<Contrast> = {}): Contrast => ({
  window,
  range: window,
  isFinal: true,
  middle: null,
  outside: null,
  looksLikeLabels: false,
  ...change,
});

/** A session that outlives its test has timers that go off in the next one, or when there is no
 * page any more. */
const sessions: LensSession[] = [];
afterEach(() => {
  cleanup();
  for (const session of sessions.splice(0)) session.close();
});

export const sessionFor = (
  like: FileLike,
  change: Partial<LensState> = {},
  findings?: ChannelFindings[],
  { isNew = true, masks, looks }: {
    isNew?: boolean;
    masks?: MaskStore;
    looks?: Looks;
  } = {},
): { session: LensSession; engine: RecordingEngine; file: LensFile } => {
  const file = fileLike(like);
  const engine = new RecordingEngine();
  const session = new LensSession(file, engine, {
    state: { ...firstState(file), ...change },
    cameras: [],
    findings,
    looks,
    isNew,
    masks,
    convention: "neurological",
  });
  sessions.push(session);
  session.setSurface(SURFACE);
  return { session, engine, file };
};

// --- Reports ---

/** The axes that run to the right and down in the slice across an axis. */
const RUNS: Record<0 | 1 | 2, [0 | 1 | 2, 0 | 1 | 2]> = { 0: [1, 2], 1: [0, 2], 2: [0, 1] };

const channelReport = (channel: number): ChannelReport => ({
  channel,
  wanted: 4,
  pending: 0,
  failed: 0,
  leftOut: 0,
  absent: 0,
  gaps: false,
  covered: true,
  range: [0, 1000],
});

/** The report about a tile that shows all of its slice, complete and exact. */
const viewportReport = ({ file, state }: LensSession, tile: Tile): ViewportReport => {
  const { shown, point } = state.get();
  const across = axisOf(tile);
  const common = {
    id: tile.id,
    state: "complete" as const,
    exact: true,
    fitted: true,
    from: null,
    zoom: 1,
    scaleBar: { label: `50 ${file.opened.units.length}`, pixels: 100 },
    detail: {
      level: 0,
      factor: [1, 1, 1] as Vec3,
      container: null,
      reduction: "none" as const,
      limited: false,
      saving: null,
      keepsPace: false,
    },
    channels: shown.map(channelReport),
  };
  if (across === null) {
    const center: Vec3 = [0, 0, 0];
    const orientation: [number, number, number, number] = [0, 0, 0, 1];
    const camera = { kind: "volume" as const, orientation, center, scale: 1, fieldOfView: null };
    return { ...common, camera, plane: null };
  }
  const { size, spacing, isPatient } = file;
  const [right, down] = RUNS[across];
  const scale = Math.max(
    (size[right] * spacing[right]) / tile.width,
    (size[down] * spacing[down]) / tile.height,
  );
  const [du, dv]: Vec3[] = [
    [0, 0, 0],
    [0, 0, 0],
  ];
  du[right] = scale / spacing[right];
  dv[down] = scale / spacing[down];
  const center = size.map((samples) => (samples - 1) / 2) as Vec3;
  const origin: Vec3 = [0, 0, 0];
  origin[right] = center[right] - du[right] * (tile.x + tile.width / 2);
  origin[down] = center[down] - dv[down] * (tile.y + tile.height / 2);
  return {
    ...common,
    camera: { kind: "plane", normal: (["x", "y", "z"] as const)[across], center, scale },
    plane: {
      frame: { origin, du, dv },
      slices: [point[across], 1],
      edges: isPatient ? ["L", "R", "A", "P"] : null,
      fromVolume: false,
    },
  };
};

/** The report of an engine that has drawn everything. */
export const reportOn = (session: LensSession, change: Partial<Report> = {}): Report => {
  const { time, point, shown } = session.state.get();
  return {
    viewports: session.tiles.get().map((tile) => viewportReport(session, tile)),
    shown: { time, slices: point },
    channels: shown,
    ignored: [],
    loading: 0,
    problem: null,
    keepsPicture: false,
    ...change,
  };
};

// --- The screen ---

/** Renders a part of the screen for an open file. `said` is what a screen reader was told. */
export const renderInLens = (
  part: ReactNode,
  session: LensSession,
  { picture = "", hasOthers = false }: { picture?: string; hasOthers?: boolean } = {},
): RenderResult & { said: string[]; controller: LensController } => {
  const said: string[] = [];
  const controller = new LensController(createMemory());
  const say = (text: string) => said.push(text);
  const file = { session, name: "cells.tif", picture, hasOthers };
  const result = render(part, {
    wrapper: ({ children }: { children: ReactNode }) => (
      <LensProvider value={{ ...file, controller, portal: document.body, say }}>
        {children}
      </LensProvider>
    ),
  });
  return { ...result, said, controller };
};
