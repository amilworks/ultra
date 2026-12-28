/** For the tests of the engine: workers, modules and a network that do only what the test
 * says. */
import { vi } from "vitest";

import { LensEngine, type EngineEvents } from "./client";
import type { Platform, Thread, ThreadStop } from "./platform";
import type {
  Camera,
  DataCommand,
  DataEvent,
  LensDocument,
  Opened,
  RenderCommand,
  RenderEvent,
  Report,
  Stage,
  View,
  ViewportReport,
} from "./protocol";

/** A port or a canvas: something that only one thread can have. */
export class Single {
  isGone = false;

  /** Of a port, the other end of its channel. */
  constructor(readonly other: Single | null = null) {}
}

/** A worker that writes down what it is told. */
export class StandInThread<Command extends { kind: string }, Event>
  implements Thread<Command, Event>
{
  readonly commands: Command[] = [];
  isTerminated = false;
  /** How often it was told something after its end. */
  late = 0;
  say: (event: Event) => void = () => undefined;
  stop: (reason: ThreadStop, message: string) => void = () => undefined;

  /** As a browser does it, refuses a port or a canvas that is not handed over. */
  post(command: Command, transfer: Transferable[] = []): void {
    const given = transfer as unknown[];
    for (const value of Object.values(command).flat() as unknown[]) {
      if (!(value instanceof Single)) continue;
      if (value.isGone || !given.includes(value)) {
        throw new DOMException(`${command.kind}: not handed over`, "DataCloneError");
      }
      value.isGone = true;
    }
    if (this.isTerminated) this.late += 1;
    this.commands.push(command);
  }

  listen(onEvent: (event: Event) => void, onStop: typeof this.stop): void {
    this.say = onEvent;
    this.stop = onStop;
  }

  terminate(): void {
    this.isTerminated = true;
  }

  get kinds(): string[] {
    return this.commands.map(({ kind }) => kind);
  }

  /** All commands of one kind. */
  all<Kind extends Command["kind"]>(kind: Kind): Extract<Command, { kind: Kind }>[] {
    return this.commands.filter(
      (command): command is Extract<Command, { kind: Kind }> => command.kind === kind,
    );
  }
}

export type RenderThread = StandInThread<RenderCommand, RenderEvent>;
export type DataThread = StandInThread<DataCommand, DataEvent>;

type Listener = ((message: { data: unknown }) => void) | null;

/** A channel that a thread uses to talk to itself. What it says is heard as soon as it is done
 * with what it is doing, by the clock of the test. */
export class Channel {
  port1 = this.endThatTells("port2");
  port2 = this.endThatTells("port1");

  private endThatTells(other: "port1" | "port2") {
    return {
      onmessage: null as Listener,
      postMessage: (data: unknown) => {
        setImmediate(() => this[other].onmessage?.({ data }));
      },
    };
  }
}

/** What a browser writes down about a request: sizes in bytes and times in milliseconds. */
export const record = (
  transferSize: number,
  encodedBodySize: number,
  requestStart: number,
  responseStart: number,
) => ({ transferSize, encodedBodySize, requestStart, responseStart });

/** Modules that come when the test says so. */
export const lateModules = () => {
  const waiting: (() => void)[] = [];
  return {
    module: () =>
      new Promise<WebAssembly.Module>((resolve) =>
        waiting.push(() => resolve({} as WebAssembly.Module)),
      ),
    arrive: async () => {
      for (const arrive of waiting.splice(0)) arrive();
      await settle();
    },
  };
};

/** Lets every promise go on that can. */
export const settle = async () => {
  for (let i = 0; i < 10; i++) await undefined;
};

/** An engine with two data workers. */
export const build = (options: Partial<Platform> = {}) => {
  vi.stubGlobal(
    "MessageChannel",
    class {
      port1 = new Single();
      port2 = new Single(this.port1);
    },
  );
  const renders: RenderThread[] = [];
  const datas: DataThread[] = [];
  const events = {
    onReport: vi.fn<EngineEvents["onReport"]>(),
    onReady: vi.fn(),
    onFault: vi.fn(),
    onStopped: vi.fn(),
  } satisfies EngineEvents;
  const container = document.createElement("div");
  const network = { listeners: new Set<() => void>() };
  const platform: Platform = {
    machine: { memoryGb: 8, handheld: false, workers: 2 },
    hasWorkerCanvas: true,
    hasWebGpu: true,
    module: async () => ({}) as WebAssembly.Module,
    renderThread: () => {
      const thread: RenderThread = new StandInThread();
      renders.push(thread);
      return thread;
    },
    dataThread: () => {
      const thread: DataThread = new StandInThread();
      datas.push(thread);
      return thread;
    },
    canvas: () => ({
      element: document.createElement("canvas"),
      surface: new Single() as unknown as OffscreenCanvas,
    }),
    onOnline: (callback) => {
      network.listeners.add(callback);
      return () => network.listeners.delete(callback);
    },
    ...options,
  };
  const engine = new LensEngine(container, events, platform);
  const latest = () => renders[renders.length - 1];
  return { engine, events, container, renders, datas, latest, network };
};

export type World = ReturnType<typeof build>;

export const document_: LensDocument = {
  text: "{}",
  url: "http://host/v2/uploads/a/lens",
  headers: {},
};
export const opened = {
  info: { times: 1, levels: [] },
  name: "a",
  images: [],
  notes: [],
} as unknown as Opened;
export const viewOf = (time: number) => ({ time }) as unknown as View;
export const view = viewOf(0);
const viewport = { x: 0, y: 0, width: 400, height: 300, background: "#000000" };
export const stageOf = (width: number): Stage => ({
  size: [width, 300],
  pixelRatio: 1,
  background: "#000000",
  pending: "#000000",
  lines: "#ffffff",
  viewports: [
    { id: 7, look: "z", ...viewport },
    { id: 8, look: "volume", ...viewport, x: 400 },
  ],
});
export const stage = stageOf(800);
export const camera: Camera = { kind: "plane", normal: "z", center: [1, 2, 3], scale: 0.5 };
export const volume: Camera = {
  kind: "volume",
  orientation: [0, 0, 0, 1],
  center: [1, 2, 3],
  scale: 0.5,
  fieldOfView: null,
};
export const reportOf = (state: ViewportReport["state"], exact = state !== "loading") =>
  ({
    viewports: [
      { id: 7, camera, state, exact, fitted: false, from: null },
      { id: 8, camera: volume, state: "complete", exact: true, fitted: true, from: "tilted" },
    ],
  }) as unknown as Report;
export const report = reportOf("complete");

/** The number of the file that a data worker was told last. */
export const fileOf = (thread: DataThread): number => {
  const files = thread.all("open");
  return files[files.length - 1]?.file ?? -1;
};

/** Opens a file and shows it. Returns its number. */
export const show = async (world: World, content = opened) => {
  const promise = world.engine.open(document_);
  const data = world.datas[world.datas.length - 1];
  const file = fileOf(data);
  data.say({ kind: "opened", file, opened: content, isShared: true });
  await promise;
  world.engine.setStage(stage);
  world.engine.setView(view);
  world.latest().say({ kind: "report", file, report });
  return file;
};

/** What a renderer shows after all it was told. A view and a camera belong to a file. */
export const shownBy = (thread: RenderThread) => {
  let stage: Stage | null = null;
  let file = 0;
  let view: View | null = null;
  let cameras: Partial<Record<Camera["kind"], Camera>> = {};
  for (const command of thread.commands) {
    if (command.kind === "stage") stage = command.stage;
    if (command.kind === "open" || command.kind === "close") {
      file = command.kind === "open" ? command.file : 0;
      view = null;
      cameras = {};
    }
    if (!file) continue;
    if (command.kind === "view") view = command.view;
    if (command.kind === "gesture" && command.gesture.kind === "place") {
      const placed = command.gesture.camera;
      cameras = { ...cameras, [placed.kind]: placed };
    }
  }
  return { stage, file, view, cameras };
};
