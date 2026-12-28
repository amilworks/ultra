/**
 * The Lens engine as the interface uses it: one canvas, the workers behind it, and what
 * happens when one of them stops.
 *
 * An engine takes seconds to start and belongs to a place on the page, not to a file. It
 * shows one file after the other.
 *
 * The main thread owns what is shown (a `View`) and where (a `Stage`), and it remembers the
 * cameras of the last report. With the file these are enough to start a new renderer that
 * shows the same picture.
 */
import { browserPlatform, type Platform, type Thread, type ThreadStop } from "./platform";
import type {
  Camera,
  CapturedPixels,
  Contrast,
  DataCommand,
  DataEvent,
  DisplayWindow,
  Failure,
  Gesture,
  GpuDescription,
  GraphicsInterface,
  Histogram,
  InSight,
  LensDocument,
  Opened,
  Otsu,
  RenderCommand,
  RenderEvent,
  RenderStop,
  Report,
  SampleValue,
  Stage,
  Vec3,
  View,
} from "./protocol";
import { isAtRest } from "./report";

export type StopReason =
  /** The browser has neither WebGPU nor WebGL2 for a worker. */
  | "no-gpu"
  /** The engine's files could not be downloaded. */
  | "download"
  /** It stopped again and again. */
  | "unstable";

export interface EngineEvents {
  /** What is on screen has changed, or was asked for again. Never about a file that was closed, nor
   * before the first view of a file. */
  onReport(report: Report): void;
  /** The GPU is open. Again after every restart. */
  onReady?(gpu: GpuDescription): void;
  /** For diagnostics. The engine goes on, if need be with a new worker. */
  onFault?(message: string): void;
  /** The engine has given up. */
  onStopped(reason: StopReason, message: string): void;
}

/** The file cannot be shown by this engine. */
export class LensRefusedError extends Error {
  override name = "LensRefusedError";
}

/** A question about the data has no answer. */
export class LensDataError extends Error {
  override name = "LensDataError";

  constructor(
    readonly failure: Failure,
    message: string,
  ) {
    super(message);
  }
}

const superseded = () => new DOMException("Not needed any more", "AbortError");

/** Any other number would silently become one of these on its way into the reader. */
const isIndex = (number: number) => Number.isInteger(number) && number >= 0 && number < 2 ** 32;

type DataThread = Thread<DataCommand, DataEvent>;

interface OpenFile {
  number: number;
  document: LensDocument;
  opened: Opened | null;
  /** Whether all data workers read it. The first one reads a video alone. */
  isShared: boolean;
}

interface Waiting {
  resolve(value: unknown): void;
  reject(error: Error): void;
}

/** Somebody waits for an answer of a data worker. */
interface Question extends Waiting {
  command: DataCommand;
  /** Which worker answers it. */
  turn: number;
  /** A question during which a worker stops twice may be the reason for it. */
  isRepeated: boolean;
}

/** This many stops within this time are too many. If a worker hangs every time, for instance
 * because a program takes too long to compile, four of them take more than two minutes. */
const STOPS = 4;
/** And so are two losses of the GPU in the middle of a picture, which may be the reason. After
 * three crashes of its GPU process Chromium has no graphics for any page, until somebody starts it
 * again. */
const LOSSES = 2;
const STOPS_WITHIN_MS = 5 * 60_000;
/** Memory for chunks that may be needed again, shared by all data workers. */
const CACHE_MIB = { handheld: 48, desk: 256 };
/** Requests of each data worker at the same time. One of them may have everything to do: the
 * blocks of a slice are often in the same chunks. How many are open in all is limited by the
 * renderer, which does not ask for more blocks than it can take. */
const FETCHES = 24;
/** Those of the one that reads a video. It makes the chunks itself, and knows best what to make next if
 * it knows what will be needed. */
const FETCHES_ALONE = 64;
/** With more memory than this after a file, a data worker is replaced. */
const GROWN_BYTES = 32 * 1024 * 1024;
/** A finished picture takes a moment from the worker to the screen. */
const PRESENT_MS = 500;

export class LensEngine {
  private render: Thread<RenderCommand, RenderEvent> | null = null;
  private data: DataThread[] = [];
  /** Data workers that are starting, each with the one of these whose place it takes. */
  private readonly next = new Map<DataThread, DataThread>();
  /** Whether the workers have their modules. What was said before is said again then. */
  private canDraw = false;
  private canRead = false;
  private element: HTMLElement | null = null;
  /** Whether it shows the finished picture of what was asked for last. */
  private isFinished = false;
  /** One with the same picture whose renderer has stopped. It covers the new one until that is
   * as far, or until another picture is asked for. */
  private previous: HTMLElement | null = null;

  private file: OpenFile | null = null;
  /** Whether the canvas may still have the picture of the file before. */
  private keepsPicture = false;
  private opening: Waiting | null = null;
  private view: View | null = null;
  private stage: Stage | null = null;
  /** There is one for all slices and one for the volume. */
  private readonly cameras = new Map<Camera["kind"], { camera: Camera; fitted: boolean }>();

  private readonly questions = new Map<number, Question>();
  private readonly captures = new Map<number, Waiting>();
  private counter = 0;

  private graphics: GraphicsInterface;
  private retreat = 0;
  private mayCompileAhead = true;
  private stops: { time: number; isLoss: boolean }[] = [];
  /** Why nothing can be asked any more. */
  private over: Error | null = null;
  private readonly stopListening: () => void;

  /** The canvas becomes the first child of `container` and has the class `lens-canvas`. */
  constructor(
    private readonly container: HTMLElement,
    private readonly events: EngineEvents,
    private readonly platform: Platform = browserPlatform(),
  ) {
    this.graphics = platform.hasWebGpu ? "webgpu" : "webgl";
    this.stopListening = platform.onOnline(() => this.retry());
    if (platform.hasWorkerCanvas) {
      this.startData();
      this.startRender();
    } else {
      // Not before the caller has the engine in hand.
      queueMicrotask(() => this.giveUp("no-gpu", "a worker cannot draw to a canvas"));
    }
  }

  /** Opens a file instead of the present one. The promise fails with a `LensRefusedError` if
   * it cannot be shown. */
  open(document: LensDocument): Promise<Opened> {
    if (this.over) return Promise.reject(this.over);
    // Without a file, the canvas may have a picture that was kept until this one is there.
    this.close({ keepsPicture: !this.file });
    const opened = new Promise<Opened>((resolve, reject) => {
      this.opening = { resolve: resolve as Waiting["resolve"], reject };
    });
    this.file = { number: ++this.counter, document, opened: null, isShared: true };
    if (this.canRead) this.sendFile();
    return opened;
  }

  /** Forgets the file and empties the viewports at once. If the next one is another picture of the
   * same file, the present one can stay on the canvas until that is there. After a quarter of a
   * second it goes in any case. */
  close({ keepsPicture = false }: { keepsPicture?: boolean } = {}): void {
    this.opening?.reject(superseded());
    this.opening = null;
    this.rejectAll(this.questions);
    this.rejectAll(this.captures);
    this.expectAnother();
    this.cameras.clear();
    this.view = null;
    // The canvas is empty, or keeps what it has.
    if (!this.file && (keepsPicture || !this.keepsPicture)) return;
    this.file = null;
    this.keepsPicture = keepsPicture;
    this.tell({ kind: "close", keepsPicture });
    for (const thread of this.data) thread.post({ kind: "close" });
  }

  /** What is shown of the open file. */
  setView(view: View): void {
    const isFirst = this.view === null;
    this.view = view;
    this.expectAnother();
    if (isFirst) this.showFile();
    else this.tell({ kind: "view", view });
  }

  /** Moves a camera. Before the engine is ready there is nothing to move, but a camera can be
   * placed. */
  gesture(viewport: number, gesture: Gesture): void {
    if (gesture.kind === "place") this.remember(gesture);
    this.expectAnother();
    this.tell({ kind: "gesture", viewport, gesture });
  }

  /** The size of the canvas, its colours, and the viewports on it. */
  setStage(stage: Stage): void {
    this.stage = stage;
    this.expectAnother();
    this.tell({ kind: "stage", stage });
  }

  /** Tries everything again that could not be loaded. */
  retry(): void {
    this.tell({ kind: "retry" });
  }

  /** The stored values of one level-0 sample, one per channel. All numbers are whole: which
   * sample is shown at a place is for the caller to say. It fails as a whole if one of them
   * cannot be loaded, so channels that shall not depend on each other are asked for one by one.
   * What they share is still fetched once. They come out of the chunks that slices across the axis
   * `across` are cut from. */
  probe(
    time: number,
    index: Vec3,
    across: number,
    channels: number[],
    signal?: AbortSignal,
  ): Promise<SampleValue[]> {
    return this.ask(
      (id) => ({ kind: "probe", id, time, index, across, channels }),
      [time, ...index, across, ...channels],
      signal,
    );
  }

  /** The distribution of a channel, in physical units: of the samples that a full `contrast`
   * looks at first, between two values or of all that are found. `null` where there is no
   * contrast. */
  measure(
    channel: number,
    { bins, range = null }: { bins: number; range?: DisplayWindow | null },
    signal?: AbortSignal,
  ): Promise<Histogram | null> {
    return this.ask(
      (id) => ({ kind: "measure", id, channel, bins, range }),
      [channel, bins],
      signal,
      this.turnOf(channel),
    );
  }

  /** A window for a channel whose file does not state one, the values that were seen, and
   * whether they look like labels. `null` for labels, for photos and for data without any
   * difference. A glance is for the first picture: it looks at a few places only, and may miss
   * what is rare. What somebody waits for is loaded before the samples for a full look. */
  contrast(
    channel: number,
    { isGlance = false }: { isGlance?: boolean } = {},
    signal?: AbortSignal,
  ): Promise<Contrast | null> {
    return this.ask(
      (id) => ({ kind: "contrast", id, channel, isGlance }),
      [channel],
      signal,
      this.turnOf(channel),
    );
  }

  /** A window for what is on screen, by the rules of `contrast`. `null` if there is no difference
   * in it. */
  contrastInSight(
    channel: number,
    sight: InSight,
    { isGlance = false }: { isGlance?: boolean } = {},
    signal?: AbortSignal,
  ): Promise<Contrast | null> {
    const { time, level, from, to } = sight;
    return this.ask(
      (id) => ({ kind: "contrastInSight", id, channel, sight, isGlance }),
      [channel, time, level, ...from, ...to],
      signal,
      this.turnOf(channel),
    );
  }

  /** Otsu's threshold of a channel at one time point: the same that the previous viewer finds.
   * `null` where there is no contrast, and where a single chunk is too large to be read only for
   * this. */
  otsu(time: number, channel: number, signal?: AbortSignal): Promise<Otsu | null> {
    return this.ask(
      (id) => ({ kind: "otsu", id, time, channel }),
      [time, channel],
      signal,
      this.turnOf(channel),
    );
  }

  /** The canvas as pixels, after everything that was said before. It is the exact picture, as
   * soon as that is at rest, and the last report is then about it. After `withinMs` it is the
   * picture as it is, marked as unfinished. Fails if there is nothing to show, if `capture` is
   * called again meanwhile, and if the engine is started again. */
  capture({ withinMs = 5000 }: { withinMs?: number } = {}): Promise<CapturedPixels> {
    if (this.over) return Promise.reject(this.over);
    if (!this.canDraw) return Promise.reject(superseded());
    const id = ++this.counter;
    const captured = new Promise<CapturedPixels>((resolve, reject) => {
      this.captures.set(id, { resolve: resolve as Waiting["resolve"], reject });
    });
    this.tell({ kind: "capture", id, withinMs });
    return captured;
  }

  /** Ends all workers and removes the canvas. */
  dispose(): void {
    this.end(superseded());
  }

  private end(reason: Error): void {
    this.close();
    this.over ??= reason;
    this.canDraw = false;
    this.canRead = false;
    this.stopListening();
    this.render?.terminate();
    this.render = null;
    this.endData();
    this.element?.remove();
  }

  // --- Questions ---

  /** Several channels are asked for at once. Those in the same chunks go to one worker, and
   * so do all questions about one channel. */
  private turnOf(channel: number): number {
    const levels = this.file?.opened?.info.levels ?? [];
    return Math.floor(channel / (levels[levels.length - 1]?.chunk.c ?? 1));
  }

  /** `indices` are the numbers in the question that must be whole. Without a `turn`, always the
   * same worker answers: neighbouring samples are in a chunk that it has decoded. */
  private ask<T>(
    question: (id: number) => DataCommand,
    indices: number[],
    signal?: AbortSignal,
    turn = 0,
  ): Promise<T> {
    if (this.over) return Promise.reject(this.over);
    if (!this.file?.opened || signal?.aborted) return Promise.reject(superseded());
    if (!indices.every(isIndex)) {
      return Promise.reject(new RangeError(`not whole numbers from 0 on: ${indices.join(", ")}`));
    }
    const id = ++this.counter;
    const command = question(id);
    const answer = new Promise<T>((resolve, reject) => {
      const waiting = { resolve: resolve as Waiting["resolve"], reject };
      this.questions.set(id, { ...waiting, command, turn, isRepeated: false });
    });
    if (this.canRead) this.readerFor(turn)?.post(command);
    const giveUp = () => {
      if (this.settle(this.questions, id, (waiting) => waiting.reject(superseded()))) {
        this.readerFor(turn)?.post({ kind: "cancel", id });
      }
    };
    signal?.addEventListener("abort", giveUp, { once: true });
    const forget = () => signal?.removeEventListener("abort", giveUp);
    answer.then(forget, forget);
    return answer;
  }

  private readerFor(turn: number): DataThread | undefined {
    return this.data[turn % this.readers];
  }

  /** How many data workers read the open file. */
  private get readers(): number {
    return this.file?.isShared === false ? 1 : this.data.length;
  }

  private settle<T extends Waiting>(
    list: Map<number, T>,
    id: number,
    action: (waiting: T) => void,
  ): boolean {
    const waiting = list.get(id);
    if (!waiting) return false;
    list.delete(id);
    action(waiting);
    return true;
  }

  private rejectAll(list: Map<number, Waiting>): void {
    const all = [...list.values()];
    list.clear();
    for (const waiting of all) waiting.reject(superseded());
  }

  // --- Workers ---

  private startData(): void {
    this.endData();
    this.canRead = false;
    const { machine } = this.platform;
    this.data = Array.from({ length: machine.workers }, () => this.dataThread());
    const threads = this.data;
    this.platform.module("data").then(
      (module) => {
        if (this.data !== threads) return;
        this.canRead = true;
        for (const thread of threads) thread.post({ kind: "init", module });
        this.sendFile();
      },
      (error: Error) => this.giveUp("download", error.message),
    );
  }

  private endData(): void {
    for (const thread of [...this.data, ...this.next.keys()]) thread.terminate();
    this.data = [];
    this.next.clear();
  }

  private dataThread(): DataThread {
    const thread = this.platform.dataThread();
    thread.listen(
      (event) => {
        if (this.data.includes(thread)) this.onData(event, thread);
        else this.onNext(event, thread);
      },
      (reason, message) => {
        if (this.data.includes(thread)) this.recover(reason, message, "data");
        else this.giveUpNext(thread);
      },
    );
    return thread;
  }

  /** Puts a new data worker in the place of one whose memory has grown with a file that is closed.
   * A module never gives memory back, only the end of its worker does. The old one answers until
   * the new one can, and stays if that does not start. */
  private renew(old: DataThread): void {
    if ([...this.next.values()].includes(old)) return;
    const thread = this.dataThread();
    this.next.set(thread, old);
    this.platform.module("data").then(
      (module) => {
        if (!this.next.has(thread)) return;
        thread.post({ kind: "init", module });
        // It has nothing to close, and says so as soon as it has its module.
        thread.post({ kind: "close" });
      },
      () => this.giveUpNext(thread),
    );
  }

  /** One of the new ones has its module, or has stopped before that. */
  private onNext(event: DataEvent, thread: DataThread): void {
    const old = this.next.get(thread);
    if (!old) return;
    if (event.kind !== "closed") {
      this.giveUpNext(thread);
      return;
    }
    this.next.delete(thread);
    const index = this.data.indexOf(old);
    this.data[index] = thread;
    const { port1, port2 } = new MessageChannel();
    thread.post({ kind: "connect", port: port1 }, [port1]);
    this.render?.post({ kind: "reader", index, port: port2 }, [port2]);
    // The next file may be open already.
    this.sendFile([thread]);
    old.terminate();
  }

  private giveUpNext(thread: DataThread): void {
    if (this.next.delete(thread)) thread.terminate();
  }

  private startRender(): void {
    this.render?.terminate();
    this.canDraw = false;
    this.rejectAll(this.captures);
    if (this.isFinished) {
      this.uncover();
      this.previous = this.element;
    } else {
      this.element?.remove();
    }
    this.isFinished = false;
    const { element, surface } = this.platform.canvas();
    element.className = "lens-canvas";
    element.setAttribute("aria-hidden", "true");
    this.container.prepend(element);
    this.element = element;

    const thread = this.platform.renderThread();
    this.render = thread;
    thread.listen(
      (event) => {
        if (this.render === thread) this.onRender(event);
      },
      (reason, message) => {
        if (this.render === thread) this.recover(reason, message, "render");
      },
    );
    const ports = this.data.map((data) => {
      const { port1, port2 } = new MessageChannel();
      data.post({ kind: "connect", port: port1 }, [port1]);
      return port2;
    });
    const { graphics, retreat, mayCompileAhead } = this;
    const { machine } = this.platform;
    thread.post({ kind: "prepare", graphics });
    this.platform.module(graphics).then(
      (module) => {
        if (this.render !== thread) return;
        thread.post(
          {
            kind: "init",
            module,
            graphics,
            canvas: surface,
            ports,
            machine,
            retreat,
            mayCompileAhead,
          },
          [surface, ...ports],
        );
        this.canDraw = true;
        this.replay();
      },
      (error: Error) => {
        if (this.render === thread) this.giveUp("download", error.message);
      },
    );
  }

  /** Says something to the renderer. One that is about to start hears it from `replay`. */
  private tell(command: RenderCommand): void {
    if (this.canDraw) this.render?.post(command);
  }

  /** Tells a new renderer everything the previous one knew. */
  private replay(): void {
    if (this.stage) this.tell({ kind: "stage", stage: this.stage });
    this.showFile();
  }

  /** Tells the renderer about the open file, once somebody has said what to show of it. Without a
   * view it would show one of its own, while the samples may still have to say what the file is. It
   * forgets the view and the cameras with every file, also those that it was told while this one
   * was being opened. */
  private showFile(): void {
    if (!this.file?.opened || !this.view) return;
    const { number, opened } = this.file;
    this.tell({ kind: "open", file: number, info: opened.info, readers: this.readers });
    this.tell({ kind: "view", view: this.view });
    // It does not matter in which viewport.
    for (const { camera, fitted } of this.cameras.values()) {
      this.tell({ kind: "gesture", viewport: 0, gesture: { kind: "place", camera, fitted } });
    }
  }

  /** Tells data workers about the open file, and asks them what nobody has answered yet. */
  private sendFile(threads = this.data): void {
    if (!this.file) return;
    const { handheld, workers } = this.platform.machine;
    const cache = handheld ? CACHE_MIB.handheld : CACHE_MIB.desk;
    for (const thread of threads) {
      thread.post({
        kind: "open",
        file: this.file.number,
        document: this.file.document,
        cacheMib: Math.floor(cache / workers),
        fetches: FETCHES,
        alone: thread === this.data[0] ? { cacheMib: cache, fetches: FETCHES_ALONE } : null,
      });
      for (const { command, turn } of this.questions.values()) {
        if (this.readerFor(turn) === thread) thread.post(command);
      }
    }
  }

  private onData(event: DataEvent, thread: DataThread): void {
    switch (event.kind) {
      case "opened":
        // All of them read the document. One answer is enough.
        if (event.file !== this.file?.number || this.file.opened) return;
        this.file.opened = event.opened;
        this.file.isShared = event.isShared;
        this.showFile();
        this.opening?.resolve(event.opened);
        this.opening = null;
        break;
      case "refused":
        if (event.file !== this.file?.number) return;
        this.opening?.reject(new LensRefusedError(event.message));
        this.opening = null;
        break;
      case "closed":
        if (event.memory > GROWN_BYTES) this.renew(thread);
        break;
      case "values":
        this.settle(this.questions, event.id, ({ resolve }) => resolve(event.values));
        break;
      case "histogram":
        this.settle(this.questions, event.id, ({ resolve }) => resolve(event.histogram));
        break;
      case "contrast":
        this.settle(this.questions, event.id, ({ resolve }) => resolve(event.contrast));
        break;
      case "otsu":
        this.settle(this.questions, event.id, ({ resolve }) => resolve(event.otsu));
        break;
      case "failed":
        this.settle(this.questions, event.id, ({ reject }) =>
          reject(new LensDataError(event.failure, event.message)),
        );
        break;
      case "stopped":
        this.recover("crash", event.message, "data");
        break;
    }
  }

  private onRender(event: RenderEvent): void {
    switch (event.kind) {
      case "ready":
        this.events.onReady?.(event.gpu);
        break;
      case "report":
        // The last words about a file may arrive after it was closed.
        if (event.file !== this.file?.number) return;
        // A camera that no viewport shows stays as it was.
        event.report.viewports.forEach((viewport) => this.remember(viewport));
        this.isFinished = isAtRest(event.report);
        if (this.isFinished) this.uncoverSoon();
        this.events.onReport(event.report);
        break;
      case "captured":
        this.settle(this.captures, event.id, ({ resolve, reject }) =>
          event.captured
            ? resolve(event.captured)
            : reject(new Error("The picture could not be read back")),
        );
        break;
      case "fault":
        this.events.onFault?.(event.message);
        break;
      case "stopped":
        this.recover(event.reason, event.message, "render");
        break;
    }
  }

  // --- Recovery ---

  private remember({ camera, fitted }: { camera: Camera; fitted: boolean }): void {
    this.cameras.set(camera.kind, { camera, fitted });
  }

  /** From now on no canvas shows what is asked for, and none may pretend to. */
  private expectAnother(): void {
    this.isFinished = false;
    this.uncover();
  }

  private uncover(): void {
    this.previous?.remove();
    this.previous = null;
  }

  private uncoverSoon(): void {
    const { previous } = this;
    if (!previous) return;
    setTimeout(() => {
      if (this.previous === previous) this.uncover();
    }, PRESENT_MS);
  }

  private recover(
    reason: RenderStop | ThreadStop,
    message: string,
    where: "render" | "data",
  ): void {
    this.events.onFault?.(`${where} worker stopped (${reason}): ${message}`);
    // Whoever heard this may have ended the engine.
    if (this.over) return;
    if (reason === "download") {
      this.giveUp("download", message);
      return;
    }
    if (reason === "no-gpu") {
      if (this.graphics === "webgl") {
        this.giveUp("no-gpu", message);
        return;
      }
      this.graphics = "webgl";
      this.startRender();
      return;
    }
    const now = performance.now();
    // Only a picture that is being drawn can be the reason for what happens to the GPU,
    const isLoss = reason === "lost" && this.view !== null && !this.isFinished;
    // or a program that nobody had asked for. After that no renderer begins another one.
    if (where === "render") this.mayCompileAhead = false;
    const recent = this.stops.filter(({ time }) => now - time < STOPS_WITHIN_MS);
    this.stops = [...recent, { time: now, isLoss }];
    const losses = this.stops.filter((stop) => stop.isLoss).length;
    if (this.stops.length >= STOPS || losses >= LOSSES) {
      this.giveUp("unstable", message);
      return;
    }
    // With less memory a command that failed may succeed, too. A crash can happen to anybody
    // once. Twice in a row it may be a lack of memory.
    const isStarved = reason === "memory" || reason === "fault";
    if (isStarved || isLoss || this.stops.length > 1) this.retreat += 1;
    // Its drivers are others, and older.
    if (isLoss) this.graphics = "webgl";
    // What has been drawn without memory may be wrong.
    if (isStarved) this.isFinished = false;
    if (where === "data") {
      for (const [id, question] of this.questions) {
        if (question.isRepeated) {
          this.settle(this.questions, id, ({ reject }) =>
            reject(new LensDataError("damaged", message)),
          );
        }
        question.isRepeated = true;
      }
      this.startData();
    }
    this.startRender();
  }

  private giveUp(reason: StopReason, message: string): void {
    if (this.over) return;
    this.end(new Error(`the engine has stopped (${reason}): ${message}`));
    this.events.onStopped(reason, message);
  }
}
