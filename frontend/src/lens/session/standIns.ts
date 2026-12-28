/** For the tests of the controller and the parked engine: an engine and a server that do only
 * what the test says. */
import type { EngineEvents, LensEngine, StopReason } from "../engine/client";
import type {
  Contrast,
  Gesture,
  GpuDescription,
  InSight,
  LensDocument,
  Opened,
  Stage,
  View,
} from "../engine/protocol";

const superseded = () => new DOMException("Not needed any more", "AbortError");

interface Look {
  isGlance: boolean;
  /** What it is at, if not at all of the file. */
  sight?: InSight;
  answer(contrast: Contrast | null): void;
  fail(error: Error): void;
}

/** Behaves towards the outside as `LensEngine` does, and writes down what it is told. */
export class StandInEngine implements Pick<LensEngine, keyof LensEngine> {
  /** All that were made, in this order. */
  static readonly all: StandInEngine[] = [];
  /** The files it was asked to open. */
  readonly documents: LensDocument[] = [];
  /** What it was told about the present file. */
  told: { stage?: Stage; view?: View; gesture?: Gesture; retry?: true }[] = [];
  /** What it was asked about the samples of the present file, and has not answered. */
  readonly looks: Look[] = [];
  /** Whether the stage still has the picture of the file before. */
  keepsPicture = false;
  isOver = false;
  private hasFile = false;
  private opening: { resolve(opened: Opened): void; reject(error: Error): void } | null = null;

  constructor(
    readonly container: HTMLElement,
    readonly events: EngineEvents,
  ) {
    StandInEngine.all.push(this);
  }

  // --- What the interface says ---

  open(document: LensDocument): Promise<Opened> {
    if (this.isOver) return Promise.reject(superseded());
    if (this.hasFile) this.close();
    this.hasFile = true;
    this.documents.push(document);
    return new Promise((resolve, reject) => {
      this.opening = { resolve, reject };
    });
  }
  close({ keepsPicture = false } = {}): void {
    this.opening?.reject(superseded());
    this.opening = null;
    for (const { fail } of this.looks.splice(0)) fail(superseded());
    this.told = [];
    this.keepsPicture = keepsPicture && (this.hasFile || this.keepsPicture);
    this.hasFile = false;
  }
  dispose(): void {
    this.close();
    this.isOver = true;
  }
  setStage(stage: Stage): void {
    this.told.push({ stage });
  }
  setView(view: View): void {
    this.told.push({ view });
  }
  gesture(_viewport: number, gesture: Gesture): void {
    this.told.push({ gesture });
  }
  retry(): void {
    this.told.push({ retry: true });
  }
  probe = () => new Promise<never>(() => {});
  measure = () => new Promise<never>(() => {});
  contrast(
    _channel: number,
    { isGlance = false, sight }: { isGlance?: boolean; sight?: InSight } = {},
    signal?: AbortSignal,
  ): Promise<Contrast | null> {
    return new Promise((answer, fail) => {
      const look = { isGlance, sight, answer, fail };
      this.looks.push(look);
      signal?.addEventListener("abort", () => {
        if (this.looks.includes(look)) this.looks.splice(this.looks.indexOf(look), 1);
        fail(superseded());
      });
    });
  }
  contrastInSight(
    channel: number,
    sight: InSight,
    question: { isGlance?: boolean } = {},
    signal?: AbortSignal,
  ): Promise<Contrast | null> {
    return this.contrast(channel, { ...question, sight }, signal);
  }
  otsu = () => new Promise<never>(() => {});
  capture = () => new Promise<never>(() => {});

  // --- What the test says ---

  /** The GPU is open. */
  start(): void {
    this.events.onReady?.({} as GpuDescription);
  }
  /** The file that was asked for is open. */
  show(opened: Opened): void {
    this.opening?.resolve(opened);
    this.opening = null;
  }
  refuse(error: Error): void {
    this.opening?.reject(error);
    this.opening = null;
  }
  giveUp(reason: StopReason): void {
    this.dispose();
    this.events.onStopped(reason, "");
  }
}

interface Request {
  url: string;
  signal: AbortSignal;
  answer(status: number, content?: object, headers?: Record<string, string>): void;
}

/** Takes the place of `fetch`. */
export class StandInServer {
  readonly requests: Request[] = [];

  readonly fetch = (url: string, { signal }: { signal: AbortSignal }): Promise<Response> =>
    new Promise((resolve, reject) => {
      signal.addEventListener("abort", () => reject(superseded()));
      // The real one always says why there is nothing.
      const usual = (status: number) => (status < 400 ? {} : { error: "nothing" });
      const answer: Request["answer"] = (status, content = usual(status), headers = {}) =>
        resolve(new Response(JSON.stringify(content), { status, headers }));
      this.requests.push({ url, signal, answer });
    });

  /** The newest request. */
  get last(): Request {
    return this.requests[this.requests.length - 1];
  }
}
