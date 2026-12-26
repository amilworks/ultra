/** For the tests of the controller and the parked engine: an engine and a server that do only
 * what the test says. */
import type { EngineEvents, LensEngine, StopReason } from "../engine/client";
import type {
  Gesture,
  GpuDescription,
  LensDocument,
  Opened,
  Stage,
  View,
} from "../engine/protocol";

const superseded = () => new DOMException("Not needed any more", "AbortError");

/** Behaves towards the outside as `LensEngine` does, and writes down what it is told. */
export class StandInEngine implements Pick<LensEngine, keyof LensEngine> {
  /** All that were made, in this order. */
  static readonly all: StandInEngine[] = [];
  /** The files it was asked to open. */
  readonly documents: LensDocument[] = [];
  /** What it was told about the present file. */
  told: { stage?: Stage; view?: View; gesture?: Gesture; retry?: true }[] = [];
  isOver = false;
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
    this.close();
    this.documents.push(document);
    return new Promise((resolve, reject) => {
      this.opening = { resolve, reject };
    });
  }
  close(): void {
    this.opening?.reject(superseded());
    this.opening = null;
    this.told = [];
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
  contrast = () => new Promise<never>(() => {});
  contrastInSight = () => new Promise<never>(() => {});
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
