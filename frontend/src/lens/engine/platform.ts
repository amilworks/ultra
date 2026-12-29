/** What the engine needs from the browser. Tests bring their own. */
import { DOWNLOAD_MS } from "./http";
import { hasWebGpu, moduleOf, type ModuleName } from "./modules";
import type {
  DataCommand,
  DataEvent,
  Machine,
  RenderCommand,
  RenderEvent,
} from "./protocol";
import { PING, PONG } from "./scope";

/** Why a worker is of no use: its script did not arrive, or it has ended or does not answer. */
export type ThreadStop = "download" | "crash";

/** A worker, seen from the main thread. */
export interface Thread<Command, Event> {
  post(command: Command, transfer?: Transferable[]): void;
  /** Set once, before the first command. */
  listen(
    onEvent: (event: Event) => void,
    onStop: (reason: ThreadStop, message: string) => void,
  ): void;
  terminate(): void;
}

export interface Platform {
  machine: Machine;
  /** Whether a worker can draw to a canvas. */
  hasWorkerCanvas: boolean;
  hasWebGpu: boolean;
  /** Compiled once per page, however often it is asked for. */
  module(name: ModuleName): Promise<WebAssembly.Module>;
  renderThread(): Thread<RenderCommand, RenderEvent>;
  dataThread(): Thread<DataCommand, DataEvent>;
  /** A new canvas element and the half of it that a worker draws to. */
  canvas(): { element: HTMLElement; surface: OffscreenCanvas };
  /** Calls back whenever the network is there again. Returns how to stop that. */
  onOnline(callback: () => void): () => void;
}

/** How often a worker is asked whether it is alive, */
const PING_MS = 5_000;
/** and how many questions in a row it may leave open. Compiling shaders takes long on some
 * machines, and the worker says nothing meanwhile. */
const PATIENCE = 6;
/** The same for one whose script is still on its way. */
const DOWNLOAD_PATIENCE = DOWNLOAD_MS / PING_MS;

export const thread = <Command, Event>(worker: Worker): Thread<Command, Event> => {
  /** The first thing a worker says is that its script is there. */
  let hasSpoken = false;
  let unanswered = 0;
  let timer = 0;
  return {
    post: (command, transfer = []) => worker.postMessage(command, transfer),
    listen: (onEvent, onStop) => {
      const stop = (message: string) => {
        clearInterval(timer);
        onStop(hasSpoken ? "crash" : "download", message);
      };
      worker.onmessage = ({ data }: MessageEvent<Event | typeof PONG>) => {
        hasSpoken = true;
        unanswered = 0;
        if (data !== PONG) onEvent(data as Event);
      };
      worker.onerror = (error) => stop(error.message || "the worker did not start");
      worker.onmessageerror = () => stop("a message could not be read");
      // Questions are counted, not seconds, because a computer that sleeps has no answers.
      timer = window.setInterval(() => {
        if (document.hidden) return;
        if (unanswered >= (hasSpoken ? PATIENCE : DOWNLOAD_PATIENCE)) {
          stop("the worker does not answer");
          return;
        }
        unanswered += 1;
        worker.postMessage(PING);
      }, PING_MS);
    },
    terminate: () => {
      clearInterval(timer);
      worker.terminate();
    },
  };
};

const describeMachine = (): Machine => {
  // Not in every browser, and not in TypeScript's types.
  const { deviceMemory } = navigator as Navigator & { deviceMemory?: number };
  const handheld = window.matchMedia("(pointer: coarse)").matches && !matchMedia("(hover: hover)").matches;
  // One thread for the page, one for drawing.
  const spare = (navigator.hardwareConcurrency || 4) - 2;
  return {
    memoryGb: deviceMemory ?? null,
    handheld,
    workers: Math.min(Math.max(spare, 1), handheld ? 2 : 6),
  };
};

export const browserPlatform = (): Platform => ({
  machine: describeMachine(),
  hasWorkerCanvas: "transferControlToOffscreen" in HTMLCanvasElement.prototype,
  hasWebGpu: hasWebGpu(),
  module: moduleOf,
  renderThread: () =>
    thread(
      new Worker(new URL("./render.worker.ts", import.meta.url), {
        type: "module",
        name: "lens-render",
      }),
    ),
  dataThread: () =>
    thread(
      new Worker(new URL("./data.worker.ts", import.meta.url), {
        type: "module",
        name: "lens-data",
      }),
    ),
  canvas: () => {
    const element = document.createElement("canvas");
    return { element, surface: element.transferControlToOffscreen() };
  },
  onOnline: (callback) => {
    window.addEventListener("online", callback);
    return () => window.removeEventListener("online", callback);
  },
});
