/**
 * Draws one canvas. The engine decides what to load and draw; this file only carries
 * messages between it, the main thread and the data workers.
 */
import { DOWNLOAD_MS, inTime } from "./http";
import { Owners } from "./owners";
import type {
  BlockCommand,
  BlockEvent,
  CapturedPixels,
  GraphicsInterface,
  RenderCommand,
  RenderEvent,
  RenderStop,
  Report,
  TickMessage,
} from "./protocol";
import { isAtRest } from "./report";
import { hear, messageOf, serve } from "./scope";
import type { LensRenderer } from "./wasm/render_webgpu";

const post = serve<RenderCommand, RenderEvent>((command) => receive(command));

/** A wake-up this close is the next refresh of the screen. */
const SOON_MS = 8;
/** A page in the background has no refreshes. If none has come for so long, a picture that somebody
 * waits for is made without them. */
const UNSEEN_MS = 200;
/** What the GPU says between two ticks, such as that it is gone, is only heard in the next one.
 * So there is always a next one. */
const PULSE_MS = 2000;
/** So long the GPU may take to open. */
const OPEN_MS = 30_000;

let renderer: LensRenderer | null = null;
let ports: MessagePort[] = [];
let owners = new Owners(1);
/** The open file, by the number that the data workers know. 0 is none. */
let file = 0;
/** Whether it has been given a view. Before that the engine shows one of its own, of which nobody
 * wants to hear. */
let hasView = false;
/** The requests that have not been answered, and which data worker has them. */
const asked = new Map<number, { port: MessagePort; command: BlockCommand }>();
let refresh = 0;
/** Runs while a refresh is waited for that may never come. */
let doubt = 0;
/** Whether none has come. */
let isUnseen = false;
/** Whether a tick is on its way that does not wait for one. */
let isHurrying = false;
/** A phone takes the GPU away from a page in the background. There nothing is done without a
 * refresh. */
let isHandheld = false;
let timer = 0;
let isListening = false;
/** The last report. The engine does not repeat itself, so after a tick it still holds. */
let latest: Report | null = null;
/** Whether it was passed on, since somebody has asked for another picture. They want to know when
 * it is there, also if nothing in the report is new. */
let isTold = true;
/** The picture that somebody waits for: when it is taken at the latest, and what was reported
 * about the pixels that are on their way. */
let capture: { id: number; until: number; taken: Report | null } | null = null;
/** Only with WebGL2, which has to be asked for what WebGPU tells. */
let gl: WebGL2RenderingContext | null = null;
let isLost = false;

const load = (graphics: GraphicsInterface) =>
  graphics === "webgpu" ? import("./wasm/render_webgpu") : import("./wasm/render_webgl");

const ask = (port: MessagePort, command: BlockCommand) => port.postMessage(command);

const stop = (reason: RenderStop, message: string) => {
  renderer = null;
  cancelAnimationFrame(refresh);
  clearTimeout(timer);
  post({ kind: "stopped", reason, message });
};

/** Runs something that uses the engine. An exception, such as a trap or a lack of memory,
 * stops the module in the middle of something, and that is its end. */
const guard = (action: (engine: LensRenderer) => void) => {
  if (!renderer) return;
  try {
    action(renderer);
  } catch (error) {
    stop("crash", messageOf(error));
  }
};

/** Goes on if the engine has only refused something. Its own errors have this class and none
 * below it. */
const forgive = (error: unknown) => {
  if (!(error instanceof Error) || error.constructor !== Error) throw error;
  post({ kind: "fault", message: error.message });
};

const wake = () => {
  if (!renderer) return;
  if (refresh === 0) {
    refresh = requestAnimationFrame(() => {
      refresh = 0;
      clearTimeout(doubt);
      doubt = 0;
      isUnseen = false;
      guard(tick);
    });
  }
  if (!capture || isHandheld) return;
  if (isUnseen) hurry();
  else if (doubt === 0) {
    doubt = self.setTimeout(() => {
      doubt = 0;
      isUnseen = true;
      hurry();
    }, UNSEEN_MS);
  }
};

const hurry = () => {
  if (isHurrying) return;
  isHurrying = true;
  turns.port2.postMessage("tick");
};

const tick = (engine: LensRenderer) => {
  clearTimeout(timer);
  if (isLost) {
    stop("lost", "the canvas has lost the GPU");
    return;
  }
  const isWaitedFor = capture !== null && !capture.taken;
  const message = JSON.parse(engine.tick(isWaitedFor)) as TickMessage;
  for (const { id, affinity, rank, request } of message.start ?? []) {
    const port = ports[owners.of(affinity)];
    const command: BlockCommand = { kind: "read", file, job: id, rank, request };
    asked.set(id, { port, command });
    ask(port, command);
  }
  for (const job of message.cancel ?? []) {
    const port = asked.get(job)?.port;
    asked.delete(job);
    if (port) ask(port, { kind: "cancel", job });
  }
  if (message.trouble) {
    // Also after a command that failed: a picture that may be wrong is not shown.
    stop(message.trouble.kind, message.trouble.message);
    return;
  }
  if (message.report) {
    // The question makes the worker wait for the GPU, so it is asked once for every picture.
    if (gl && isAtRest(message.report) && gl.getError() === gl.OUT_OF_MEMORY) {
      stop("memory", "the GPU has not enough memory");
      return;
    }
    latest = message.report;
    isTold = false;
  }
  if (latest && hasView && !isTold) {
    isTold = true;
    post({ kind: "report", file, report: latest });
  }
  advanceCapture(engine);

  const next = Math.min(
    message.wake ?? Infinity,
    capture && !capture.taken ? capture.until : Infinity,
  );
  const delay = next - performance.now();
  if (delay <= SOON_MS) wake();
  else if (delay < Infinity) timer = self.setTimeout(wake, delay);
  listen();
};

/** A timer that was started by a timer takes 4 ms at least. One that was started by a message does
 * not. */
const turns = new MessageChannel();

/** Hears after a tick what the GPU has to say. How long its work took decides how good the next
 * picture may be, so a millisecond counts. Safari lets the worker wait until the GPU is done, and
 * the engine sees that by when the message comes. WebGL2 says nothing by itself, so it is asked
 * until the work is finished. */
const listen = () => {
  if (isListening) return;
  isListening = true;
  turns.port2.postMessage(null);
};
turns.port1.onmessage = ({ data }) => {
  if (data === "tick") {
    isHurrying = false;
    guard(tick);
    return;
  }
  isListening = false;
  guard((engine) => {
    if (!engine.poll()) return;
    isListening = true;
    self.setTimeout(() => turns.port2.postMessage(null), 1);
  });
};

const replyCapture = (captured: CapturedPixels | null) => {
  if (!capture) return;
  const transfer = captured ? [captured.pixels.buffer] : [];
  post({ kind: "captured", id: capture.id, captured }, transfer);
  capture = null;
};

/** Takes the picture when it is at rest or its time is up, and hands it over when its pixels
 * have arrived. */
const advanceCapture = (engine: LensRenderer) => {
  if (!capture) return;
  if (!latest) {
    replyCapture(null);
    return;
  }
  const isLate = performance.now() >= capture.until;
  // Pixels on their way are not about what has changed since.
  if (capture.taken !== latest && !isLate) capture.taken = null;
  if (!capture.taken) {
    if (!isAtRest(latest) && !isLate) return;
    if (!engine.capture()) {
      replyCapture(null);
      return;
    }
    capture.taken = latest;
  }
  try {
    const picture = engine.captured();
    if (!picture) {
      wake();
      return;
    }
    const { width, height } = picture;
    const pixels = picture.pixels as Uint8Array<ArrayBuffer>;
    picture.free();
    const isUnfinished = capture.taken !== latest || !isAtRest(capture.taken);
    replyCapture({ width, height, pixels, isUnfinished });
  } catch (error) {
    replyCapture(null);
    forgive(error);
  }
};

const receiveBlock = (message: BlockEvent) => {
  if (message.kind === "alive") {
    guard((engine) => engine.alive());
    return;
  }
  // An answer to a request of an earlier renderer, or one that was cancelled.
  if (!asked.delete(message.job)) return;
  guard((engine) => {
    if (message.kind === "block") {
      const { job, stats, samples, sent, waited } = message;
      engine.blockArrived(job, stats, samples, sent, waited);
    } else {
      engine.blockFailed(message.job, JSON.stringify(message.failure));
    }
  });
  wake();
};

const init = async (command: Extract<RenderCommand, { kind: "init" }>) => {
  const { canvas, graphics, machine, module, retreat, mayCompileAhead } = command;
  ports = command.ports;
  isHandheld = machine.handheld;
  for (const port of ports) hear(port, receiveBlock);
  // Dealt with in a tick, as with WebGPU, and so not while nobody looks at the page: a phone
  // takes the GPU away from pages in the background.
  canvas.addEventListener("webglcontextlost", () => {
    isLost = true;
    wake();
  });
  /** What it means if the next step fails. */
  let reason: RenderStop = "download";
  try {
    const bindings = await inTime(load(graphics), DOWNLOAD_MS);
    reason = "crash";
    await bindings.default({ module_or_path: module });
    reason = "no-gpu";
    // Both modules have the same class.
    const { LensRenderer } = bindings;
    const opening = LensRenderer.open(canvas, JSON.stringify(machine), retreat, mayCompileAhead);
    renderer = await inTime(opening as Promise<LensRenderer>, OPEN_MS);
    if (graphics === "webgl") gl = canvas.getContext("webgl2");
    self.setInterval(wake, PULSE_MS);
    post({ kind: "ready", gpu: JSON.parse(renderer.describe()) });
  } catch (error) {
    stop(reason, messageOf(error));
  }
};

const obey = (engine: LensRenderer, command: RenderCommand) => {
  switch (command.kind) {
    case "close":
      file = 0;
      hasView = false;
      // Nobody waits any more.
      capture = null;
      if (command.keepsPicture) engine.leaveSource();
      else engine.closeSource();
      break;
    case "open":
      file = command.file;
      hasView = false;
      owners = new Owners(command.readers);
      engine.openSource(JSON.stringify(command.info));
      break;
    case "view":
      hasView = true;
      isTold = false;
      engine.setView(JSON.stringify(command.view));
      break;
    case "gesture":
      isTold = false;
      engine.gesture(command.viewport, JSON.stringify(command.gesture));
      break;
    case "stage":
      isTold = false;
      engine.setStage(JSON.stringify(command.stage));
      break;
    case "retry":
      engine.retry();
      break;
    case "reader": {
      const { index, port } = command;
      const before = ports[index];
      before.close();
      ports[index] = port;
      hear(port, receiveBlock);
      for (const request of asked.values()) {
        if (request.port !== before) continue;
        request.port = port;
        ask(port, request.command);
      }
      break;
    }
    case "capture":
      // A second one replaces the first.
      replyCapture(null);
      capture = { id: command.id, until: performance.now() + command.withinMs, taken: null };
      break;
  }
};

const handle = (command: RenderCommand) => {
  guard((engine) => {
    try {
      obey(engine, command);
    } catch (error) {
      forgive(error);
    }
  });
  wake();
};

// Commands wait for the GPU, however late it comes, and are then carried out in their order.
let begin!: (gpu: Promise<void>) => void;
const ready = new Promise<void>((resolve) => {
  begin = resolve;
});
const receive = (command: RenderCommand) => {
  // Whether that worked is seen when it is needed.
  if (command.kind === "prepare") load(command.graphics).catch(() => undefined);
  else if (command.kind === "init") begin(init(command));
  else void ready.then(() => handle(command));
};
