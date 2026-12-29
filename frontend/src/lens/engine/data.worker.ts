/**
 * Fetches and decodes. The reader decides which bytes it needs; this file fetches them and
 * carries its answers to the renderer and the main thread.
 */
import { filmMemory, openFilm, type Film, type FilmDocument, type FilmHost } from "./film";
import {
  inTime,
  isBusy,
  isExplained,
  isPage,
  pause,
  readAtMost,
  retryAfter,
  SILENCE_MS,
  unless,
  waitedFor,
} from "./http";
import type {
  BlockCommand,
  BlockEvent,
  DataCommand,
  DataEvent,
  Failure,
  Opened,
  ReaderEvent,
} from "./protocol";
import { hear, messageOf, serve } from "./scope";
import initModule, { LensReader } from "./wasm/data";

const post = serve<DataCommand, DataEvent>((command) => receive(command));

/** Work goes on this long before the worker looks for messages, such as a cancellation. */
const SLICE_MS = 6;
/** So long a server may say that it has no time. The renderer has more patience than that. */
const PATIENCE_MS = 20_000;
/** The renderer hears this often that a decoder is at work. */
const ALIVE_MS = 5000;
/** Whether the server still unpacks the file, and has not come to this part yet. */
const isPreparing = (response: Response): boolean =>
  response.headers.get("X-Ultra-Lens") === "preparing";
/** Requests of the main thread are counted from here, those of the renderer from 1. */
const MAIN_THREAD_JOBS = 2 ** 31;

type ReadCommand = Extract<BlockCommand, { kind: "read" }>;

/** An open file with everything that belongs to it. */
interface OpenFile {
  number: number;
  reader: LensReader;
  /** Makes the chunks if the file is a video. */
  film: Film | null;
  store: URL;
  headers: Record<string, string>;
  fetches: Map<number, AbortController>;
  jobs: Set<number>;
  /** What has arrived since the last block, for the renderer to know the line. */
  news: Pick<Extract<BlockEvent, { kind: "block" }>, "sent" | "waited">;
}

/** That of the module. It is there before any command is carried out. */
let memory!: WebAssembly.Memory;
let file: OpenFile | null = null;
/** The last file that this worker was told to open. */
let latest = 0;
let port: MessagePort | null = null;
/** Requests for a file that this worker has not heard of yet. What the renderer says may
 * overtake what the main thread says. */
let early: ReadCommand[] = [];

const answer = (event: BlockEvent, transfer: Transferable[] = []) =>
  port?.postMessage(event, transfer);

const stop = (message: string) => {
  file = null;
  post({ kind: "stopped", message });
};

/** Runs something that uses the reader. A trap in the module ends it for good. */
const guard = <T>(action: () => T): T | undefined => {
  try {
    return action();
  } catch (error) {
    stop(messageOf(error));
    return undefined;
  }
};

// The browser writes down a few hundred requests. Each is looked up once, when it is done.
performance.onresourcetimingbufferfull = () => performance.clearResourceTimings();

/** When the renderer last heard that a decoder is at work. */
let saidAlive = -Infinity;

/** Yields to messages without the delay that timers have. */
const turns = new MessageChannel();
let scheduled = false;
const work = () => {
  if (scheduled) return;
  scheduled = true;
  turns.port2.postMessage(null);
};
turns.port1.onmessage = () => {
  scheduled = false;
  guard(() => {
    if (file && step(file)) work();
  });
};

/** Works for a moment. Returns whether there is more to do. */
const step = (open: OpenFile): boolean => {
  const end = performance.now() + SLICE_MS;
  while (performance.now() < end) {
    const event = JSON.parse(open.reader.poll()) as ReaderEvent;
    switch (event.kind) {
      case "idle":
        if (!open.film?.step()) return false;
        break;
      case "working":
        break;
      case "fetch":
        if (open.film) open.film.read(event);
        else void load(open, event);
        break;
      case "abort":
        open.film?.cancel(event.id);
        open.fetches.get(event.id)?.abort();
        open.fetches.delete(event.id);
        break;
      default:
        finish(open, event);
    }
  }
  return true;
};

const finish = (
  open: OpenFile,
  event: Extract<ReaderEvent, { job: number }>,
) => {
  open.jobs.delete(event.job);
  const id = event.job - MAIN_THREAD_JOBS;
  switch (event.kind) {
    case "block": {
      const block = open.reader.takeBlock();
      if (!block) return;
      const { stats, samples } = block;
      block.free();
      const { news } = open;
      open.news = { sent: 0 };
      const transfer = [stats.buffer, samples.buffer];
      answer({ kind: "block", job: event.job, stats, samples, ...news }, transfer);
      break;
    }
    case "values":
      post({ kind: "values", id, values: event.values });
      break;
    case "histogram":
      post({ kind: "histogram", id, histogram: event.histogram });
      break;
    case "contrast":
      post({ kind: "contrast", id, contrast: event.contrast });
      break;
    case "otsu":
      post({ kind: "otsu", id, otsu: event.otsu });
      break;
    case "failed":
      if (id >= 0) {
        post({ kind: "failed", id, failure: event.failure, message: event.message });
      } else {
        answer({ kind: "failed", job: event.job, failure: event.failure });
      }
      break;
  }
};

/** What an answer means that is not what was asked for. `engine/docs/wire.md`, section 2. */
const failureOf = (response: Response): Failure => {
  switch (response.status) {
    case 401:
      return "signed-out";
    case 403:
      return "not-allowed";
    case 404: {
      const isGone =
        isExplained(response) && response.headers.get("X-Ultra-Lens") !== "superseded";
      return isGone ? "not-allowed" : "changed";
    }
    case 408:
    case 429:
      return "server";
    case 502:
    case 503:
    case 504:
      // A proxy does not reach the server, for example while it starts again. The server itself
      // says so if it has no time.
      return isBusy(response) ? "server" : "offline";
    default:
      return response.status >= 500 || isPage(response) ? "server" : "damaged";
  }
};

/** Asks until the server has time. `seen` is how long it then took to begin with its answer. */
const request = async (address: URL, options: RequestInit & { signal: AbortSignal }) => {
  let since = performance.now();
  for (;;) {
    const asked = performance.now();
    const response = await inTime(fetch(address, options), SILENCE_MS);
    const now = performance.now();
    // It does have time, and will come to this part.
    if (isPreparing(response)) since = now;
    const wait = retryAfter(response);
    if (!isBusy(response) || now - since + wait > PATIENCE_MS) {
      return { response, seen: now - asked };
    }
    response.body?.cancel().catch(() => undefined);
    await pause(wait, options.signal);
  }
};

/** What came of a fetch. */
interface Answer {
  /** `null` if the store has nothing there. */
  bytes: Uint8Array | null;
  /** How long the server took to begin. `null` if the browser had kept the answer. */
  waited: number | null;
}

/** Fetches something of the store. Resolves to what went wrong if it did, and to `null` if nobody wants
 * it any more. The controller is of no use afterwards. */
const bring = async (
  open: OpenFile,
  what: Pick<Extract<ReaderEvent, { kind: "fetch" }>, "path" | "range" | "limit" | "isFresh">,
  controller: AbortController,
  onPart?: (size: number, length?: number) => void,
): Promise<Answer | Failure | null> => {
  const { signal } = controller;
  let response: Response | null = null;
  try {
    const headers = what.range ? { ...open.headers, Range: what.range } : open.headers;
    const address = new URL(what.path, open.store);
    // Chromium lets one request at a time use the cache entry of an address. So each part of an
    // object has an address of its own, or they would arrive one after the other.
    if (what.range) address.search = what.range;
    const ask = (cache: RequestCache) =>
      request(address, { headers, credentials: "include", cache, signal });
    let answered = await ask(what.isFresh ? "reload" : "default");
    // The browser may have kept a page from a time when something else answered for the server.
    if (answered.response.ok && isPage(answered.response)) answered = await ask("reload");
    response = answered.response;
    const isData = response.status === (what.range ? 206 : 200) && !isPage(response);
    const isAbsent =
      response.status === 404 && response.headers.get("X-Ultra-Lens") === "absent";
    const bytes = isData || isAbsent ? await readAtMost(response, what.limit, onPart) : null;
    if (signal.aborted) return null;
    // An answer that is too long is as good as a damaged one.
    if (!bytes) return failureOf(response);
    // A refusal may come from something nearer than the server.
    return { bytes: isData ? bytes : null, waited: waitedFor(address, answered.seen) };
  } catch (error) {
    if (signal.aborted) return null;
    // `fetch` fails like this if nobody answers. An answer that breaks off, and a server that
    // says nothing more, are problems of the server: they end after a few tries.
    return !response && error instanceof TypeError ? "offline" : "server";
  } finally {
    // Gives the connection back if some of the answer was not read.
    controller.abort();
  }
};

const load = async (open: OpenFile, event: Extract<ReaderEvent, { kind: "fetch" }>) => {
  const { reader, fetches } = open;
  const controller = new AbortController();
  fetches.set(event.id, controller);
  const since = performance.now();
  const onPart = (size: number, length?: number) => {
    if (controller.signal.aborted) return;
    guard(() => {
      if (reader.arriving(event.id, size, length)) work();
    });
  };
  const answer = await bring(open, event, controller, onPart);
  if (answer === null) return;
  fetches.delete(event.id);
  guard(() => {
    if (typeof answer === "string") {
      reader.failed(event.id, JSON.stringify(answer));
      return;
    }
    const { bytes, waited } = answer;
    if (waited !== null) {
      open.news.sent += bytes ? event.samples : 0;
      open.news.waited = Math.min(waited, open.news.waited ?? Infinity);
    }
    if (!bytes) {
      reader.absent(event.id);
      return;
    }
    if (waited !== null) reader.took(event.id, performance.now() - since, waited);
    reader.fetched(event.id, bytes);
  });
  work();
};

const close = () => {
  if (!file) return;
  for (const controller of file.fetches.values()) controller.abort();
  file.film?.close();
  file.reader.free();
  file = null;
};

/** Goes on with what was asked about a file before this worker had heard of it. */
const catchUp = (number: number) => {
  latest = number;
  const waiting = early.filter((request) => request.file <= latest);
  early = early.filter((request) => request.file > latest);
  waiting.forEach(read);
};

type OpenCommand = Extract<DataCommand, { kind: "open" }>;

/** What this file looks at in a document. */
type StoredDocument = FilmDocument & { store: string };

const opened = (
  { file: number, document: { text, url, headers } }: OpenCommand,
  { store }: StoredDocument,
  { cacheMib, fetches }: Pick<OpenCommand, "cacheMib" | "fetches">,
): OpenFile => ({
  number,
  reader: new LensReader(text, cacheMib, fetches),
  film: null,
  store: new URL(store, url),
  headers,
  fetches: new Map(),
  jobs: new Set(),
  news: { sent: 0 },
});

const show = (next: OpenFile, isShared: boolean) => {
  file = next;
  const { number, reader } = next;
  post({ kind: "opened", file: number, opened: JSON.parse(reader.opened()) as Opened, isShared });
};

/** Opens a video. That needs another module, and a try whether this browser decodes it. */
const openVideo = async (command: OpenCommand, document: StoredDocument, signal: AbortSignal) => {
  if (!command.alone) return;
  // What is made of it is kept twice: as it came out of the decoder, and as chunks.
  const cacheMib = Math.floor(command.alone.cacheMib / 2);
  const next = opened(command, document, { ...command.alone, cacheMib });
  const host: FilmHost = {
    bring: async (what, controller) => {
      const answer = await bring(next, what, controller);
      return answer === null || typeof answer === "string" ? answer : (answer.bytes ?? "damaged");
    },
    chunk: (id, bytes, samples) => {
      // To the renderer the decoder is the line: so much of it comes in this time.
      next.news.sent += samples;
      next.reader.fetched(id, bytes);
    },
    failed: (id, failure) => next.reader.failed(id, JSON.stringify(failure)),
    wake: work,
    alive: () => {
      const now = performance.now();
      if (now - saidAlive < ALIVE_MS) return;
      saidAlive = now;
      answer({ kind: "alive" });
    },
    guard,
  };
  try {
    next.film = await openFilm(document, cacheMib, host, signal);
    file = next;
    await unless(signal, next.film.begin());
    show(next, false);
  } catch (error) {
    if (file === next) close();
    else next.reader.free();
    throw error;
  }
};

const open = async (command: OpenCommand, signal: AbortSignal) => {
  close();
  try {
    const document = JSON.parse(command.document.text) as StoredDocument;
    if (!document.ultra?.video) {
      show(opened(command, document, command), true);
    } else {
      await openVideo(command, document, signal);
    }
  } catch (error) {
    if (signal.aborted) return;
    if (error instanceof WebAssembly.RuntimeError) throw error;
    post({ kind: "refused", file: command.file, message: messageOf(error) });
  }
  catchUp(command.file);
};

const read = (command: ReadCommand) => {
  if (file?.number === command.file) {
    file.jobs.add(command.job);
    file.reader.read(command.job, command.rank, command.request);
    work();
  } else if (command.file > latest) {
    early.push(command);
  } else {
    answer({ kind: "failed", job: command.job, failure: "damaged" });
  }
};

const cancel = (job: number) => {
  early = early.filter((request) => request.job !== job);
  file?.jobs.delete(job);
  file?.reader.cancel(job);
  work();
};

const connect = (next: MessagePort) => {
  port?.close();
  port = next;
  hear<BlockCommand>(port, (command) =>
    guard(() => (command.kind === "read" ? read(command) : cancel(command.job))),
  );
  // Nobody waits any more for what the previous renderer has asked for.
  early = [];
  [...(file?.jobs ?? [])].filter((job) => job < MAIN_THREAD_JOBS).forEach(cancel);
};

const handle = (command: DataCommand, signal: AbortSignal): Promise<void> | void => {
  switch (command.kind) {
    case "connect":
      connect(command.port);
      return;
    case "open":
      return open(command, signal);
    case "close":
      close();
      post({ kind: "closed", memory: memory.buffer.byteLength + filmMemory() });
      return;
    case "init":
      return;
  }
  if (!file) {
    post({ kind: "failed", id: command.id, failure: "damaged", message: "no file is open" });
    return;
  }
  const job = MAIN_THREAD_JOBS + command.id;
  switch (command.kind) {
    case "probe": {
      const { time, index, across, channels } = command;
      file.reader.probe(job, time, Uint32Array.from(index), across, Uint32Array.from(channels));
      break;
    }
    case "measure": {
      const { channel, bins, range } = command;
      file.reader.measure(job, channel, bins, range?.low, range?.high);
      break;
    }
    case "contrast":
      file.reader.contrast(job, command.channel, command.isGlance);
      break;
    case "contrastInSight": {
      const { channel, sight, isGlance } = command;
      const ends = Uint32Array.from([...sight.from, ...sight.to]);
      file.reader.contrastInSight(job, channel, sight.time, sight.level, ends, isGlance);
      break;
    }
    case "otsu":
      file.reader.otsu(job, command.time, command.channel);
      break;
    case "cancel":
      file.reader.cancel(job);
      break;
  }
  work();
};

/** Is aborted when the main thread wants another file, or none. */
let interest = new AbortController();
// Commands wait for the module, however late it comes, and are then carried out in their order. A video
// takes a while to open, and what is asked about it waits as well.
let begin!: (module: Promise<unknown>) => void;
let before: Promise<void> = new Promise<unknown>((resolve) => {
  begin = resolve;
}).then(() => undefined);
const receive = (command: DataCommand) => {
  if (command.kind === "init") {
    const module = initModule({ module_or_path: command.module });
    module.then(
      (exports) => {
        memory = exports.memory;
      },
      (error) => stop(messageOf(error)),
    );
    begin(module);
    return;
  }
  if (command.kind === "open" || command.kind === "close") {
    interest.abort();
    interest = new AbortController();
  }
  const { signal } = interest;
  before = before.then(async () => {
    try {
      await handle(command, signal);
    } catch (error) {
      stop(messageOf(error));
    }
  });
  // That the module does not start was said already.
  before.catch(() => undefined);
};
