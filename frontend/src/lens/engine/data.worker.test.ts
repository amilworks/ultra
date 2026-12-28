import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { openFilm as OpenFilm } from "./film";
import type {
  BlockCommand,
  DataCommand,
  DataEvent,
  InSight,
  Opened,
  ReaderEvent,
} from "./protocol";
import { Channel, record } from "./standIns";

/** Stands in for the reader: writes down what it is told and says what the test wants. */
const standIn = () => {
  const calls: unknown[][] = [];
  /** What it is told about the line, and whether another fetch may begin because of that. */
  const line: unknown[][] = [];
  const hasRoom = vi.fn(() => false);
  /** What it says next. After that it has nothing to do. */
  const script: (ReaderEvent | Error | (() => ReaderEvent))[] = [];
  const note =
    (name: string) =>
    (...values: unknown[]) => {
      calls.push([name, ...values]);
    };
  const block = { stats: new Float64Array(3), samples: new Uint8Array(4), free: vi.fn() };
  class LensReader {
    constructor(text: string, cacheMib: number, fetches: number) {
      if (text.includes("broken")) throw new Error("no picture");
      if (text.includes("trap")) throw new WebAssembly.RuntimeError("unreachable");
      note("new")(cacheMib, fetches);
    }
    opened = () => JSON.stringify({ name: "a" });
    poll = () => {
      const next = script.shift() ?? { kind: "idle" };
      if (next instanceof Error) throw next;
      return JSON.stringify(typeof next === "function" ? next() : next);
    };
    takeBlock = () => block;
    arriving = (...values: (number | undefined)[]) => {
      line.push(["arriving", ...values]);
      return hasRoom();
    };
    took = (...values: number[]) => line.push(["took", ...values]);
    fetched = (id: number, bytes: Uint8Array) => note("fetched")(id, [...bytes]);
    absent = note("absent");
    failed = note("failed");
    read = note("read");
    probe = note("probe");
    measure = note("measure");
    contrast = note("contrast");
    contrastInSight = note("contrastInSight");
    otsu = note("otsu");
    cancel = note("cancel");
    free = note("free");
  }
  return { calls, line, hasRoom, script, block, LensReader };
};

const document_ = { text: '{"store":"s/"}', url: "https://host/a/lens", headers: { "X-K": "1" } };
const open = (file: number, text = document_.text): DataCommand => ({
  kind: "open",
  file,
  document: { ...document_, text },
  cacheMib: 1,
  fetches: 2,
  alone: null,
});
const init: DataCommand = { kind: "init", module: {} as WebAssembly.Module };
const fetching = vi.fn<typeof fetch>();
/** What the browser has written down about requests. */
const recorded = vi.fn((): unknown[] => []);
const jobOf = (id: number) => 2 ** 31 + id;
const pass = (ms: number) => vi.advanceTimersByTimeAsync(ms);
const settle = () => pass(10);

/** Loads the worker into this thread. */
const start = async () => {
  vi.resetModules();
  const reader = standIn();
  let arrive!: () => void;
  let fail!: (error: Error) => void;
  const memory = new WebAssembly.Memory({ initial: 1 });
  const module = new Promise<{ memory: WebAssembly.Memory }>((resolve, reject) => {
    arrive = () => resolve({ memory });
    fail = reject;
  });
  vi.doMock("./wasm/data", () => ({ default: () => module, LensReader: reader.LensReader }));
  const posted: DataEvent[] = [];
  vi.stubGlobal("postMessage", (event: DataEvent) => posted.push(event));
  await import("./data.worker");
  // It has said that it is there.
  posted.length = 0;
  const say = (command: DataCommand) => self.onmessage?.({ data: command } as MessageEvent);
  return { ...reader, memory, posted, say, arrive, fail };
};

type Worker = Awaited<ReturnType<typeof start>>;

/** A worker that has a file open. */
const startWithFile = async () => {
  const worker = await start();
  worker.say(init);
  worker.arrive();
  worker.say(open(1));
  await settle();
  worker.posted.length = 0;
  worker.calls.length = 0;
  return worker;
};

/** What the reader has heard of the line. */
const told = ({ line }: Worker, what: "arriving" | "took") =>
  line.filter(([name]) => name === what).map(([, ...values]) => values);

/** Lets the reader say something. */
const speak = async ({ script, say, calls }: Worker, ...events: (ReaderEvent | Error)[]) => {
  script.push(...events);
  say({ kind: "cancel", id: 0 });
  await settle();
  // This has only woken it.
  const at = calls.findIndex(([name, job]) => name === "cancel" && job === jobOf(0));
  if (at >= 0) calls.splice(at, 1);
};

const chunk = {
  kind: "fetch",
  id: 5,
  path: "0/c/0",
  limit: 10,
  samples: 64,
  isFresh: false,
} as const;

/** The renderer's end of a port. */
const connect = (worker: Worker) => {
  const port = {
    onmessage: null as ((message: { data: BlockCommand }) => void) | null,
    postMessage: vi.fn(),
    close: vi.fn(),
  };
  worker.say({ kind: "connect", port: port as unknown as MessagePort });
  return { ...port, ask: (command: BlockCommand) => port.onmessage?.({ data: command }) };
};

const read = (file: number, job: number, request = "{}"): BlockCommand => ({
  kind: "read",
  file,
  job,
  rank: job % 3,
  request,
});

beforeEach(() => {
  vi.useFakeTimers();
  fetching.mockReset();
  recorded.mockReset().mockReturnValue([]);
  vi.stubGlobal("fetch", fetching);
  Object.assign(performance, { getEntriesByName: recorded });
  vi.stubGlobal("MessageChannel", Channel);
});
afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  self.onmessage = null;
});

describe("the data worker", () => {
  it("waits for a module that comes later than the file", async () => {
    const { calls, posted, say, arrive } = await start();
    say(open(1));
    say({ kind: "contrast", id: 2, channel: 0, isGlance: false });
    await settle();
    say(init);
    await settle();
    expect(posted).toEqual([]);
    arrive();
    await settle();
    expect(posted).toEqual([
      { kind: "opened", file: 1, opened: { name: "a" } as Opened, isShared: true },
    ]);
    expect(calls).toEqual([
      ["new", 1, 2],
      ["contrast", jobOf(2), 0, false],
    ]);
  });

  it("says that its module does not start", async () => {
    const { posted, say, fail } = await start();
    say(init);
    say(open(1));
    fail(new Error("no memory"));
    await settle();
    expect(posted).toEqual([{ kind: "stopped", message: "no memory" }]);
  });

  it("says when there is no picture in a document", async () => {
    const { posted, say } = await startWithFile();
    say(open(2, '{"store":"broken/"}'));
    say({ kind: "contrast", id: 3, channel: 0, isGlance: false });
    await settle();
    expect(posted).toEqual([
      { kind: "refused", file: 2, message: "no picture" },
      { kind: "failed", id: 3, failure: "damaged", message: "no file is open" },
    ]);
  });

  it("ends when the module does", async () => {
    const worker = await startWithFile();
    await speak(worker, new Error("unreachable"));
    expect(worker.posted).toEqual([{ kind: "stopped", message: "unreachable" }]);
    // Also while it opens a file. That is no word about the file.
    const other = await startWithFile();
    other.say(open(2, '{"store":"trap/"}'));
    await settle();
    expect(other.posted).toEqual([{ kind: "stopped", message: "unreachable" }]);
  });

  it("carries questions and answers", async () => {
    const worker = await startWithFile();
    const { calls, posted, say } = worker;
    say({ kind: "probe", id: 2, time: 9, index: [1, 2, 3], across: 1, channels: [4, 5] });
    say({ kind: "measure", id: 3, channel: 1, bins: 64, range: { low: -5, high: 7 } });
    say({ kind: "measure", id: 4, channel: 1, bins: 64, range: null });
    say({ kind: "contrast", id: 6, channel: 2, isGlance: true });
    const sight = { time: 9, level: 1, from: [1, 2, 3], to: [4, 5, 6] } satisfies InSight;
    say({ kind: "contrastInSight", id: 7, channel: 2, sight, isGlance: true });
    say({ kind: "cancel", id: 6 });
    say({ kind: "otsu", id: 7, time: 9, channel: 2 });
    await settle();
    expect(calls).toEqual([
      ["probe", jobOf(2), 9, Uint32Array.of(1, 2, 3), 1, Uint32Array.of(4, 5)],
      ["measure", jobOf(3), 1, 64, -5, 7],
      ["measure", jobOf(4), 1, 64, undefined, undefined],
      ["contrast", jobOf(6), 2, true],
      ["contrastInSight", jobOf(7), 2, 9, 1, Uint32Array.of(1, 2, 3, 4, 5, 6), true],
      ["cancel", jobOf(6)],
      ["otsu", jobOf(7), 9, 2],
    ]);
    const values = [{ code: "42", physical: 42 }];
    const histogram = { low: -5, high: 7, counts: [1, 2] };
    const contrast = {
      window: { low: 2, high: 90 },
      range: { low: 0, high: 255 },
      isFinal: true,
      middle: null,
      outside: null,
      looksLikeLabels: false,
    };
    const otsu = { code: 1310, samples: 9, planes: [0, 4], isExact: true, isUsual: true };
    await speak(
      worker,
      { kind: "values", job: jobOf(2), values },
      { kind: "histogram", job: jobOf(3), histogram },
      { kind: "contrast", job: jobOf(5), contrast },
      { kind: "otsu", job: jobOf(7), otsu },
      { kind: "failed", job: jobOf(4), failure: "offline", message: "0/c/0" },
    );
    expect(posted).toEqual([
      { kind: "values", id: 2, values },
      { kind: "histogram", id: 3, histogram },
      { kind: "contrast", id: 5, contrast },
      { kind: "otsu", id: 7, otsu },
      { kind: "failed", id: 4, failure: "offline", message: "0/c/0" },
    ]);
  });

  it("looks for messages while it works", async () => {
    const { calls, script, say } = await startWithFile();
    let now = 0;
    vi.spyOn(performance, "now").mockImplementation(() => now);
    const work = (): ReaderEvent => {
      now += 4;
      calls.push(["work"]);
      return { kind: "working" };
    };
    script.push(work, work, work, work);
    say({ kind: "contrast", id: 1, channel: 0, isGlance: false });
    await pass(0);
    say({ kind: "cancel", id: 1 });
    await settle();
    const order = ["contrast", "work", "work", "cancel", "work", "work"];
    expect(calls.map(([name]) => name)).toEqual(order);
  });
});

describe("the objects of a file", () => {
  it("are fetched as the reader wants them", async () => {
    const worker = await startWithFile();
    fetching.mockResolvedValue(new Response(Uint8Array.of(1, 2), { status: 206 }));
    await speak(worker, { ...chunk, range: "bytes=4-5" });
    expect(worker.calls).toEqual([["fetched", 5, [1, 2]]]);
    const [address, options] = fetching.mock.calls[0];
    // Parts with the same address would arrive one after the other.
    expect(String(address)).toBe("https://host/a/s/0/c/0?bytes=4-5");
    expect(options).toMatchObject({
      headers: { "X-K": "1", Range: "bytes=4-5" },
      credentials: "include",
      cache: "default",
    });
    expect(worker.posted).toEqual([]);
    await speak(worker, { ...chunk, isFresh: true });
    expect(fetching.mock.calls[1][1]).toMatchObject({ cache: "reload" });
  });

  it("are used at once", async () => {
    const worker = await startWithFile();
    let respond!: (response: Response) => void;
    fetching.mockReturnValue(new Promise((resolve) => (respond = resolve)));
    await speak(worker, chunk);
    worker.script.push({ kind: "values", job: jobOf(2), values: [] });
    await settle();
    expect(worker.posted).toEqual([]);
    respond(new Response(Uint8Array.of(7)));
    await settle();
    expect(worker.posted).toEqual([{ kind: "values", id: 2, values: [] }]);
  });

  const page = { "Content-Type": "text/html; charset=utf-8" };
  const text = { "Content-Type": "text/plain; charset=utf-8" };
  const json = { "Content-Type": "application/json" };
  it.each([
    ["a whole object instead of a part", 200, {}, "bytes=0-1", "damaged"],
    ["a missing permission", 403, {}, undefined, "not-allowed"],
    ["a file that is not there any more", 404, json, undefined, "not-allowed"],
    ["another presentation", 404, { ...json, "X-Ultra-Lens": "superseded" }, undefined, "changed"],
    // The one before is back, and has other addresses. Whoever opens the file again gets on.
    ["a server of an older version", 404, text, undefined, "changed"],
    ["the end of the session", 401, {}, undefined, "signed-out"],
    ["a server that was too slow", 408, {}, undefined, "server"],
    ["a broken server", 500, {}, undefined, "server"],
    ["nonsense", 418, {}, undefined, "damaged"],
    // Something on the way to the server has answered. The file may be as good as ever.
    ["a page to sign in", 200, page, undefined, "server"],
    ["a page about a wrong request", 400, page, undefined, "server"],
    ["a proxy that finds no server", 502, page, undefined, "offline"],
    ["a proxy that has none at the moment", 503, {}, undefined, "offline"],
    ["a proxy that has waited for the server", 504, {}, undefined, "offline"],
  ])("may be missing: tells the reader about %s", async (_, status, headers, range, failure) => {
    const worker = await startWithFile();
    fetching.mockResolvedValue(new Response("?", { status, headers: { ...headers } }));
    await speak(worker, { ...chunk, range });
    expect(worker.calls).toEqual([["failed", 5, JSON.stringify(failure)]]);
    // The rest of the answer is not waited for.
    expect(fetching.mock.calls[0][1]?.signal?.aborted).toBe(true);
  });

  it("may be a page that the browser has kept since the server was away", async () => {
    const worker = await startWithFile();
    fetching.mockResolvedValueOnce(new Response("?", { headers: page }));
    fetching.mockResolvedValueOnce(new Response(Uint8Array.of(7)));
    await speak(worker, chunk);
    expect(worker.calls).toEqual([["fetched", 5, [7]]]);
    expect(worker.posted).toEqual([]);
    expect(fetching.mock.calls.map(([, options]) => options?.cache)).toEqual(["default", "reload"]);
  });

  it("may never have been written, which is no mistake", async () => {
    const worker = await startWithFile();
    const headers = { "X-Ultra-Lens": "absent" };
    fetching.mockResolvedValue(new Response("?", { status: 404, headers }));
    await speak(worker, chunk);
    expect(worker.calls).toEqual([["absent", 5]]);
    expect(worker.posted).toEqual([]);
  });

  it("may be longer than they can be", async () => {
    const worker = await startWithFile();
    const headers = { "Content-Encoding": "gzip", "Content-Length": "4" };
    fetching.mockResolvedValue(new Response(new Uint8Array(11), { headers }));
    await speak(worker, chunk);
    expect(worker.calls).toEqual([["failed", 5, '"damaged"']]);
  });

  it("may not arrive: nobody there is something else than a server that stops", async () => {
    /** An answer that begins. */
    const begin = (then: (body: ReadableStreamDefaultController) => void) =>
      new Response(
        new ReadableStream({
          start: (body) => {
            body.enqueue(Uint8Array.of(1));
            then(body);
          },
        }),
      );
    const broken = begin((body) => body.error(new TypeError("network error")));
    for (const [answer, ms, failure] of [
      [() => Promise.reject(new TypeError("Failed to fetch")), 0, "offline"],
      [() => Promise.resolve(broken), 0, "server"],
      [() => Promise.resolve(begin(() => undefined)), 30_000, "server"],
      [() => new Promise<Response>(() => undefined), 30_000, "server"],
    ] as const) {
      const worker = await startWithFile();
      fetching.mockImplementationOnce(answer);
      await speak(worker, chunk);
      if (ms) {
        await pass(ms - 1000);
        expect(worker.calls).toEqual([]);
        await pass(1000);
      }
      expect(worker.calls).toEqual([["failed", 5, JSON.stringify(failure)]]);
    }
  });

  it("are waited for as long as the server says that it unpacks the file", async () => {
    const worker = await startWithFile();
    const notYet = () =>
      new Response("?", { status: 503, headers: { "Retry-After": "1", "X-Ultra-Lens": "preparing" } });
    fetching.mockImplementation(async () => notYet());
    await speak(worker, chunk);
    await pass(300_000);
    expect(worker.calls).toEqual([]);
    fetching.mockResolvedValue(new Response(Uint8Array.of(7)));
    await pass(1000);
    expect(worker.calls).toEqual([["fetched", 5, [7]]]);
  });

  it("are asked for again while the server is busy, but not for ever", async () => {
    const worker = await startWithFile();
    const busy = () => new Response("?", { status: 503, headers: { "Retry-After": "2" } });
    fetching.mockResolvedValueOnce(busy());
    fetching.mockResolvedValueOnce(new Response("?", { status: 429 }));
    fetching.mockResolvedValueOnce(new Response(Uint8Array.of(7)));
    await speak(worker, chunk);
    await pass(3000);
    expect(worker.calls).toEqual([["fetched", 5, [7]]]);
    expect(worker.posted).toEqual([]);

    worker.calls.length = 0;
    fetching.mockClear();
    fetching.mockImplementation(async () => busy());
    await speak(worker, chunk);
    await pass(60_000);
    expect(worker.calls).toEqual([["failed", 5, '"server"']]);
    // One every two seconds, for twenty seconds.
    expect(fetching).toHaveBeenCalledTimes(11);
  });

  it("are given up when nobody waits for them", async () => {
    const worker = await startWithFile();
    fetching.mockImplementation(
      (_, options) =>
        new Promise((_resolve, reject) => {
          options?.signal?.addEventListener("abort", () => reject(new Error("aborted")));
        }),
    );
    await speak(worker, chunk);
    expect(fetching).toHaveBeenCalledTimes(1);
    await speak(worker, { kind: "abort", id: 5 });
    expect(fetching.mock.calls[0][1]?.signal?.aborted).toBe(true);
    expect([worker.calls, worker.posted]).toEqual([[], []]);
  });

  it("are of no use once the file is closed", async () => {
    const worker = await startWithFile();
    let respond!: (response: Response) => void;
    fetching.mockReturnValue(new Promise((resolve) => (respond = resolve)));
    await speak(worker, chunk);
    worker.say({ kind: "close" });
    worker.say(open(2));
    await settle();
    expect(fetching.mock.calls[0][1]?.signal?.aborted).toBe(true);
    // It was on its way already.
    respond(new Response(Uint8Array.of(7)));
    await settle();
    expect(worker.calls).toEqual([["free"], ["new", 1, 2]]);
    expect(worker.posted).toMatchObject([{ kind: "closed" }, { kind: "opened", file: 2 }]);
  });
});

describe("the blocks of a file", () => {
  it("go straight to the renderer", async () => {
    const worker = await startWithFile();
    const port = connect(worker);
    await settle();
    port.ask(read(1, 9));
    await speak(
      worker,
      { kind: "block", job: 9 },
      { kind: "failed", job: 10, failure: "server", message: "0/c/0" },
    );
    const { stats, samples, free } = worker.block;
    expect(worker.calls).toEqual([["read", 9, 0, "{}"]]);
    // Handed over, not copied.
    expect(port.postMessage.mock.calls).toEqual([
      [{ kind: "block", job: 9, stats, samples, sent: 0 }, [stats.buffer, samples.buffer]],
      [{ kind: "failed", job: 10, failure: "server" }, []],
    ]);
    expect(free).toHaveBeenCalledTimes(1);
    expect(worker.posted).toEqual([]);
  });

  it("are heard of at once in Safari, also after a rest", async () => {
    vi.spyOn(navigator, "userAgent", "get").mockReturnValue("AppleWebKit/605.1.15");
    const worker = await startWithFile();
    expect(vi.getTimerCount()).toBe(0);
    connect(worker);
    await settle();
    // `hear` in `scope.ts` says what it is for.
    expect(vi.getTimerCount()).toBe(1);
  });

  it("say what was sent for them and how far away the server is", async () => {
    const worker = await startWithFile();
    const port = connect(worker);
    await settle();
    const after = (ms: number, response: () => Response) =>
      fetching.mockImplementationOnce(async () => {
        await new Promise((resolve) => setTimeout(resolve, ms));
        return response();
      });
    const bytes = () => new Response(Uint8Array.of(7));
    // Time that a server asks for does not count.
    after(5, () => new Response(null, { status: 503, headers: { "Retry-After": "1" } }));
    after(80, bytes);
    after(70, bytes);
    await speak(worker, chunk, { ...chunk, id: 6 });
    await pass(2000);
    const block = { kind: "block", job: 9 } as const;
    await speak(worker, block, block);
    const events = port.postMessage.mock.calls.map(([event]) => event);
    // The reader hears the whole time. Whoever has no time is not asked for much at once.
    expect(told(worker, "took")).toEqual([[6, 80, 80], [5, 1075, 70]]);
    // The second one was cut from what was there already.
    expect(events).toMatchObject([{ sent: 128, waited: 70 }, { sent: 0 }]);
    expect(events[1].waited).toBeUndefined();
  });

  it("are counted while they arrive, so that the next one can begin before the end", async () => {
    const worker = await startWithFile();
    let body!: ReadableStreamDefaultController<Uint8Array>;
    const parts = new ReadableStream({ start: (controller) => void (body = controller) });
    const next = { ...chunk, id: 6 };
    fetching.mockResolvedValueOnce(new Response(parts, { headers: { "Content-Length": "9" } }));
    fetching.mockResolvedValueOnce(new Response(Uint8Array.of(7)));
    await speak(worker, chunk);
    worker.script.push(next);
    body.enqueue(Uint8Array.of(1, 2));
    await settle();
    expect(fetching).toHaveBeenCalledTimes(1);
    worker.hasRoom.mockReturnValueOnce(true);
    body.enqueue(Uint8Array.of(3));
    await settle();
    expect(fetching).toHaveBeenCalledTimes(2);
    const arrived = [
      [5, 2, 9],
      [5, 3, 9],
      [6, 1, undefined],
    ];
    expect(told(worker, "arriving")).toEqual(arrived);
    // The reader of a closed file is gone.
    worker.say(open(2));
    body.enqueue(Uint8Array.of(4));
    await settle();
    expect(told(worker, "arriving")).toEqual(arrived);
    expect(worker.posted.map(({ kind }) => kind)).toEqual(["opened"]);
  });

  it("say nothing about the line if the browser had kept the answers", async () => {
    const worker = await startWithFile();
    const port = connect(worker);
    await settle();
    const block = { kind: "block", job: 9 } as const;
    const absent = () =>
      new Response("{}", { status: 404, headers: { "X-Ultra-Lens": "absent" } });
    const keep = (isKept: boolean) =>
      recorded.mockReturnValue([record(isKept ? 0 : 302, 2, 10, 90)]);
    keep(true);
    fetching.mockResolvedValueOnce(new Response(Uint8Array.of(7))).mockResolvedValueOnce(absent());
    await speak(worker, chunk, { ...chunk, id: 6 });
    await speak(worker, block);
    // Whatever is not there tells how far away the server is, but fills no line.
    keep(false);
    fetching.mockResolvedValueOnce(absent());
    await speak(worker, { ...chunk, id: 7 });
    await speak(worker, block);
    // A proxy may be next door, and no server behind it.
    fetching.mockResolvedValueOnce(new Response(null, { status: 502 }));
    await speak(worker, { ...chunk, id: 8 });
    await speak(worker, block);
    const events = port.postMessage.mock.calls.map(([event]) => event);
    expect(events).toMatchObject([{ sent: 0 }, { sent: 0, waited: 80 }, { sent: 0 }]);
    expect([events[0].waited, events[2].waited]).toEqual([undefined, undefined]);
    expect(recorded).toHaveBeenCalledWith("https://host/a/s/0/c/0", "resource");
    expect(told(worker, "took")).toEqual([]);
    expect(worker.calls.map(([name, id]) => [name, id])).toEqual([
      ["fetched", 5],
      ["absent", 6],
      ["absent", 7],
      ["failed", 8],
    ]);
  });

  it("can be asked for before this worker has heard of the file", async () => {
    const worker = await startWithFile();
    const port = connect(worker);
    await settle();
    port.ask(read(2, 1));
    port.ask(read(3, 2));
    port.ask(read(3, 4));
    port.ask({ kind: "cancel", job: 4 });
    worker.calls.length = 0;
    worker.say(open(2));
    await settle();
    expect(worker.calls).toEqual([["free"], ["new", 1, 2], ["read", 1, 1, "{}"]]);
    worker.calls.length = 0;
    worker.say(open(3));
    await settle();
    expect(worker.calls).toEqual([["free"], ["new", 1, 2], ["read", 2, 2, "{}"]]);
    // Nobody can answer for an earlier one.
    port.ask(read(2, 6));
    expect(port.postMessage.mock.calls).toEqual([
      [{ kind: "failed", job: 6, failure: "damaged" }, []],
    ]);
  });

  it("are not wanted any more when another renderer asks", async () => {
    const worker = await startWithFile();
    const port = connect(worker);
    await settle();
    port.ask(read(1, 9));
    port.ask(read(2, 10));
    worker.say({ kind: "contrast", id: 3, channel: 0, isGlance: false });
    await settle();
    worker.calls.length = 0;
    connect(worker);
    await settle();
    expect(port.close).toHaveBeenCalled();
    // The questions of the page are none of the renderer's.
    expect(worker.calls).toEqual([["cancel", 9]]);
    worker.say(open(2));
    await settle();
    expect(worker.calls.map(([name]) => name)).toEqual(["cancel", "free", "new"]);
  });
});

describe("the memory of the module", () => {
  it("is told with every file that is closed, as large as it is then", async () => {
    const { calls, memory, posted, say } = await startWithFile();
    memory.grow(3);
    say({ kind: "close" });
    say(open(2));
    await settle();
    memory.grow(1);
    say({ kind: "close" });
    await settle();
    expect(calls.map(([name]) => name)).toEqual(["free", "new", "free"]);
    expect(posted).toMatchObject([
      { kind: "closed", memory: 4 * 65_536 },
      { kind: "opened", file: 2 },
      { kind: "closed", memory: 5 * 65_536 },
    ]);
  });
});

describe("a video", () => {
  const VIDEO = '{"store":"s/","ultra":{"video":{"codec":"made.up"}}}';
  const alone = { cacheMib: 64, fetches: 9 };
  const openVideo = (file: number, isAlone = true) =>
    ({ ...open(file, VIDEO), alone: isAlone ? alone : null }) as DataCommand;

  /** A worker, and a decoder that does what the test says. */
  const startWithFilm = async () => {
    const film = {
      begin: vi.fn(async () => {}),
      read: vi.fn(),
      cancel: vi.fn(),
      step: vi.fn(() => false),
      close: vi.fn(),
    };
    const openFilm = vi.fn<typeof OpenFilm>(async () => film as never);
    vi.doMock("./film", () => ({ openFilm, filmMemory: () => 1000 }));
    const worker = await start();
    worker.say(init);
    worker.arrive();
    return { ...worker, film, openFilm };
  };
  afterEach(() => vi.doUnmock("./film"));

  it("is opened by the worker that reads it alone, and the others say nothing", async () => {
    const worker = await startWithFilm();
    worker.say(openVideo(1, false));
    await settle();
    expect(worker.posted).toEqual([]);
    expect(worker.openFilm).not.toHaveBeenCalled();
    worker.say(openVideo(2));
    await settle();
    expect(worker.posted).toMatchObject([{ kind: "opened", file: 2, isShared: false }]);
    // Half of the memory is for decoded pictures.
    expect(worker.calls).toEqual([["new", 32, 9]]);
    expect(worker.openFilm.mock.calls[0][1]).toBe(32);
    worker.posted.length = 0;
    worker.say({ kind: "close" });
    await settle();
    expect(worker.film.close).toHaveBeenCalledOnce();
    expect(worker.posted).toEqual([{ kind: "closed", memory: 65_536 + 1000 }]);
  });

  it("gets its chunks from the decoder and not from the server", async () => {
    const worker = await startWithFilm();
    const port = connect(worker);
    worker.say(openVideo(1));
    await settle();
    const [, , host] = worker.openFilm.mock.calls[0];
    await speak(worker, chunk, { kind: "abort", id: 4 });
    expect(worker.film.read).toHaveBeenCalledWith(chunk);
    expect(worker.film.cancel).toHaveBeenCalledWith(4);
    expect(fetching).not.toHaveBeenCalled();
    worker.calls.length = 0;
    host.chunk(5, new Uint8Array([1, 2]), 64);
    host.failed(6, "server");
    expect(worker.calls).toEqual([
      ["fetched", 5, [1, 2]],
      ["failed", 6, '"server"'],
    ]);
    // So much has come in since the last block.
    await speak(worker, { kind: "block", job: 7 } as ReaderEvent);
    expect(port.postMessage.mock.calls[0][0]).toMatchObject({ kind: "block", job: 7, sent: 64 });
  });

  it("tells the renderer now and then that the decoder is at work", async () => {
    const worker = await startWithFilm();
    const port = connect(worker);
    worker.say(openVideo(1));
    await settle();
    const [, , host] = worker.openFilm.mock.calls[0];
    const now = vi.spyOn(performance, "now");
    for (const ms of [0, 1000, 4999, 5000, 9000, 10_001]) {
      now.mockReturnValue(1e6 + ms);
      host.alive();
    }
    now.mockRestore();
    const alive = [{ kind: "alive" }, []];
    expect(port.postMessage.mock.calls).toEqual([alive, alive, alive]);
  });

  it("asks the server for its parts, and says what became of them", async () => {
    const worker = await startWithFilm();
    worker.say(openVideo(1));
    await settle();
    const [, , host] = worker.openFilm.mock.calls[0];
    const what = { path: "video/parts/3", limit: 4, isFresh: true };
    const bring = () => host.bring(what, new AbortController());
    fetching.mockResolvedValueOnce(new Response(new Uint8Array([7, 8])));
    expect(await bring()).toEqual(new Uint8Array([7, 8]));
    const [address, { cache, headers } = {}] = fetching.mock.calls[0];
    expect(String(address)).toBe("https://host/a/s/video/parts/3");
    expect([cache, headers]).toEqual(["reload", { "X-K": "1" }]);
    // A video has no empty places.
    const absent = { status: 404, headers: { "X-Ultra-Lens": "absent" } };
    fetching.mockResolvedValueOnce(new Response("", absent));
    expect(await bring()).toBe("damaged");
    fetching.mockRejectedValueOnce(new TypeError("no network"));
    expect(await bring()).toBe("offline");
  });

  it("is refused if the browser does not decode it, and leaves nothing behind", async () => {
    const worker = await startWithFilm();
    worker.openFilm.mockRejectedValueOnce(new Error("no decoder"));
    worker.say(openVideo(1));
    await settle();
    worker.film.begin.mockRejectedValueOnce(new Error("no samples"));
    worker.say(openVideo(2));
    await settle();
    expect(worker.posted).toEqual([
      { kind: "refused", file: 1, message: "no decoder" },
      { kind: "refused", file: 2, message: "no samples" },
    ]);
    expect(worker.calls.map(([name]) => name)).toEqual(["new", "free", "new", "free"]);
    expect(worker.film.close).toHaveBeenCalledOnce();
    // The next file is not harmed.
    worker.say(open(3));
    await settle();
    expect(worker.posted[2]).toMatchObject({ kind: "opened", file: 3, isShared: true });
  });

  it("is given up at once if somebody wants another file while it opens", async () => {
    const worker = await startWithFilm();
    // It never says whether it can be decoded.
    worker.film.begin.mockReturnValueOnce(new Promise(() => {}));
    worker.say(openVideo(1));
    await settle();
    worker.say(open(2));
    await settle();
    expect(worker.posted).toMatchObject([{ kind: "opened", file: 2 }]);
    expect(worker.film.close).toHaveBeenCalledOnce();
    expect(worker.calls.map(([name]) => name)).toEqual(["new", "free", "new"]);
  });
});
