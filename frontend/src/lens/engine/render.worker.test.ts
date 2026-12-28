import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type {
  BlockEvent,
  GraphicsInterface,
  RenderCommand,
  RenderEvent,
  Report,
  TickMessage,
} from "./protocol";
import { Channel, reportOf } from "./standIns";

/** Stands in for the engine: writes down what it is told and says what the test wants. */
const standIn = () => {
  const calls: unknown[][] = [];
  const note =
    (name: string) =>
    (...values: unknown[]): void => {
      calls.push([name, ...values]);
      if (engine.errors[name]) throw engine.errors[name];
    };
  const engine = {
    calls,
    /** What its methods throw. */
    errors: {} as Record<string, unknown>,
    /** What the next ticks say, and when there was one. */
    ticks: [] as TickMessage[],
    tickedAt: [] as number[],
    /** Whether the GPU has work, and how often somebody asked. */
    isBusy: false,
    polls: 0,
    hasPicture: true,
    /** Pixels that have arrived. */
    picture: undefined as object | undefined,

    describe: () => '{"name":"a GPU"}',
    tick: (isWaitedFor: boolean) => {
      engine.tickedAt.push(performance.now());
      note("tick")(isWaitedFor);
      return JSON.stringify(engine.ticks.shift() ?? {});
    },
    poll: () => {
      engine.polls += 1;
      return engine.isBusy;
    },
    openSource: note("openSource"),
    closeSource: note("closeSource"),
    leaveSource: note("leaveSource"),
    setView: note("setView"),
    setStage: note("setStage"),
    gesture: note("gesture"),
    blockArrived: note("blockArrived"),
    blockFailed: note("blockFailed"),
    alive: note("alive"),
    retry: note("retry"),
    capture: () => {
      note("capture")();
      engine.picture = undefined;
      return engine.hasPicture;
    },
    captured: () => {
      note("captured")();
      return engine.picture;
    },
  };
  return engine;
};

/** Something that happens when the test says so. */
const event = <T,>() => {
  let happen!: (value: T) => void;
  let fail!: (error: Error) => void;
  const promise = new Promise<T>((resolve, reject) => {
    happen = resolve;
    fail = reject;
  });
  promise.catch(() => undefined);
  return { promise, happen, fail };
};

const complete = reportOf("complete");
const loading = reportOf("loading");
const openFile: RenderCommand = { kind: "open", file: 3, info: {} as never, readers: 2 };
const firstView: RenderCommand = { kind: "view", view: {} as never };
const again: RenderCommand = { kind: "retry" };

const pass = (ms: number) => vi.advanceTimersByTimeAsync(ms);
/** Until the next refresh of the screen. */
const frame = () => pass(16);

/** The end of a channel to a data worker. */
const port = () => ({
  onmessage: null as ((message: { data: BlockEvent }) => void) | null,
  postMessage: vi.fn(),
  close: vi.fn(),
});

/** Loads the worker into this thread, with two data workers. */
const start = async (graphics: GraphicsInterface = "webgpu", handheld = false) => {
  vi.resetModules();
  const engine = standIn();
  const bindings = event<void>();
  const gpu = event<void>();
  const instantiate = vi.fn(async () => undefined);
  const open = vi.fn(() => gpu.promise.then(() => engine));
  vi.doMock(`./wasm/render_${graphics}`, async () => {
    await bindings.promise;
    return { default: instantiate, LensRenderer: { open } };
  });
  const posted: RenderEvent[] = [];
  const transferred: Transferable[] = [];
  vi.stubGlobal("postMessage", (event: RenderEvent, options?: StructuredSerializeOptions) => {
    posted.push(event);
    transferred.push(...(options?.transfer ?? []));
  });
  await import("./render.worker");
  // It has said that it is there.
  posted.length = 0;

  const gl = { OUT_OF_MEMORY: 1285, getError: vi.fn(() => 0) };
  const canvas = Object.assign(new EventTarget(), { getContext: () => gl });
  const ports = [port(), port()];
  const say = (command: RenderCommand) => self.onmessage?.({ data: command } as MessageEvent);
  say({
    kind: "init",
    module: {} as WebAssembly.Module,
    graphics,
    canvas: canvas as unknown as OffscreenCanvas,
    ports: ports as unknown as MessagePort[],
    machine: { memoryGb: 8, handheld, workers: 2 },
    retreat: 1,
    mayCompileAhead: false,
  });
  return { engine, bindings, gpu, instantiate, open, posted, transferred, say, canvas, gl, ports };
};

/** A worker with an open GPU and nothing to do. */
const startWithGpu = async (graphics: GraphicsInterface = "webgpu", handheld = false) => {
  const worker = await start(graphics, handheld);
  worker.bindings.happen();
  worker.gpu.happen();
  await vi.waitFor(() => expect(worker.posted).toHaveLength(1));
  await frame();
  worker.posted.length = 0;
  const { engine } = worker;
  /** What the engine says at the next refresh. */
  const tick = async (message: TickMessage) => {
    engine.ticks.push(message);
    worker.say(again);
    await frame();
  };
  return { ...worker, tick };
};

beforeEach(() => {
  vi.useFakeTimers();
  vi.stubGlobal("MessageChannel", Channel);
});
afterEach(() => {
  // Before the clock, because tests have put their own timers in front of those of the clock.
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  vi.useRealTimers();
  self.onmessage = null;
});

describe("the start of the render worker", () => {
  it("loads its part of the program while the module is still on its way", async () => {
    vi.resetModules();
    const bindings = vi.fn(() => ({ default: vi.fn(), LensRenderer: {} }));
    vi.doMock("./wasm/render_webgl", bindings);
    vi.stubGlobal("postMessage", vi.fn());
    await import("./render.worker");
    const prepare: RenderCommand = { kind: "prepare", graphics: "webgl" };
    self.onmessage?.({ data: prepare } as MessageEvent);
    await vi.waitFor(() => expect(bindings).toHaveBeenCalledTimes(1));
  });

  it("lets commands wait for the GPU and then carries them out in their order", async () => {
    const { engine, bindings, gpu, open, posted, say } = await start();
    say({ kind: "stage", stage: {} as never });
    say(openFile);
    bindings.happen();
    await vi.waitFor(() => expect(open).toHaveBeenCalled());
    expect([posted, engine.calls]).toEqual([[], []]);
    gpu.happen();
    await frame();
    expect(posted).toEqual([{ kind: "ready", gpu: { name: "a GPU" } }]);
    expect(engine.calls.map(([name]) => name)).toEqual(["setStage", "openSource", "tick"]);
    expect(open.mock.calls).toEqual([
      [expect.anything(), '{"memoryGb":8,"handheld":false,"workers":2}', 1, false],
    ]);
  });

  it.each([
    ["its script does not arrive", "download", (w) => w.bindings.fail(new Error("offline"))],
    ["nobody answers for its script", "download", () => pass(120_000)],
    [
      "the module does not start",
      "crash",
      (w) => {
        w.instantiate.mockRejectedValue(new Error("no memory"));
        w.bindings.happen();
      },
    ],
    [
      "the GPU is refused",
      "no-gpu",
      (w) => {
        w.gpu.fail(new Error("blocked"));
        w.bindings.happen();
      },
    ],
    [
      "the GPU does not answer",
      "no-gpu",
      async (w) => {
        w.bindings.happen();
        await vi.waitFor(() => expect(w.open).toHaveBeenCalled());
        await pass(29_000);
        expect(w.posted).toEqual([]);
        await pass(1000);
      },
    ],
  ] as [string, string, (worker: Awaited<ReturnType<typeof start>>) => unknown][])(
    "says what is wrong when %s",
    async (_, reason, fail) => {
      const worker = await start();
      worker.say(openFile);
      await fail(worker);
      await vi.waitFor(() => expect(worker.posted).toHaveLength(1));
      expect(worker.posted).toEqual([{ kind: "stopped", reason, message: expect.any(String) }]);
      // What comes later is of no use any more.
      worker.bindings.happen();
      worker.gpu.happen();
      await pass(10_000);
      expect(worker.posted).toHaveLength(1);
      expect(worker.engine.calls).toEqual([]);
    },
  );
});

describe("the render worker", () => {
  it("reports about a file from its first view on, and names it", async () => {
    const { engine, posted, say, tick } = await startWithGpu();
    say(openFile);
    // The engine begins with a view of its own.
    await tick({ report: loading });
    expect(posted).toEqual([]);
    say(firstView);
    await tick({ report: complete });
    say({ kind: "close", keepsPicture: false });
    await tick({ report: loading });
    // The engine forgets one that comes while the next file opens.
    say(firstView);
    say({ ...openFile, file: 4 } as RenderCommand);
    await tick({ report: complete });
    expect(posted).toEqual([{ kind: "report", file: 3, report: complete }]);
    expect(engine.calls.map(([name]) => name)).toContain("closeSource");
  });

  it("empties the canvas after a file, or leaves its picture there", async () => {
    const { engine, say, tick } = await startWithGpu();
    for (const keepsPicture of [true, false]) {
      say(openFile);
      say({ kind: "close", keepsPicture });
      await tick({});
    }
    const told = engine.calls.map(([name]) => String(name)).filter((name) => /Source$/.test(name));
    expect(told).toEqual(["openSource", "leaveSource", "openSource", "closeSource"]);
  });

  it("reports also what the engine has said before the view, or about the last file", async () => {
    const { posted, say, tick } = await startWithGpu();
    say(openFile);
    await tick({ report: complete });
    say(firstView);
    // It does not repeat itself.
    await tick({});
    await tick({});
    say({ ...openFile, file: 4 } as RenderCommand);
    await tick({});
    expect(posted).toHaveLength(1);
    say(firstView);
    await tick({});
    expect(posted).toEqual([
      { kind: "report", file: 3, report: complete },
      { kind: "report", file: 4, report: complete },
    ]);
  });

  it("answers everybody who asks for another picture, also if nothing about it is new", async () => {
    const { posted, say, tick } = await startWithGpu();
    say(openFile);
    say(firstView);
    await tick({ report: complete });
    const others: RenderCommand[] = [
      firstView,
      { kind: "gesture", viewport: 0, gesture: {} as never },
      { kind: "stage", stage: {} as never },
    ];
    for (const other of others) {
      posted.length = 0;
      say(other);
      await frame();
      await tick({});
      expect(posted).toEqual([{ kind: "report", file: 3, report: complete }]);
    }
  });

  it("carries on after a command that was refused, but not after an accident", async () => {
    const { engine, posted, say } = await startWithGpu();
    engine.errors.setView = new Error("not understood");
    engine.ticks.push({ report: loading });
    say(firstView);
    await frame();
    // The engine may have changed all the same.
    expect(posted).toEqual([
      { kind: "fault", message: "not understood" },
      { kind: "report", file: 0, report: loading },
    ]);
    for (const accident of [
      new WebAssembly.RuntimeError("unreachable"),
      new RangeError("Array buffer allocation failed"),
      "recursive use of an object",
    ]) {
      const other = await startWithGpu();
      other.engine.errors.setView = accident;
      other.say(firstView);
      await pass(10_000);
      const message = accident instanceof Error ? accident.message : accident;
      expect(other.posted).toEqual([{ kind: "stopped", reason: "crash", message }]);
    }
    const last = await startWithGpu();
    last.engine.errors.tick = new Error("not even its own errors are expected here");
    last.say(again);
    await frame();
    expect(last.posted).toMatchObject([{ kind: "stopped", reason: "crash" }]);
  });

  it("looks after itself at every refresh of the screen at most", async () => {
    const { engine, say } = await startWithGpu();
    engine.tickedAt.length = 0;
    for (let i = 0; i < 5; i++) say(again);
    await frame();
    expect(engine.tickedAt).toHaveLength(1);
  });

  it("wakes the engine when that has asked for it", async () => {
    const { engine, tick } = await startWithGpu();
    const from = (ms: number) => performance.now() + ms;
    await tick({ wake: from(300) });
    engine.tickedAt.length = 0;
    await pass(270);
    expect(engine.tickedAt).toHaveLength(0);
    // It wants the next refresh, too. A timer would come too late for that.
    engine.ticks.push({ wake: 0 });
    await pass(64);
    expect(engine.tickedAt).toHaveLength(2);
    expect(engine.tickedAt[1] - engine.tickedAt[0]).toBe(16);
    // A later wish takes the place of an earlier one.
    await tick({ wake: from(100) });
    await tick({ wake: from(500) });
    engine.tickedAt.length = 0;
    await pass(400);
    expect(engine.tickedAt).toHaveLength(0);
    await pass(100);
    expect(engine.tickedAt).toHaveLength(1);
  });

  it("wakes the engine every two seconds in any case", async () => {
    const { engine } = await startWithGpu();
    engine.tickedAt.length = 0;
    await pass(20_000);
    expect(engine.tickedAt).toHaveLength(10);
  });

  it("hears the GPU as soon as it is free after a tick", async () => {
    const { engine, tick } = await startWithGpu();
    engine.polls = 0;
    // The message takes a moment of its own, so a browser that lets the worker wait is noticed.
    vi.stubGlobal("requestAnimationFrame", (work: FrameRequestCallback) =>
      setTimeout(() => {
        const later = vi.spyOn(window, "setTimeout");
        work(0);
        expect(engine.polls).toBe(0);
        // It would not come before other work.
        expect(later).not.toHaveBeenCalled();
        later.mockRestore();
      }, 0),
    );
    await tick({});
    expect(engine.polls).toBe(1);
    await pass(1000);
    expect(engine.polls).toBe(1);
  });

  it("asks WebGL2 every millisecond whether work is finished, and not more often", async () => {
    const { engine, say, tick } = await startWithGpu("webgl");
    // Browsers do not let timers start each other faster than this.
    const later = setTimeout;
    let isInTimer = false;
    vi.stubGlobal("setTimeout", (work: () => void, ms: number) => {
      const run = () => {
        isInTimer = true;
        work();
        isInTimer = false;
      };
      return later(run, isInTimer ? Math.max(ms, 4) : ms);
    });
    engine.isBusy = true;
    for (let i = 0; i < 10; i++) {
      say(again);
      await frame();
    }
    // One chain of questions, not one for every tick. By the clock of the test a message takes a
    // millisecond, too.
    engine.polls = 0;
    await pass(100);
    expect(engine.polls).toBeGreaterThan(40);
    expect(engine.polls).toBeLessThan(60);
    engine.isBusy = false;
    await pass(5);
    engine.polls = 0;
    await pass(1000);
    expect(engine.polls).toBe(0);
    await tick({});
    expect(engine.polls).toBe(1);
  });
});

describe("a picture that cannot be right", () => {
  it.each(["lost", "memory", "fault"] as const)(
    "is not called good, and is the end of the worker (%s)",
    async (kind) => {
      const { engine, posted, tick } = await startWithGpu();
      await tick({ report: complete, trouble: { kind, message: "no buffer" } });
      expect(posted).toEqual([{ kind: "stopped", reason: kind, message: "no buffer" }]);
      engine.calls.length = 0;
      await tick({ report: complete });
      await pass(10_000);
      expect(posted).toHaveLength(1);
      expect(engine.calls).toEqual([]);
    },
  );

  it("is noticed when the GPU is gone and nobody touches anything", async () => {
    const { engine, posted } = await startWithGpu();
    engine.ticks.push({ trouble: { kind: "lost", message: "gone" } });
    await pass(2100);
    expect(posted).toEqual([{ kind: "stopped", reason: "lost", message: "gone" }]);

    // With WebGL2 only the canvas knows.
    const webgl = await startWithGpu("webgl");
    webgl.engine.ticks.push({ report: complete });
    webgl.canvas.dispatchEvent(new Event("webglcontextlost"));
    // Not at once: the page may be hidden, and then there is no refresh.
    expect(webgl.posted).toEqual([]);
    await frame();
    expect(webgl.posted).toMatchObject([{ kind: "stopped", reason: "lost" }]);
  });

  it("is noticed when WebGL2 has no memory left", async () => {
    const { gl, posted, say, tick } = await startWithGpu("webgl");
    say(firstView);
    await tick({ report: loading });
    await tick({ report: complete });
    expect(posted).toHaveLength(2);
    // The question costs time, so it is asked for a finished picture only.
    expect(gl.getError).toHaveBeenCalledTimes(1);
    gl.getError.mockReturnValue(gl.OUT_OF_MEMORY);
    await tick({ report: { ...complete } });
    expect(posted[2]).toMatchObject({ kind: "stopped", reason: "memory" });
    expect(posted).toHaveLength(3);

    // WebGPU says it by itself.
    const webgpu = await startWithGpu();
    webgpu.gl.getError.mockReturnValue(gl.OUT_OF_MEMORY);
    webgpu.say(firstView);
    await webgpu.tick({ report: complete });
    expect(webgpu.posted).toMatchObject([{ kind: "report" }]);
  });
});

describe("requests for blocks", () => {
  const samples = { stats: new Float64Array(3), samples: new Uint8Array(1), sent: 64 };

  it("for the same chunk go to the same data worker", async () => {
    const { ports, say, tick } = await startWithGpu();
    say(openFile);
    const start = [7, 8, 7].map((affinity, i) => ({ id: i + 1, affinity, rank: i, request: "r" }));
    await tick({ start });
    await tick({ cancel: [3] });
    const read = { kind: "read", file: 3, request: "r" };
    const heard = ports.map((port) => port.postMessage.mock.calls.map(([command]) => command));
    expect(heard).toEqual([
      [{ ...read, job: 1, rank: 0 }, { ...read, job: 3, rank: 2 }, { kind: "cancel", job: 3 }],
      [{ ...read, job: 2, rank: 1 }],
    ]);
    // Another file has other chunks, and the first of them has the first turn.
    say({ ...openFile, file: 4 } as RenderCommand);
    await tick({ start: [{ id: 4, affinity: 8, rank: 0, request: "r" }] });
    expect(ports[0].postMessage).toHaveBeenLastCalledWith({ ...read, file: 4, job: 4, rank: 0 });
  });

  it("go to one worker if only that reads the file", async () => {
    const { ports, say, tick } = await startWithGpu();
    say({ ...openFile, readers: 1 } as RenderCommand);
    const start = [7, 8, 9].map((affinity, i) => ({ id: i, affinity, rank: 0, request: "r" }));
    await tick({ start });
    expect(ports.map((port) => port.postMessage.mock.calls.length)).toEqual([3, 0]);
  });

  it("may take long, as long as a decoder is at work", async () => {
    const { engine, ports, say } = await startWithGpu();
    say(firstView);
    await frame();
    engine.calls.length = 0;
    ports[0].onmessage?.({ data: { kind: "alive" } });
    await frame();
    // There is nothing new to draw.
    expect(engine.calls).toEqual([["alive"]]);
  });

  it("are answered, and the picture is drawn again", async () => {
    const { engine, ports, posted, say, tick } = await startWithGpu();
    say(firstView);
    const start = [1, 2, 3].map((id) => ({ id, affinity: id, rank: 0, request: "" }));
    await tick({ start });
    await tick({ cancel: [3] });
    engine.calls.length = 0;
    engine.ticks.push({ report: complete });
    ports[0].onmessage?.({ data: { kind: "block", job: 1, ...samples, waited: 40 } });
    // This answer was on its way already.
    ports[0].onmessage?.({ data: { kind: "block", job: 3, ...samples } });
    ports[1].onmessage?.({ data: { kind: "failed", job: 2, failure: "offline" } });
    // Nobody has asked this.
    ports[1].onmessage?.({ data: { kind: "failed", job: 9, failure: "offline" } });
    await frame();
    expect(engine.calls).toEqual([
      ["blockArrived", 1, samples.stats, samples.samples, 64, 40],
      ["blockFailed", 2, '"offline"'],
      ["tick", false],
    ]);
    expect(posted).toHaveLength(1);
  });

  it("have answers that are heard at once in Safari, also after a rest", async () => {
    vi.spyOn(navigator, "userAgent", "get").mockReturnValue("AppleWebKit/605.1.15");
    const repeat = vi.spyOn(self, "setInterval");
    await start();
    // There is no other until the GPU is open. `hear` in `scope.ts` says what this one is for.
    expect(repeat).toHaveBeenCalledTimes(1);
  });
});

describe("a picture to save", () => {
  const pixels = () => ({ width: 2, height: 1, pixels: new Uint8Array(8), free: vi.fn() });
  const ask = (id: number, withinMs = 5000): RenderCommand => ({ kind: "capture", id, withinMs });
  const answersOf = (posted: RenderEvent[]) =>
    posted.flatMap((event) => (event.kind === "captured" ? [event] : []));
  const count = (engine: { calls: unknown[][] }, name: string) =>
    engine.calls.filter(([call]) => call === name).length;

  it("is taken after everything that was said before", async () => {
    const { engine, posted, transferred, say, tick } = await startWithGpu();
    await tick({ report: complete });
    engine.calls.length = 0;
    engine.ticks.push({ report: { ...complete, loading: 1 } as Report });
    say(firstView);
    say(ask(5));
    await frame();
    expect(engine.calls.map(([name]) => name)).toEqual(["setView", "tick", "capture", "captured"]);
    // The pixels take a while to come back from the GPU.
    await frame();
    expect(answersOf(posted)).toEqual([]);
    const picture = pixels();
    engine.picture = picture;
    await frame();
    const { width, height } = picture;
    expect(answersOf(posted)).toEqual([
      {
        kind: "captured",
        id: 5,
        captured: { width, height, pixels: picture.pixels, isUnfinished: false },
      },
    ]);
    expect(transferred).toEqual([picture.pixels.buffer]);
    expect(picture.free).toHaveBeenCalledTimes(1);
    expect(count(engine, "capture")).toBe(1);
  });

  it("is the exact one, if that comes in time", async () => {
    const { engine, posted, say, tick } = await startWithGpu();
    await tick({ report: loading });
    say(ask(5));
    await tick({ report: reportOf("preview", false) });
    await tick({ report: reportOf("complete", false) });
    await pass(4000);
    expect(count(engine, "capture")).toBe(0);
    await tick({ report: reportOf("incomplete") });
    engine.picture = pixels();
    await frame();
    expect(answersOf(posted)).toMatchObject([{ id: 5, captured: { isUnfinished: false } }]);
  });

  it("is hurried until it is taken", async () => {
    const { engine, say, tick } = await startWithGpu();
    await tick({ report: loading });
    engine.calls.length = 0;
    say(ask(5));
    await tick({ report: complete });
    await frame();
    expect(engine.calls).toEqual([
      ["retry"],
      ["tick", true],
      ["capture"],
      ["captured"],
      // Its pixels are on their way.
      ["tick", false],
      ["captured"],
    ]);
  });

  it("is what there is when the time is up, and says so", async () => {
    const { engine, posted, say, tick } = await startWithGpu();
    await tick({ report: loading });
    // Nothing else wakes the worker.
    say(ask(5, 1000));
    await pass(980);
    expect(count(engine, "capture")).toBe(0);
    await pass(60);
    expect(count(engine, "capture")).toBe(1);
    engine.picture = pixels();
    await frame();
    expect(answersOf(posted)).toMatchObject([{ id: 5, captured: { isUnfinished: true } }]);

    say(ask(6, 0));
    await frame();
    engine.picture = pixels();
    await frame();
    expect(answersOf(posted)[1]).toMatchObject({ id: 6, captured: { isUnfinished: true } });
  });

  it("is taken again if it changes on its way", async () => {
    const { engine, posted, say, tick } = await startWithGpu();
    await tick({ report: complete });
    say(ask(5, 300));
    await frame();
    // Pixels from before the change arrive together with the news.
    engine.picture = pixels();
    await tick({ report: loading });
    expect(answersOf(posted)).toEqual([]);
    await tick({ report: complete });
    expect(count(engine, "capture")).toBe(2);
    // After its time there is no other try, but it is not called finished.
    await pass(300);
    engine.picture = pixels();
    await tick({ report: { ...complete, loading: 1 } as Report });
    expect(count(engine, "capture")).toBe(2);
    expect(answersOf(posted)).toMatchObject([{ id: 5, captured: { isUnfinished: true } }]);
  });

  describe("in a page in the background, which has no refreshes,", () => {
    const hide = () => vi.stubGlobal("requestAnimationFrame", () => 1);

    it("is made without them, one after the other", async () => {
      const { engine, tick, posted, say } = await startWithGpu();
      say(openFile);
      say(firstView);
      await tick({ report: loading });
      hide();
      say(ask(5));
      await pass(190);
      expect(answersOf(posted)).toEqual([]);
      engine.ticks.push({ report: complete });
      vi.spyOn(engine, "captured").mockImplementation(pixels);
      await pass(20);
      expect(answersOf(posted)).toMatchObject([{ id: 5, captured: { isUnfinished: false } }]);
      // Now it knows, and does not wait any more.
      say(firstView);
      say(ask(6));
      await pass(5);
      expect(answersOf(posted)).toHaveLength(2);
    });

    it.each([
      ["nobody waits for one", false, null],
      ["a phone takes the GPU away from it", true, ask(5, 60_000)],
    ])("is not made if %s", async (_why, handheld, command) => {
      const { engine, tick, say } = await startWithGpu("webgpu", handheld);
      say(openFile);
      say(firstView);
      await tick({ report: loading });
      hide();
      engine.tickedAt.length = 0;
      say(firstView);
      if (command) say(command);
      await pass(1000);
      expect(engine.tickedAt).toEqual([]);
    });
  });

  it("is refused if there is none", async () => {
    const { engine, posted, say, tick } = await startWithGpu();
    const none = (id: number) => ({ kind: "captured", id, captured: null });
    // Nothing was ever reported.
    say(ask(5));
    await frame();
    expect(posted).toEqual([none(5)]);
    await tick({ report: complete });
    engine.hasPicture = false;
    say(ask(6));
    await frame();
    expect(answersOf(posted)).toEqual([none(5), none(6)]);
    // A second one replaces the first.
    engine.hasPicture = true;
    say(ask(7));
    say(ask(8));
    await frame();
    expect(answersOf(posted)).toEqual([none(5), none(6), none(7)]);
    // Nobody waits for a picture of a file that was closed.
    say({ kind: "close", keepsPicture: false });
    engine.calls.length = 0;
    await tick({ report: { ...complete } });
    expect(count(engine, "capture")).toBe(0);
    expect(answersOf(posted)).toHaveLength(3);
  });

  it("that cannot be read is no end, but a lack of memory is", async () => {
    const { engine, posted, say, tick } = await startWithGpu();
    say(firstView);
    await tick({ report: complete });
    engine.errors.captured = new Error("could not be mapped");
    say(ask(5));
    await frame();
    engine.errors.captured = new RangeError("Array buffer allocation failed");
    say(ask(6));
    await frame();
    expect(posted.slice(1)).toEqual([
      { kind: "captured", id: 5, captured: null },
      { kind: "fault", message: "could not be mapped" },
      { kind: "captured", id: 6, captured: null },
      { kind: "stopped", reason: "crash", message: "Array buffer allocation failed" },
    ]);
  });
});

describe("a data worker in the place of another one", () => {
  it("gets the requests that the one before has not answered, and all that follow", async () => {
    const { engine, ports, say, tick } = await startWithGpu();
    const [before, other] = ports;
    say(openFile);
    const request = (id: number, affinity = 7) => ({ id, affinity, rank: id, request: `${id}` });
    await tick({ start: [request(1), request(2), request(3), request(4), request(5, 8)] });
    await tick({ cancel: [2] });
    const block = { stats: new Float64Array(3), samples: new Uint8Array(1), sent: 64 };
    before.onmessage?.({ data: { kind: "block", job: 1, ...block } });
    const next = port();
    say({ kind: "reader", index: 0, port: next as unknown as MessagePort });
    await tick({ start: [request(6)], cancel: [4] });
    const read = (id: number) => ({ kind: "read", file: 3, job: id, rank: id, request: `${id}` });
    const heard = next.postMessage.mock.calls.map(([command]) => command);
    expect(heard).toEqual([read(3), read(4), read(6), { kind: "cancel", job: 4 }]);
    expect(before.close).toHaveBeenCalled();
    expect(other.close).not.toHaveBeenCalled();
    expect(other.postMessage).toHaveBeenCalledTimes(1);
    engine.calls.length = 0;
    next.onmessage?.({ data: { kind: "block", job: 3, ...block } });
    expect(engine.calls).toEqual([["blockArrived", 3, block.stats, block.samples, 64, undefined]]);
  });
});
