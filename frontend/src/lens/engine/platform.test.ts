import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { thread } from "./platform";
import { PING, PONG, serve } from "./scope";

vi.mock("./wasm/data_bg.wasm?url", () => ({ default: "data.wasm" }));
vi.mock("./wasm/render_webgl_bg.wasm?url", () => ({ default: "webgl.wasm" }));
vi.mock("./wasm/render_webgpu_bg.wasm?url", () => ({ default: "webgpu.wasm" }));

afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

/** A worker that answers, or one that does not. */
const build = (isAlive: boolean) => {
  const worker = {
    onmessage: null as ((event: { data: unknown }) => void) | null,
    onerror: null as ((event: { message: string }) => void) | null,
    onmessageerror: null as (() => void) | null,
    postMessage: vi.fn((message: unknown) => {
      if (isAlive && message === PING) worker.onmessage?.({ data: PONG });
    }),
    terminate: vi.fn(),
  };
  const onEvent = vi.fn();
  const onStop = vi.fn();
  const connection = thread<string, unknown>(worker as unknown as Worker);
  connection.listen(onEvent, onStop);
  const greet = () => worker.onmessage?.({ data: PONG });
  return { worker, connection, onEvent, onStop, greet };
};

const MINUTE = 60_000;

describe("thread", () => {
  beforeEach(() => vi.useFakeTimers());

  it("does not disturb a worker that answers", () => {
    const { onStop, onEvent, worker } = build(true);
    vi.advanceTimersByTime(10 * MINUTE);
    worker.onmessage?.({ data: { kind: "report" } });
    expect(onStop).not.toHaveBeenCalled();
    // Signs of life are nobody else's business.
    expect(onEvent.mock.calls).toEqual([[{ kind: "report" }]]);
  });

  it("notices once that a worker hangs", () => {
    const { onStop, greet } = build(false);
    greet();
    vi.advanceTimersByTime(20_000);
    expect(onStop).not.toHaveBeenCalled();
    vi.advanceTimersByTime(MINUTE / 2);
    expect(onStop.mock.calls).toEqual([["crash", expect.any(String)]]);
    vi.advanceTimersByTime(10 * MINUTE);
    expect(onStop).toHaveBeenCalledTimes(1);
  });

  it("has more patience with a script that is on its way", () => {
    const { onStop } = build(false);
    vi.advanceTimersByTime(2 * MINUTE);
    expect(onStop).not.toHaveBeenCalled();
    vi.advanceTimersByTime(MINUTE);
    expect(onStop.mock.calls).toEqual([["download", expect.any(String)]]);
  });

  it("does not count while nobody looks: such a page may stand still", () => {
    const { onStop, greet } = build(false);
    greet();
    const isHidden = vi.spyOn(document, "hidden", "get").mockReturnValue(true);
    vi.advanceTimersByTime(10 * MINUTE);
    expect(onStop).not.toHaveBeenCalled();
    isHidden.mockReturnValue(false);
    vi.advanceTimersByTime(MINUTE);
    expect(onStop).toHaveBeenCalledTimes(1);
  });

  it("tells a script that did not arrive from one that failed", () => {
    const missing = build(true);
    // Browsers say nothing about the reason.
    missing.worker.onerror?.({ message: "" });
    expect(missing.onStop.mock.calls).toEqual([["download", "the worker did not start"]]);
    const broken = build(true);
    broken.greet();
    broken.worker.onerror?.({ message: "x is undefined" });
    expect(broken.onStop.mock.calls).toEqual([["crash", "x is undefined"]]);
    const mute = build(true);
    mute.greet();
    mute.worker.onmessageerror?.();
    expect(mute.onStop.mock.calls).toEqual([["crash", "a message could not be read"]]);
  });

  it("hands over what belongs to a message", () => {
    const { connection, worker } = build(true);
    const { port1 } = new MessageChannel();
    connection.post("take this", [port1]);
    connection.post("and nothing");
    expect(worker.postMessage.mock.calls).toEqual([
      ["take this", [port1]],
      ["and nothing", []],
    ]);
  });

  it("ends the worker, and asks nothing after that", () => {
    const { connection, onStop, worker } = build(false);
    connection.terminate();
    expect(worker.terminate).toHaveBeenCalled();
    vi.advanceTimersByTime(10 * MINUTE);
    expect(worker.postMessage).not.toHaveBeenCalled();
    expect(onStop).not.toHaveBeenCalled();
  });
});

describe("serve", () => {
  it("says at once that the script is there, and later that it is alive", () => {
    const said: unknown[] = [];
    vi.stubGlobal("postMessage", (message: unknown) => said.push(message));
    const receive = vi.fn();
    serve(receive);
    expect(said).toEqual([PONG]);
    self.onmessage?.({ data: PING } as MessageEvent);
    expect(said).toEqual([PONG, PONG]);
    self.onmessage?.({ data: { kind: "retry" } } as MessageEvent);
    expect(receive.mock.calls).toEqual([[{ kind: "retry" }]]);
    self.onmessage = null;
  });
});

describe("browserPlatform", () => {
  const media = new Set<string>();

  /** What this machine is, asked anew. */
  const start = async () => {
    vi.resetModules();
    const { browserPlatform } = await import("./platform");
    return browserPlatform();
  };

  beforeEach(() => {
    media.clear();
    vi.stubGlobal("matchMedia", (query: string) => ({ matches: media.has(query) }));
  });

  it.each([
    [1, 1],
    [4, 2],
    [32, 6],
  ])("leaves cores for the page and the renderer (%i: %i data workers)", async (cores, workers) => {
    vi.spyOn(navigator, "hardwareConcurrency", "get").mockReturnValue(cores);
    expect((await start()).machine).toMatchObject({ handheld: false, workers });
  });

  it("knows a phone from a desk with a touch screen", async () => {
    vi.spyOn(navigator, "hardwareConcurrency", "get").mockReturnValue(8);
    media.add("(pointer: coarse)");
    expect((await start()).machine).toMatchObject({ handheld: true, workers: 2 });
    media.add("(hover: hover)");
    expect((await start()).machine).toMatchObject({ handheld: false, workers: 6 });
  });

  it("says when the network is back, until nobody listens", async () => {
    const platform = await start();
    const callback = vi.fn();
    const stop = platform.onOnline(callback);
    window.dispatchEvent(new Event("online"));
    stop();
    window.dispatchEvent(new Event("online"));
    expect(callback).toHaveBeenCalledTimes(1);
  });
});
