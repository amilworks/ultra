import { readFileSync } from "node:fs";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { openFilm, type Film, type FilmDocument, type FilmHost } from "./film";
import type { Failure } from "./protocol";

// The real module decides here what to fetch and what to decode.
vi.mock("./modules", () => ({
  moduleOf: async () => new WebAssembly.Module(readFileSync("src/lens/engine/wasm/video_bg.wasm")),
}));

const [WIDTH, HEIGHT, TIMES] = [8, 6, 100];
/** Of a picture in the file, and of a part of the file. Neither fits into the other. */
const [CODED, PART] = [10, 64];
/** Every so many pictures there is one that a decoder can begin with. */
const GROUP = 20;
/** What is left in a picture, and what is right. */
const greyOf = (time: number, column = 0) => 2 * time + column;

/** A picture in the file says which one it is. */
const FILE = Uint8Array.from({ length: TIMES * CODED }, (_, i) => Math.floor(i / CODED));
const indexOf = (times: number, firstKey: number) => {
  const view = new DataView(new ArrayBuffer(16 * times));
  for (let time = 0; time < times; time += 1) {
    view.setBigUint64(16 * time, BigInt(CODED * time), true);
    const isKey = time % GROUP === 0 && time >= firstKey;
    view.setUint32(16 * time + 8, CODED + (isKey ? 2 ** 31 : 0), true);
    view.setInt32(16 * time + 12, time, true);
  }
  return new Uint8Array(view.buffer);
};

/** All levels have two chunks beside each other. */
const arrayOf = (width: number, height: number) =>
  JSON.stringify({
    shape: [TIMES, 3, 1, height, width],
    chunk_grid: { configuration: { chunk_shape: [1, 3, 1, height, width / 2] } },
  });
const datasets = [{ path: "0" }, { path: "mean/1" }];
/** Three colours of half a picture. */
const CHUNK = (3 * WIDTH * HEIGHT) / 2;
const DOCUMENT: FilmDocument = {
  metadata: {
    "zarr.json": JSON.stringify({ attributes: { ome: { multiscales: [{ datasets }] } } }),
    "0/zarr.json": arrayOf(WIDTH, HEIGHT),
    "mean/1/zarr.json": arrayOf(WIDTH / 2, HEIGHT / 2),
  },
  ultra: {
    video: {
      ...{ codec: "made.up", config: btoa("more"), width: WIDTH, height: HEIGHT },
      ...{ red: 0.299, blue: 0.114, full: true },
      ...{ index: "video/index", parts: "video/parts/", part_bytes: PART, bytes: FILE.length },
    },
  },
};

/** What the browser is like in a test. */
const browser = {
  decodes: { hardware: true, software: true },
  /** It keeps so many pictures back until others come. */
  delay: 2,
  format: "I420" as string | null,
  /** What it says of the range of its samples. */
  isFull: null as boolean | null,
  /** Whether the decoder ends with an error at this picture. */
  breaks: (() => null) as (time: number, isInSoftware: boolean) => DOMException | null,
  /** Whether the decoder says nothing more from this picture on. */
  hangs: (() => false) as (time: number, isInSoftware: boolean) => boolean,
  /** Whether it never says that it has given away everything. */
  neverEnds: false,
};
const configured: VideoDecoderConfig[] = [];
/** Decoders that are open, and pictures that nobody has given back. */
const left = { decoders: 0, pictures: 0 };

class StandInDecoder {
  static isConfigSupported = async ({ hardwareAcceleration }: VideoDecoderConfig) => ({
    supported: browser.decodes[hardwareAcceleration ? "software" : "hardware"],
  });
  state = "unconfigured";
  decodeQueueSize = 0;
  private inside: number[] = [];
  private isBegun = false;
  private isInSoftware = false;
  private isHanging = false;
  private run = 0;
  private onDequeue = () => {};

  constructor(private readonly to: VideoDecoderInit) {
    left.decoders += 1;
  }

  addEventListener(_: "dequeue", listener: () => void) {
    this.onDequeue = listener;
  }

  configure(config: VideoDecoderConfig) {
    configured.push(config);
    this.state = "configured";
    this.isInSoftware = config.hardwareAcceleration === "prefer-software";
  }

  reset() {
    [this.inside, this.decodeQueueSize, this.isBegun, this.isHanging] = [[], 0, false, false];
    this.run += 1;
    this.state = "unconfigured";
  }

  decode({ type, timestamp, data }: EncodedVideoChunkInit) {
    const { run } = this;
    expect(this.isBegun || type === "key", "a decoder begins with a key").toBe(true);
    expect([...(data as Uint8Array)]).toEqual(Array(CODED).fill(timestamp));
    this.isBegun = true;
    this.decodeQueueSize += 1;
    queueMicrotask(() => {
      if (run !== this.run || this.state === "closed") return;
      this.isHanging ||= browser.hangs(timestamp, this.isInSoftware);
      if (this.isHanging) return;
      this.decodeQueueSize -= 1;
      const error = browser.breaks(timestamp, this.isInSoftware);
      if (error) {
        this.close();
        this.to.error(error);
        return;
      }
      this.inside.push(timestamp);
      this.give(browser.delay);
      this.onDequeue();
    });
  }

  async flush() {
    const { run } = this;
    if (browser.neverEnds && !this.isInSoftware) return new Promise<void>(() => {});
    await Promise.resolve();
    while (this.decodeQueueSize > 0 && run === this.run) await Promise.resolve();
    if (run !== this.run) throw new DOMException("it began anew", "AbortError");
    this.give(0);
    this.isBegun = false;
  }

  close() {
    if (this.state !== "closed") left.decoders -= 1;
    this.state = "closed";
  }

  private give(kept: number) {
    while (this.inside.length > kept) {
      const time = this.inside.shift()!;
      left.pictures += 1;
      const size = WIDTH * HEIGHT;
      this.to.output({
        timestamp: time,
        visibleRect: { width: WIDTH, height: HEIGHT },
        format: browser.format,
        colorSpace: { fullRange: browser.isFull },
        allocationSize: () => 1.5 * size,
        copyTo: async (samples: Uint8Array) => {
          const columnOf = (at: number) => Math.floor((2 * (at % WIDTH)) / WIDTH);
          samples.fill(128).set(Uint8Array.from({ length: size }, (_, at) => greyOf(time, columnOf(at))));
          return [];
        },
        close: () => (left.pictures -= 1),
      } as unknown as VideoFrame);
    }
  }
}

/** Opens the video with a page around it, which does what the film wants as soon as it can. */
const open = async (fails: (path: string) => Failure | null = () => null, firstKey = 0) => {
  const answers = new Map<number, number[] | Failure>();
  const server = { fails };
  const alive = vi.fn();
  let film: Film | null = null;
  let isAwake = false;
  const end = new AbortController();
  const host: FilmHost = {
    bring: async ({ path }, { signal }) => {
      await Promise.resolve();
      if (signal.aborted) return null;
      const failure = await server.fails(path);
      if (failure) return failure;
      if (path === "video/index") return indexOf(TIMES, firstKey);
      const number = Number(path.replace("video/parts/", ""));
      return FILE.slice(PART * number, PART * (number + 1));
    },
    chunk: (id, bytes) => answers.set(id, [bytes.length, ...new Set(bytes)]),
    failed: (id, failure) => answers.set(id, failure),
    wake: () => {
      if (isAwake) return;
      isAwake = true;
      queueMicrotask(() => {
        isAwake = false;
        while (film?.step());
      });
    },
    alive,
    guard: (action) => action(),
  };
  film = await openFilm(DOCUMENT, 1, host, end.signal);
  const wait = (ms = 0) => vi.advanceTimersByTimeAsync(ms);
  const begun = film.begin();
  // Whether it can be decoded is awaited below, and may be known before.
  begun.catch(() => undefined);
  await wait(300);
  if (browser.neverEnds || browser.hangs(firstKey, false)) await wait(30_000);
  await begun;
  const read = (id: number, path: string) => {
    film?.read({ kind: "fetch", id, path, samples: 1, isFresh: false } as Parameters<Film["read"]>[0]);
    host.wake();
  };
  const close = () => {
    film?.close();
    // The worker forgets it as well.
    film = null;
  };
  return { film, answers, server, alive, read, wait, close };
};

beforeEach(() => {
  vi.useFakeTimers();
  vi.stubGlobal("VideoDecoder", StandInDecoder);
  vi.stubGlobal(
    "EncodedVideoChunk",
    class {
      constructor(init: EncodedVideoChunkInit) {
        Object.assign(this, init);
      }
    },
  );
  browser.decodes = { hardware: true, software: true };
  [browser.delay, browser.format, browser.breaks] = [2, "I420", () => null];
  [browser.hangs, browser.neverEnds, browser.isFull] = [() => false, false, null];
  configured.length = 0;
  [left.decoders, left.pictures] = [0, 0];
});
afterEach(() => {
  // A decoder stands still if nobody gives them back.
  expect(left.pictures).toBe(0);
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe("a film", () => {
  it("makes the chunks of every level from the picture of their time", async () => {
    const { answers, read, wait } = await open();
    [0, 1, 2, 33].forEach((time) => read(time, `0/c/${time}/0/0/0/0`));
    read(100, "0/c/33/0/0/0/1");
    read(101, "mean/1/c/2/0/0/0/1");
    await wait();
    expect([0, 1, 2, 33].map((time) => answers.get(time))).toEqual(
      [0, 1, 2, 33].map((time) => [CHUNK, greyOf(time)]),
    );
    expect(answers.get(100)).toEqual([CHUNK, greyOf(33, 1)]);
    expect(answers.get(101)).toEqual([CHUNK / 4, greyOf(2, 1)]);
  });

  it("tells the decoder what the file says, and gives every picture back to it", async () => {
    const { answers, read, wait, close } = await open();
    Array.from({ length: TIMES }, (_, time) => read(time, `0/c/${time}/0/0/0/0`));
    await wait();
    expect(answers.size).toBe(TIMES);
    // It guesses if one of the four is missing.
    const names = { matrix: "smpte170m", primaries: "bt709", transfer: "bt709" };
    const colorSpace = { ...names, fullRange: true };
    expect(configured[0]).toMatchObject({ codec: "made.up", codedWidth: WIDTH, colorSpace });
    expect(String.fromCharCode(...(configured[0].description as Uint8Array))).toBe("more");
    expect(left).toEqual({ decoders: 1, pictures: 0 });
    close();
    expect(left.decoders).toBe(0);
  });

  it("believes the decoder if that has changed the range of the samples", async () => {
    // The file says that they have the full one.
    for (const [isFull, black, white] of [
      [null, 0, 255],
      [true, 0, 255],
      [false, 16, 235],
    ] as const) {
      browser.isFull = isFull;
      const { answers, read, wait, close } = await open();
      read(1, "0/c/33/0/0/0/0");
      await wait();
      const share = (greyOf(33) - black) / (white - black);
      expect(answers.get(1)).toEqual([CHUNK, Math.round(255 * share)]);
      close();
    }
  });

  it("gets a picture that the decoder keeps back because it waits for more", async () => {
    browser.delay = 30;
    const { answers, read, wait } = await open();
    read(7, "0/c/45/0/0/0/0");
    await wait();
    expect(answers.has(7)).toBe(false);
    await wait(150);
    expect(answers.get(7)?.[1]).toBe(greyOf(45));
  });

  it("goes on without the hardware if that fails", async () => {
    browser.breaks = (time, isInSoftware) =>
      time === 12 && !isInSoftware ? new DOMException("", "EncodingError") : null;
    const { answers, read, wait } = await open();
    read(1, "0/c/13/0/0/0/0");
    await wait();
    expect(answers.get(1)?.[1]).toBe(greyOf(13));
    expect(configured.map(({ hardwareAcceleration }) => hardwareAcceleration)).toEqual([
      "no-preference",
      "prefer-software",
    ]);
  });

  it("begins again with the hardware if the browser has taken the decoder away", async () => {
    let isTaken = false;
    browser.breaks = (time) => {
      if (isTaken || time !== 5) return null;
      isTaken = true;
      return new DOMException("", "QuotaExceededError");
    };
    const { answers, read, wait } = await open();
    read(1, "0/c/8/0/0/0/0");
    await wait();
    expect(answers.get(1)?.[1]).toBe(greyOf(8));
    expect(configured.map(({ hardwareAcceleration }) => hardwareAcceleration)).toEqual([
      "no-preference",
      "no-preference",
    ]);
  });

  it("waits longer each time the browser takes the decoder away, and no more after a picture", async () => {
    const { answers, read, wait } = await open();
    let taken = 0;
    browser.breaks = (time) => {
      if (time !== 45) return null;
      taken += 1;
      return new DOMException("", "QuotaExceededError");
    };
    read(1, "0/c/45/0/0/0/0");
    const counts: number[] = [];
    for (const ms of [0, 250, 500, 1000, 2000, 4000, 5000, 5000]) {
      await wait(ms);
      counts.push(taken);
    }
    // At once, and then after longer and longer pauses.
    expect(counts).toEqual([2, 3, 4, 5, 6, 7, 8, 9]);
    browser.breaks = () => null;
    await wait(5000);
    expect(answers.get(1)?.[1]).toBe(greyOf(45));
    expect(configured.every((config) => config.hardwareAcceleration === "no-preference")).toBe(true);
  });

  it("goes on without the hardware if that says nothing any more", async () => {
    const { answers, read, wait } = await open();
    browser.hangs = (time, isInSoftware) => time === 43 && !isInSoftware;
    read(1, "0/c/45/0/0/0/0");
    await wait(9000);
    expect(answers.has(1)).toBe(false);
    await wait(2000);
    expect(answers.get(1)?.[1]).toBe(greyOf(45));
    expect(configured[configured.length - 1].hardwareAcceleration).toBe("prefer-software");
  });

  it("goes on without the hardware if that keeps the last pictures", async () => {
    const { answers, read, wait } = await open();
    browser.neverEnds = true;
    read(1, "0/c/99/0/0/0/0");
    await wait(9000);
    expect(answers.has(1)).toBe(false);
    await wait(2000);
    expect(answers.get(1)?.[1]).toBe(greyOf(99));
  });

  it("does not take a slow line for a decoder that hangs", async () => {
    const { answers, server, read, wait } = await open();
    let arrive = () => {};
    const late = new Promise<void>((resolve) => (arrive = resolve));
    const { fails } = server;
    server.fails = ((path: string) => (path === "video/parts/7" ? late.then(() => null) : fails(path))) as never;
    read(1, "0/c/45/0/0/0/0");
    await wait(60_000);
    server.fails = fails;
    arrive();
    await wait(200);
    expect(answers.get(1)?.[1]).toBe(greyOf(45));
    expect(configured).toHaveLength(2);
  });

  it("says that the decoder is at work, long before the chunk is there", async () => {
    const { alive, answers, read, close } = await open();
    alive.mockClear();
    read(1, "0/c/59/0/0/0/0");
    while (alive.mock.calls.length < 3) await Promise.resolve();
    expect(answers.has(1)).toBe(false);
    close();
  });

  it("begins with the first picture that there is", async () => {
    const { answers, read, wait } = await open(undefined, 40);
    read(1, "0/c/39/0/0/0/0");
    read(2, "0/c/40/0/0/0/0");
    await wait();
    expect([1, 2].map((id) => answers.get(id))).toEqual(["damaged", [CHUNK, greyOf(40)]]);
  });

  it("says which chunks are lost, and why, and makes them once the server is well", async () => {
    const { answers, server, read, wait } = await open();
    server.fails = (path) => (path === "video/parts/12" ? "server" : null);
    read(1, "0/c/3/0/0/0/0");
    read(2, "0/c/85/0/0/0/0");
    read(3, "other/c/0/0/0/0/0");
    await wait();
    expect([1, 2, 3].map((id) => answers.get(id))).toEqual([
      [CHUNK, greyOf(3)],
      "server",
      "damaged",
    ]);
    server.fails = () => null;
    read(4, "0/c/85/0/0/0/0");
    await wait();
    expect(answers.get(4)?.[1]).toBe(greyOf(85));
  });

  it("says nothing about a chunk that nobody wants any more, nor after its end", async () => {
    const { film, answers, read, wait, close } = await open();
    read(1, "0/c/30/0/0/0/0");
    film.cancel(1);
    read(2, "0/c/31/0/0/0/0");
    await wait();
    expect([...answers.keys()]).toEqual([2]);
    read(3, "0/c/72/0/0/0/0");
    // Somebody closes the file while a picture is copied.
    while (left.pictures === 0) await Promise.resolve();
    close();
    await wait(1000);
    expect([...answers.keys()]).toEqual([2]);
    expect(left).toEqual({ decoders: 0, pictures: 0 });
  });
});

describe("a video is refused", () => {
  const REFUSAL = "this browser does not decode the video";

  it("by a browser that has no decoder, or none for this one", async () => {
    browser.decodes = { hardware: false, software: false };
    await expect(open()).rejects.toThrow(REFUSAL);
    vi.stubGlobal("VideoDecoder", undefined);
    await expect(open()).rejects.toThrow(REFUSAL);
  });

  it("by one that only says so, or gives nobody the samples", async () => {
    browser.breaks = () => new DOMException("", "EncodingError");
    await expect(open()).rejects.toThrow(REFUSAL);
    browser.breaks = () => null;
    browser.format = null;
    await expect(open()).rejects.toThrow(REFUSAL);
  });

  it("by one that says nothing, with or without the hardware", async () => {
    browser.hangs = () => true;
    await expect(open()).rejects.toThrow(REFUSAL);
  });

  it("not because of the line: whoever asks for a chunk hears of that", async () => {
    const { answers, server, read, wait } = await open(() => "offline");
    read(1, "0/c/99/0/0/0/0");
    await wait();
    expect(answers.get(1)).toBe("offline");
    server.fails = () => null;
    read(2, "0/c/99/0/0/0/0");
    await wait();
    expect(answers.get(2)).toEqual([CHUNK, greyOf(99)]);
  });
});
