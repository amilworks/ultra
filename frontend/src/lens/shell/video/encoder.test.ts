import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { canEncode, Encoder, mix, type Shape } from "./encoder";

/** What the browser's encoder is asked for and gives back. */
class StandInEncoder {
  static takes: (config: VideoEncoderConfig) => boolean = () => true;
  static isConfigSupported = (config: VideoEncoderConfig) =>
    Promise.resolve({ supported: StandInEncoder.takes(config), config });
  static last: StandInEncoder;

  config: VideoEncoderConfig | null = null;
  state: CodecState = "configured";
  waiting: { timestamp: number; isKey: boolean }[] = [];
  asked: { timestamp: number; isKey: boolean }[] = [];
  description: Uint8Array | undefined = Uint8Array.of(1, 100, 0, 40);
  /** Whether it says when it has taken a picture. */
  isTalking = true;
  private onDequeue: (() => void)[] = [];

  constructor(readonly to: VideoEncoderInit) {
    StandInEncoder.last = this;
  }
  get encodeQueueSize() {
    return this.waiting.length;
  }
  configure(config: VideoEncoderConfig) {
    this.config = config;
  }
  addEventListener(_kind: string, listener: () => void) {
    this.onDequeue.push(listener);
  }
  encode({ timestamp }: { timestamp: number }, { keyFrame }: { keyFrame: boolean }) {
    const one = { timestamp, isKey: keyFrame };
    this.waiting.push(one);
    this.asked.push(one);
  }
  /** Packs the next picture into so many bytes. */
  pack(size = 10) {
    const one = this.waiting.shift();
    if (!one) return;
    const chunk = {
      type: one.isKey ? "key" : "delta",
      timestamp: one.timestamp,
      byteLength: size,
      copyTo: (bytes: Uint8Array) => bytes.fill(7),
    };
    const { codec } = this.config!;
    const { description } = this;
    const metadata = {
      decoderConfig: { codec, description },
    };
    this.to.output(chunk as unknown as EncodedVideoChunk, one.isKey ? metadata : undefined);
    if (this.isTalking) for (const listener of this.onDequeue) listener();
  }
  async flush() {
    while (this.waiting.length > 0) this.pack();
  }
  close() {
    this.state = "closed";
  }
}
class StandInFrame {
  readonly timestamp: number;
  constructor(_data: Uint8Array, { timestamp }: VideoFrameBufferInit) {
    this.timestamp = timestamp;
  }
  close() {}
}

beforeEach(() => {
  StandInEncoder.takes = () => true;
  vi.stubGlobal("VideoEncoder", StandInEncoder);
  vi.stubGlobal("VideoFrame", StandInFrame);
});
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

const picture = (width: number, height: number, color = [0, 0, 0]): ImageData => {
  const data = new Uint8ClampedArray(4 * width * height);
  for (let at = 0; at < data.length; at += 4) data.set([...color, 255], at);
  return { width, height, data } as ImageData;
};
const SMALL: Shape = { width: 64, height: 32, rate: 10 };
const LITTLE = picture(64, 32);

describe("the packing", () => {
  const codecOf = async (width: number, height: number, rate: number) => {
    await Encoder.open({ width, height, rate });
    return StandInEncoder.last.config?.codec;
  };

  it("is the H.264 that every player knows, with a level that it can go by", async () => {
    expect(await codecOf(1280, 720, 30)).toBe("avc1.42e028");
    expect(await codecOf(1920, 1080, 30)).toBe("avc1.42e028");
    expect(await codecOf(1920, 1080, 60)).toBe("avc1.42e02a");
    expect(await codecOf(1544, 1592, 30)).toBe("avc1.42e032");
    expect(await codecOf(4096, 2304, 25)).toBe("avc1.42e033");
    expect(await codecOf(4096, 2304, 30)).toBe("avc1.42e034");
  });

  it("is VP9 where the browser has no H.264", async () => {
    StandInEncoder.takes = ({ codec }) => codec.startsWith("vp09");
    expect(await codecOf(1280, 720, 30)).toBe("vp09.00.51.08");
    expect(await codecOf(4096, 2304, 30)).toBe("vp09.00.60.08");
    expect(await canEncode()).toBe(true);
  });

  it("is none where the browser cannot make videos", async () => {
    StandInEncoder.takes = () => false;
    expect(await canEncode()).toBe(false);
    await expect(Encoder.open(SMALL)).rejects.toThrow("no encoder takes 64 x 32 pixels");
    vi.stubGlobal("VideoEncoder", undefined);
    expect(await canEncode()).toBe(false);
  });

  it("is done by the processor, or by a graphics card where only that has H.264", async () => {
    const configOf = async () => {
      await Encoder.open(SMALL);
      const { codec, hardwareAcceleration } = StandInEncoder.last.config!;
      return `${codec.slice(0, 4)} ${hardwareAcceleration}`;
    };
    expect(await configOf()).toBe("avc1 prefer-software");
    StandInEncoder.takes = ({ codec, hardwareAcceleration }) =>
      codec.startsWith("vp09") || hardwareAcceleration !== "prefer-software";
    expect(await configOf()).toBe("avc1 no-preference");
  });
});

it("mixes brightness and colors as BT.709 says, in the limited range", () => {
  const mixed = (color: number[]) => {
    const bytes = mix(picture(2, 2, color));
    expect(bytes).toHaveLength(6);
    return [bytes[0], bytes[4], bytes[5]];
  };
  expect(mixed([0, 0, 0])).toEqual([16, 128, 128]);
  expect(mixed([255, 255, 255])).toEqual([235, 128, 128]);
  expect(mixed([255, 0, 0])).toEqual([63, 102, 240]);
  expect(mixed([0, 255, 0])).toEqual([173, 42, 26]);
  expect(mixed([0, 0, 255])).toEqual([32, 240, 118]);
});

describe("a video", () => {
  it("has all pictures in their order, and one that stands alone in each second", async () => {
    const encoder = await Encoder.open(SMALL);
    const { last } = StandInEncoder;
    for (let n = 0; n < 25; n += 1) {
      const added = encoder.add(LITTLE);
      last.pack(100 + n);
      await added;
    }
    const video = await encoder.finish();
    expect(last.asked.map(({ timestamp }) => timestamp / 1e5)).toEqual([...Array(25).keys()]);
    expect(last.asked.flatMap(({ isKey }, n) => (isKey ? [n] : []))).toEqual([0, 10, 20]);
    expect(video.type).toBe("video/mp4");
    // 2,800 bytes of pictures after the head.
    const pictures = 25 * 100 + (24 * 25) / 2;
    expect(video.size).toBeGreaterThan(pictures + 500);
    expect(video.size).toBeLessThan(pictures + 1200);
  });

  it("lets only two pictures wait for the encoder", async () => {
    const encoder = await Encoder.open(SMALL);
    const { last } = StandInEncoder;
    await encoder.add(LITTLE);
    await encoder.add(LITTLE);
    let isAdded = false;
    const third = encoder.add(LITTLE).then(() => (isAdded = true));
    await Promise.resolve();
    expect(isAdded).toBe(false);
    last.pack();
    await third;
    // Some do not say when they have taken one.
    last.isTalking = false;
    const fourth = encoder.add(LITTLE);
    last.pack();
    await fourth;
  });

  it("fails if the encoder stops, also while it is waited for", async () => {
    const encoder = await Encoder.open(SMALL);
    await encoder.add(LITTLE);
    await encoder.add(LITTLE);
    const third = encoder.add(LITTLE);
    StandInEncoder.last.to.error(new DOMException("no GPU"));
    await expect(third).rejects.toThrow("no GPU");
    await expect(encoder.add(LITTLE)).rejects.toThrow("no GPU");
    await expect(encoder.finish()).rejects.toThrow("no GPU");
  });

  it("fails if the encoder does nothing any more, and waits for a slow one", async () => {
    vi.useFakeTimers();
    const encoder = await Encoder.open(SMALL);
    const { last } = StandInEncoder;
    for (let n = 0; n < 2; n += 1) await encoder.add(LITTLE);
    const slow = vi.fn();
    void encoder.add(LITTLE).then(slow);
    await vi.advanceTimersByTimeAsync(15_000);
    expect(slow).not.toHaveBeenCalled();
    last.pack();
    await vi.advanceTimersByTimeAsync(0);
    expect(slow).toHaveBeenCalled();

    const failed = expect(encoder.add(LITTLE)).rejects.toThrow("the encoder has stopped");
    await vi.advanceTimersByTimeAsync(30_000);
    await failed;
    last.flush = () => new Promise(() => {});
    const unfinished = expect(encoder.finish()).rejects.toThrow("the encoder has stopped");
    await vi.advanceTimersByTimeAsync(30_000);
    await unfinished;
  });

  it("in H.264 fails if nothing says how to read it, and in VP9 needs nothing", async () => {
    const make = async () => {
      const encoder = await Encoder.open(SMALL);
      await encoder.add(LITTLE);
      return encoder;
    };
    const silent = await make();
    StandInEncoder.last.description = undefined;
    await expect(silent.finish()).rejects.toThrow("nothing says how to read the pictures");
    StandInEncoder.takes = ({ codec }) => codec.startsWith("vp09");
    const text = await (await (await make()).finish()).text();
    expect(text).toContain("vpcC");
    expect(text).not.toContain("avcC");
  });

  it("fails if a picture is missing, or if another encoder goes on", async () => {
    const lossy = await Encoder.open(SMALL);
    await lossy.add(LITTLE);
    StandInEncoder.last.waiting = [];
    await expect(lossy.finish()).rejects.toThrow("a picture is missing");

    const changed = await Encoder.open({ ...SMALL, rate: 1 });
    const { last } = StandInEncoder;
    await changed.add(LITTLE);
    last.pack();
    last.description = Uint8Array.of(1, 100, 12, 40);
    await changed.add(LITTLE);
    last.pack();
    await expect(changed.finish()).rejects.toThrow("another encoder has gone on");
  });
});
