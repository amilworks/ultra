/** Packs pictures into a video, with the encoder of the browser. */
import { mp4Head, type Index, type Track } from "./mp4";

/** The longer and the shorter side of the largest picture that most encoders and players take. */
export const LARGEST = { long: 4096, short: 2304 };

/** At most so many bits for each pixel of a picture. One that changes little takes far less. */
const BITS = 0.3;
/** Whoever jumps into the video sees something after a second at most. */
const KEY_EVERY_S = 1;
/** So many pictures may wait for the encoder. Each of them is large. */
const WAITING = 2;
/** An encoder says when it has taken one. Those of older Safaris do not, so it is looked at. */
const LOOK_MS = 50;
/** One that does nothing for so many looks has stopped. These are twenty seconds, and more in a page
 * that nobody sees, because its clocks are slow. */
const LOOKS = 400;
/** What is packed is handed to the browser in parts of this size, which it can put aside. */
const PART_BYTES = 8 * 2 ** 20;

/** Levels of H.264: the blocks of 16 × 16 pixels that a picture and a second may have. A player
 * goes by the level to say whether it can show the video. ITU-T H.264, table A-1. */
const LEVELS = [
  { level: 40, blocks: 8192, blocksPerSecond: 245_760 },
  { level: 42, blocks: 8704, blocksPerSecond: 522_240 },
  { level: 50, blocks: 22_080, blocksPerSecond: 589_824 },
  { level: 51, blocks: 36_864, blocksPerSecond: 983_040 },
  { level: 52, blocks: 36_864, blocksPerSecond: 2_073_600 },
];
const levelFor = (width: number, height: number, rate: number): number => {
  const blocks = Math.ceil(width / 16) * Math.ceil(height / 16);
  const fits = (one: (typeof LEVELS)[number]) =>
    blocks <= one.blocks && blocks * rate <= one.blocksPerSecond;
  return (LEVELS.find(fits) ?? LEVELS[LEVELS.length - 1]).level;
};

/** The same for VP9, by its pixels. No stage is so small that a lower one mattered. */
const levelOfVp9 = (width: number, height: number): number =>
  width * height > 8_912_896 ? 60 : 51;

const COLORS: VideoColorSpaceInit = {
  primaries: "bt709",
  transfer: "iec61966-2-1",
  matrix: "bt709",
  fullRange: false,
};

export interface Shape {
  width: number;
  height: number;
  /** Pictures per second. */
  rate: number;
}

/** What this browser can make of pictures of a size. Nearly every program can play H.264. The
 * browsers without it have VP9, which other browsers can play. `null` if there is neither.
 *
 * Every player knows the baseline of H.264, and its pictures are packed in their order. For the
 * richer profiles Safari's encoder first wants to see more of them than Safari gives it at once,
 * and both wait for ever.
 *
 * The processor packs faster than a stage gives pictures, and as well as a graphics card. It does
 * so in the same way on every machine, and goes on when the GPU process ends. */
const configFor = async ({ width, height, rate }: Shape): Promise<VideoEncoderConfig | null> => {
  if (typeof VideoEncoder === "undefined") return null;
  const common = {
    width,
    height,
    framerate: rate,
    bitrate: Math.round(BITS * width * height * rate),
    latencyMode: "quality" as const,
  };
  const level = levelFor(width, height, rate).toString(16);
  const configs: VideoEncoderConfig[] = [
    { ...common, codec: `avc1.42e0${level}`, avc: { format: "avc" } },
    { ...common, codec: `vp09.00.${levelOfVp9(width, height)}.08` },
  ];
  for (const config of configs) {
    for (const hardwareAcceleration of ["prefer-software", "no-preference"] as const) {
      const wanted = { ...config, hardwareAcceleration };
      if ((await VideoEncoder.isConfigSupported(wanted)).supported) return wanted;
    }
  }
  return null;
};

/** Whether this browser can make videos at all. */
export const canEncode = async (): Promise<boolean> =>
  (await configFor({ width: 1280, height: 720, rate: 30 })) !== null;

/** Mixes red, green and blue to brightness and two colours, as BT.709 says, for half as many
 * colours along both axes. Browsers do it themselves, but do not all say how. */
export const mix = ({ data, width, height }: ImageData): Uint8Array<ArrayBuffer> => {
  const pixels = width * height;
  const out = new Uint8Array(pixels * 1.5);
  const row = 4 * width;
  for (let y = 0; y < height; y += 2) {
    for (let x = 0; x < width; x += 2) {
      const [i, j] = [4 * (y * width + x), y * width + x];
      let [r, g, b] = [0, 0, 0];
      for (let n = 0; n < 4; n += 1) {
        const at = i + (n & 1) * 4 + (n >> 1) * row;
        r += data[at];
        g += data[at + 1];
        b += data[at + 2];
        out[j + (n & 1) + (n >> 1) * width] =
          (11966 * data[at] + 40254 * data[at + 1] + 4064 * data[at + 2] + 1081344) >> 16;
      }
      const k = pixels + (y / 2) * (width / 2) + x / 2;
      out[k] = (-1649 * r - 5547 * g + 7196 * b + 8421376) >> 16;
      out[k + pixels / 4] = (7196 * r - 6536 * g - 660 * b + 8421376) >> 16;
    }
  }
  return out;
};

const bytesOf = (source: AllowSharedBufferSource): Uint8Array =>
  ArrayBuffer.isView(source)
    ? new Uint8Array(source.buffer, source.byteOffset, source.byteLength).slice()
    : new Uint8Array(source).slice();

const isSame = (one: Uint8Array, other: Uint8Array): boolean =>
  one.length === other.length && one.every((byte, place) => byte === other[place]);

/** A video that grows by one picture after the other. All have the same size, which is even. */
export class Encoder {
  private readonly encoder: VideoEncoder;
  private failure: Error | null = null;
  /** Lets whoever waits for the encoder look at it. */
  private wake: () => void = () => {};
  private count = 0;

  private packed: Blob[] = [];
  private last: Uint8Array<ArrayBuffer>[] = [];
  private lastBytes = 0;
  /** What a player of H.264 has to know before the first picture. */
  private description: Uint8Array | null = null;
  private readonly index: Index = { sizes: [], keys: [] };

  private constructor(
    private readonly config: VideoEncoderConfig,
    private readonly shape: Shape,
  ) {
    this.encoder = new VideoEncoder({
      output: (chunk, metadata) => this.take(chunk, metadata),
      error: (error) => this.fail(String(error)),
    });
    this.encoder.addEventListener("dequeue", () => this.wake());
    this.encoder.configure(config);
  }

  static async open(shape: Shape): Promise<Encoder> {
    const config = await configFor(shape);
    if (config) return new Encoder(config, shape);
    throw new Error(`no encoder takes ${shape.width} x ${shape.height} pixels`);
  }

  /** Resolves when there is room for another one. */
  async add(image: ImageData): Promise<void> {
    if (this.failure) throw this.failure;
    const { encoder } = this;
    const { width, height, rate } = this.shape;
    const lasts = 1e6 / rate;
    const frame = new VideoFrame(mix(image), {
      format: "I420",
      codedWidth: width,
      codedHeight: height,
      timestamp: Math.round(this.count * lasts),
      duration: Math.round(lasts),
      colorSpace: COLORS,
    });
    const every = Math.max(1, Math.round(KEY_EVERY_S * rate));
    encoder.encode(frame, { keyFrame: this.count % every === 0 });
    frame.close();
    this.count += 1;
    await this.until(() => encoder.encodeQueueSize <= WAITING);
  }

  /** The whole video. */
  async finish(): Promise<Blob> {
    let isPacked = false;
    this.encoder.flush().then(
      () => {
        isPacked = true;
        this.wake();
      },
      (error) => this.fail(String(error)),
    );
    await this.until(() => isPacked);
    if (this.index.sizes.length !== this.count) throw new Error("a picture is missing");
    const head = mp4Head({ ...this.shape, codec: this.codec }, this.index);
    return new Blob([head, ...this.packed, ...this.last], { type: "video/mp4" });
  }

  close(): void {
    if (this.encoder.state !== "closed") this.encoder.close();
  }

  private get codec(): Track["codec"] {
    const { width, height } = this.shape;
    if (!this.config.codec.startsWith("avc1")) {
      return { kind: "vp09", level: levelOfVp9(width, height) };
    }
    if (!this.description) throw new Error("nothing says how to read the pictures");
    return { kind: "avc1", description: this.description };
  }

  private fail(message: string): void {
    this.failure ??= new Error(message);
    this.wake();
  }

  /** Waits for the encoder. Fails with it, and also if it does nothing any more. */
  private async until(isReached: () => boolean): Promise<void> {
    let [before, looks] = ["", 0];
    for (;;) {
      if (this.failure) throw this.failure;
      if (isReached()) return;
      const now = `${this.encoder.encodeQueueSize} ${this.index.sizes.length}`;
      looks = now === before ? looks + 1 : 0;
      before = now;
      if (looks > LOOKS) throw new Error("the encoder has stopped");
      await new Promise<void>((resolve) => {
        this.wake = resolve;
        window.setTimeout(resolve, LOOK_MS);
      });
    }
  }

  private take(chunk: EncodedVideoChunk, metadata?: EncodedVideoChunkMetadata): void {
    const told = metadata?.decoderConfig?.description;
    if (told) {
      const description = bytesOf(told);
      // Where the encoder on a graphics card stops, Chromium goes on with another one. A player that
      // knows the first cannot read what the other has made.
      if (this.description && !isSame(this.description, description)) {
        this.fail("another encoder has gone on");
      }
      this.description ??= description;
    }
    const { sizes, keys } = this.index;
    if (chunk.type === "key") keys.push(sizes.length);
    sizes.push(chunk.byteLength);
    const bytes = new Uint8Array(chunk.byteLength);
    chunk.copyTo(bytes);
    this.last.push(bytes);
    this.lastBytes += bytes.length;
    if (this.lastBytes < PART_BYTES) return;
    this.packed.push(new Blob(this.last));
    this.last = [];
    this.lastBytes = 0;
  }
}
