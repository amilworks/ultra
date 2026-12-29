/**
 * Makes the chunks of a video from what the decoder of the browser gives away. What to fetch and what
 * to decode is decided in `engine/crates/lens-video`. This file carries it out.
 */
import { inTime, unless } from "./http";
import { moduleOf } from "./modules";
import type { Failure, ReaderEvent, VideoStep } from "./protocol";
import type { LensVideo } from "./wasm/video";

/** `ultra.video` of a document. `engine/docs/wire.md`, "Videos". */
interface VideoFacts {
  codec: string;
  config?: string;
  width: number;
  height: number;
  turned?: number;
  red: number;
  blue: number;
  full?: boolean;
  index: string;
  parts: string;
  part_bytes: number;
  bytes: number;
}

/** What is read here of a document. */
export interface FilmDocument {
  metadata?: Record<string, string>;
  ultra?: { video?: VideoFacts };
}

/** What a level is made of, as its `zarr.json` says it. */
interface LevelArray {
  shape: number[];
  chunk_grid: { configuration: { chunk_shape: number[] } };
}

export interface FilmHost {
  /** Fetches something of the store, or says why that did not work. `null` if nobody wants it any
   * more. */
  bring(
    what: { path: string; limit: number; isFresh: boolean },
    controller: AbortController,
  ): Promise<Uint8Array | Failure | null>;
  /** A chunk is there. So many of its samples are inside the picture. */
  chunk(id: number, bytes: Uint8Array, samples: number): void;
  failed(id: number, failure: Failure): void;
  /** Something has happened, so that `step` has something to do. */
  wake(): void;
  /** The decoder has done something, whether or not a chunk comes of it. */
  alive(): void;
  /** Runs something that uses the module. A trap in it ends it for good. */
  guard<T>(action: () => T): T | undefined;
}

/** A decoder that has nothing to do and has said nothing for so long waits for more pictures. */
const SILENT_MS = 100;
/** A decoder that has something to do and does nothing for so long does nothing any more. */
const HUNG_MS = 10_000;
/** After a browser has taken a decoder away, it is asked for the next one at once, then after this time,
 * then after twice as long, until the longest one. */
const REST_MS = 250;
const LONGEST_REST_MS = 5000;
const REFUSAL = "this browser does not decode the video";
/** The number of the first picture, which is made to see whether that works. */
const TRIAL = 2 ** 32 - 1;

const CHUNK = /^(.+)\/c\/(\d+)\/0\/0\/(\d+)\/(\d+)$/;

let memory: WebAssembly.Memory | null = null;

/** What the module has taken until now, in bytes. It never gives any back. */
export const filmMemory = (): number => memory?.buffer.byteLength ?? 0;

const levelsOf = ({ metadata = {} }: FilmDocument) => {
  const group = JSON.parse(metadata["zarr.json"]) as {
    attributes: { ome: { multiscales: { datasets: { path: string }[] }[] } };
  };
  const paths = group.attributes.ome.multiscales[0].datasets.map(({ path }) => path);
  const arrays = paths.map((path) => JSON.parse(metadata[`${path}/zarr.json`]) as LevelArray);
  return { paths, arrays };
};

/** A decoder that is not told all of this guesses, and says of its pictures what it has guessed. Only
 * what it says of the range is read here: the other names are not always those of the samples. */
const colorsOf = ({ red, full }: VideoFacts): VideoColorSpaceInit => ({
  fullRange: full ?? false,
  matrix: red === 0.299 ? "smpte170m" : "bt709",
  primaries: "bt709",
  transfer: "bt709",
});

const configOf = (facts: VideoFacts): VideoDecoderConfig => ({
  codec: facts.codec,
  codedWidth: facts.width,
  codedHeight: facts.height,
  colorSpace: colorsOf(facts),
  ...(facts.config && {
    description: Uint8Array.from(atob(facts.config), (char) => char.charCodeAt(0)),
  }),
});

/** A browser may not even know the question. */
const isSupported = (config: VideoDecoderConfig): Promise<boolean> =>
  VideoDecoder.isConfigSupported(config).then(
    ({ supported }) => supported ?? false,
    () => false,
  );

/** Fails if this browser does not decode the video, and if nobody wants it any more. */
export const openFilm = async (
  document: FilmDocument,
  cacheMib: number,
  host: FilmHost,
  signal: AbortSignal,
): Promise<Film> => {
  const facts = document.ultra?.video;
  if (!facts || typeof VideoDecoder === "undefined") throw new Error(REFUSAL);
  const config = configOf(facts);
  const parts = Promise.all([
    moduleOf("video"),
    import("./wasm/video"),
    isSupported(config),
    isSupported({ ...config, hardwareAcceleration: "prefer-software" }),
  ]);
  const [module, bindings, canDecode, hasSoftware] = await unless(signal, parts);
  if (!canDecode && !hasSoftware) throw new Error(REFUSAL);
  memory = (await bindings.default({ module_or_path: module })).memory;
  signal.throwIfAborted();
  const { paths, arrays } = levelsOf(document);
  const sizes = arrays.flatMap(({ shape, chunk_grid }) => {
    const chunk = chunk_grid.configuration.chunk_shape;
    return [shape[4], shape[3], chunk[4], chunk[3]];
  });
  const reader = new bindings.LensVideo(
    facts.width,
    facts.height,
    facts.turned ?? 0,
    facts.red,
    facts.blue,
    facts.full ?? false,
    facts.part_bytes,
    BigInt(facts.bytes),
    Uint32Array.from(sizes),
    arrays[0].shape[0],
    cacheMib,
    hasSoftware,
  );
  return new Film(reader, paths, facts, config, host);
};

export class Film {
  private decoder: VideoDecoder | null = null;
  private isInSoftware = false;
  private readonly fetches = new Map<number | null, AbortController>();
  /** The chunks that are asked for, with how many of their samples are inside the picture. */
  private readonly asked = new Map<number, number>();
  /** Hears of the first picture. */
  private onTrial: ((isDecoded: boolean) => void) | null = null;
  private silence = 0;
  /** How many pictures are on their way out of the decoder. */
  private copies = 0;
  private isFinishing = false;
  /** How often it did nothing any more. */
  private hangs = 0;
  /** How often the browser took one away since the last picture. */
  private losses = 0;
  private rest = 0;
  private isClosed = false;

  constructor(
    private readonly reader: LensVideo,
    private readonly paths: string[],
    private readonly facts: VideoFacts,
    private readonly config: VideoDecoderConfig,
    private readonly host: FilmHost,
  ) {}

  /** Makes the first picture that there is, and fails if the browser does not. Some say that they
   * decode a video, and then do not, or give nobody the samples. If anything else goes wrong, such as
   * the line, that is for whoever asks for a chunk. */
  begin(): Promise<void> {
    return new Promise((resolve, reject) => {
      this.onTrial = (isDecoded) => (isDecoded ? resolve() : reject(new Error(REFUSAL)));
      this.reader.tryOut(TRIAL, this.paths.length - 1);
      this.host.wake();
    });
  }

  /** Makes a chunk. Its answer comes later. */
  read({ id, path, samples, isFresh }: Extract<ReaderEvent, { kind: "fetch" }>): void {
    const [, array = "", ...place] = CHUNK.exec(path) ?? [];
    const level = this.paths.indexOf(array);
    if (level < 0) {
      this.host.failed(id, "damaged");
      return;
    }
    const [time, y, x] = place.map(Number);
    this.asked.set(id, samples);
    this.reader.read(id, level, time, x, y, isFresh);
  }

  /** Nobody wants the chunk any more. */
  cancel(id: number): void {
    if (this.asked.delete(id)) this.reader.cancel(id);
  }

  /** Does the next thing. Returns whether there may be another one. */
  step(): boolean {
    const step = JSON.parse(this.reader.poll(this.decoder?.decodeQueueSize ?? 0)) as VideoStep;
    switch (step.kind) {
      case "idle":
        this.listen();
        return false;
      case "fetch":
        void this.fetch(step);
        break;
      case "abort":
        this.fetches.get(step.part)?.abort();
        this.fetches.delete(step.part);
        break;
      case "start":
        this.start(step.isInSoftware);
        break;
      case "decode":
        this.decode(step);
        break;
      case "finish":
        this.finish();
        break;
      case "chunk":
        this.answer(step.id, this.reader.takeBytes() ?? "damaged");
        break;
      case "failed":
        this.answer(step.id, step.failure);
        break;
    }
    return true;
  }

  close(): void {
    this.isClosed = true;
    clearTimeout(this.silence);
    clearTimeout(this.rest);
    for (const controller of this.fetches.values()) controller.abort();
    this.endDecoder();
    this.reader.free();
  }

  private answer(id: number, chunk: Uint8Array | Failure): void {
    const hasFailed = typeof chunk === "string";
    if (id === TRIAL) {
      this.onTrial?.(chunk !== "damaged");
      this.onTrial = null;
      return;
    }
    const samples = this.asked.get(id) ?? 0;
    this.asked.delete(id);
    if (hasFailed) this.host.failed(id, chunk);
    else this.host.chunk(id, chunk, samples);
  }

  /** Tells the module something, if it is still there. */
  private tell<T>(action: () => T): T | undefined {
    if (this.isClosed) return undefined;
    clearTimeout(this.silence);
    this.silence = 0;
    const answer = this.host.guard(action);
    this.host.wake();
    return answer;
  }

  private async fetch({ part, limit, isFresh }: Extract<VideoStep, { kind: "fetch" }>) {
    const controller = new AbortController();
    this.fetches.set(part, controller);
    const path = part === null ? this.facts.index : `${this.facts.parts}${part}`;
    const answer = await this.host.bring({ path, limit, isFresh }, controller);
    if (answer === null) return;
    this.fetches.delete(part);
    this.tell(() => {
      if (typeof answer === "string") this.reader.failed(part, JSON.stringify(answer));
      else this.reader.arrived(part, answer);
    });
  }

  // --- The decoder ---

  /** Everything that the decoder does may fail at once instead of later. */
  private attempt(action: (decoder: VideoDecoder) => void): void {
    if (!this.decoder) return;
    try {
      action(this.decoder);
    } catch {
      this.endDecoder();
      this.tell(() => this.reader.broke());
    }
  }

  private start(isInSoftware: boolean): void {
    this.isFinishing = false;
    if (!this.decoder || isInSoftware !== this.isInSoftware) {
      this.endDecoder();
      this.decoder = this.newDecoder();
      this.isInSoftware = isInSoftware;
    }
    this.attempt((decoder) => {
      if (decoder.state !== "unconfigured") decoder.reset();
      decoder.configure({
        ...this.config,
        hardwareAcceleration: isInSoftware ? "prefer-software" : "no-preference",
      });
    });
  }

  private newDecoder(): VideoDecoder {
    const decoder = new VideoDecoder({
      output: (frame) => void this.onFrame(frame),
      error: (error) => {
        if (this.decoder !== decoder) return;
        this.decoder = null;
        // A browser takes decoders away from pages in the background, and if there are too many.
        if (error.name === "QuotaExceededError") this.pause();
        else this.tell(() => this.reader.broke());
      },
    });
    decoder.addEventListener("dequeue", () => {
      this.host.alive();
      this.tell(() => undefined);
    });
    return decoder;
  }

  /** Waits until the browser may have a decoder again. */
  private pause(): void {
    const ms = this.losses === 0 ? 0 : REST_MS * 2 ** (this.losses - 1);
    this.losses += 1;
    this.tell(() => this.reader.takenAway());
    clearTimeout(this.rest);
    const goOn = () => this.tell(() => this.reader.rested());
    this.rest = self.setTimeout(goOn, Math.min(ms, LONGEST_REST_MS));
  }

  private endDecoder(): void {
    if (this.decoder && this.decoder.state !== "closed") this.decoder.close();
    this.decoder = null;
  }

  private decode({ stamp, isKey }: Extract<VideoStep, { kind: "decode" }>): void {
    const data = this.reader.takeBytes() ?? new Uint8Array(0);
    const type = isKey ? "key" : "delta";
    this.attempt((decoder) =>
      decoder.decode(new EncodedVideoChunk({ type, timestamp: stamp, data })),
    );
  }

  private finish(): void {
    this.isFinishing = true;
    this.attempt((decoder) => {
      decoder.flush().then(
        () => {
          this.isFinishing = false;
          this.tell(() => this.reader.finished());
        },
        // It has begun anew meanwhile, or has said what is wrong.
        () => undefined,
      );
    });
  }

  private async onFrame(frame: VideoFrame): Promise<void> {
    const { timestamp, visibleRect, format } = frame;
    // Some change the range of the file while they decode.
    const isFull = frame.colorSpace.fullRange ?? undefined;
    const { width = 0, height = 0 } = visibleRect ?? {};
    const isWanted = this.tell(() => this.reader.cameOut(timestamp, width, height));
    if (!isWanted) {
      frame.close();
      return;
    }
    this.losses = 0;
    this.copies += 1;
    let samples = new Uint8Array(0);
    let layout: string | null = null;
    try {
      // Without a format nobody can read it.
      if (format) {
        samples = new Uint8Array(frame.allocationSize());
        await inTime(frame.copyTo(samples), HUNG_MS);
        layout = format;
      }
    } catch {
      // It stays without one.
    }
    // The decoder has few places for pictures.
    frame.close();
    this.copies -= 1;
    this.tell(() => this.reader.copied(timestamp, layout ?? "", samples, isFull));
  }

  /** Says if the decoder is silent although somebody waits. */
  private listen(): void {
    if (this.silence !== 0 || !this.decoder || !this.reader.isAwaited) return;
    // That ends by itself.
    if (this.copies > 0) return;
    const isBusy = this.isFinishing || this.decoder.decodeQueueSize > 0;
    this.silence = self.setTimeout(
      () => {
        this.silence = 0;
        if (isBusy) this.giveUp();
        else this.tell(() => this.reader.stalled());
      },
      isBusy ? HUNG_MS : SILENT_MS,
    );
  }

  /** The decoder does nothing any more. Whoever opens the file waits for a second one, and no longer. */
  private giveUp(): void {
    this.hangs += 1;
    this.endDecoder();
    this.tell(() => this.reader.broke());
    if (this.hangs > 1 && this.onTrial) this.answer(TRIAL, "damaged");
  }
}
