/* tslint:disable */
/* eslint-disable */

/**
 * Makes the chunks of one video.
 */
export class LensVideo {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * What was to be fetched is there.
     */
    arrived(part: number | null | undefined, bytes: Uint8Array | number[]): void;
    /**
     * The decoder has ended with an error.
     */
    broke(): void;
    /**
     * A picture has come out of the decoder. Returns whether to copy it and to call `copied`.
     */
    cameOut(stamp: number, width: number, height: number): boolean;
    /**
     * Gives up a request. There will be no answer.
     */
    cancel(id: number): void;
    /**
     * The samples of a picture, in one of the layouts of WebCodecs. Without a layout that is known here
     * it counts as one that could not be copied. `is_full` is what the decoder says of their range.
     */
    copied(stamp: number, layout: string, samples: Uint8Array | number[], is_full?: boolean | null): void;
    /**
     * A fetch has failed. `failure` is JSON of the type `Failure`.
     *
     * # Errors
     * When the text is not a failure.
     */
    failed(part: number | null | undefined, failure: string): void;
    /**
     * The decoder has given away everything.
     */
    finished(): void;
    /**
     * Takes what `ultra.video` says (`docs/wire.md`). `levels` has four numbers for each level: its
     * width and height, and those of a chunk. `memory_mib` is for decoded pictures, and
     * `has_software` says whether there is a decoder that does without the hardware.
     *
     * # Errors
     * When the numbers contradict each other.
     */
    constructor(width: number, height: number, turned: number, red: number, blue: number, is_full: boolean, part_bytes: number, bytes: bigint, levels: Uint32Array | number[], times: number, memory_mib: number, has_software: boolean);
    /**
     * Says what to do next, as JSON of the type `StepMessage`. `queue` is how many pictures wait for
     * the decoder.
     *
     * # Errors
     * Never in practice.
     */
    poll(queue: number): string;
    /**
     * Asks for a chunk of a level at a time point, `x` and `y` counted in chunks. If what came last was
     * no good, `is_fresh` makes the reader fetch the file again.
     */
    read(id: number, level: number, time: number, x: number, y: number, is_fresh: boolean): void;
    /**
     * The browser may have a decoder again.
     */
    rested(): void;
    /**
     * The decoder has had nothing to do and has said nothing for a while.
     */
    stalled(): void;
    /**
     * The bytes of the last `decode` or `chunk`.
     */
    takeBytes(): Uint8Array | undefined;
    /**
     * The browser needs the decoder for something else. None begins until `rested`.
     */
    takenAway(): void;
    /**
     * Asks for the first chunk of a level at the first time point that has a picture.
     */
    tryOut(id: number, level: number): void;
    /**
     * Whether somebody waits for a chunk.
     */
    readonly isAwaited: boolean;
}

/**
 * Tells the console where a panic happened, before it ends the module.
 */
export function start(): void;

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_lensvideo_free: (a: number, b: number) => void;
    readonly lensvideo_arrived: (a: number, b: number, c: number, d: number) => void;
    readonly lensvideo_broke: (a: number) => void;
    readonly lensvideo_cameOut: (a: number, b: number, c: number, d: number) => number;
    readonly lensvideo_cancel: (a: number, b: number) => void;
    readonly lensvideo_copied: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => void;
    readonly lensvideo_failed: (a: number, b: number, c: number, d: number) => [number, number];
    readonly lensvideo_finished: (a: number) => void;
    readonly lensvideo_isAwaited: (a: number) => number;
    readonly lensvideo_new: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: bigint, i: number, j: number, k: number, l: number, m: number) => [number, number, number];
    readonly lensvideo_poll: (a: number, b: number) => [number, number, number, number];
    readonly lensvideo_read: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => void;
    readonly lensvideo_rested: (a: number) => void;
    readonly lensvideo_stalled: (a: number) => void;
    readonly lensvideo_takeBytes: (a: number) => [number, number];
    readonly lensvideo_takenAway: (a: number) => void;
    readonly lensvideo_tryOut: (a: number, b: number, c: number) => void;
    readonly start: () => void;
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __wbindgen_realloc: (a: number, b: number, c: number, d: number) => number;
    readonly __externref_table_dealloc: (a: number) => void;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
