/* tslint:disable */
/* eslint-disable */

/**
 * The bricks of a block, ready to travel to the renderer.
 */
export class BlockMessage {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    /**
     * The samples of the bricks that need any.
     */
    readonly samples: Uint8Array;
    /**
     * Three numbers per brick.
     */
    readonly stats: Float64Array;
}

/**
 * Reads one file.
 */
export class LensReader {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * The store has no such object.
     */
    absent(id: number): void;
    /**
     * So many bytes of an answer are there, of this many if that is known. Returns whether another
     * fetch may begin now.
     */
    arriving(id: number, bytes: number, length?: number | null): boolean;
    /**
     * Gives up a request. There will be no answer.
     */
    cancel(job: number): void;
    /**
     * Asks for a window for what is on screen: samples of level 0 at one time point, drawn from
     * this level. `ends` is the first of them along x, y and z, and the one behind the last. A
     * glance looks at a few places of this level only.
     */
    contrastInSight(job: number, channel: number, time: number, level: number, ends: Uint32Array | number[], is_glance: boolean): void;
    /**
     * Asks for a display window for a channel whose file does not state one. A glance looks at
     * a few places only.
     */
    contrast(job: number, channel: number, is_glance: boolean): void;
    /**
     * A fetch has failed. `failure` is JSON of the type `Failure`.
     *
     * # Errors
     * When the text is not a failure.
     */
    failed(id: number, failure: string): void;
    /**
     * The bytes of an answer are there.
     */
    fetched(id: number, bytes: Uint8Array | number[]): void;
    /**
     * Asks for a histogram of a channel between two physical values, or of all values that
     * are found if one of them is missing.
     */
    measure(job: number, channel: number, bins: number, low?: number | null, high?: number | null): void;
    /**
     * Reads a document (`docs/wire.md`). `cache_mib` is the memory for chunks that may be
     * needed again, `fetches` how many requests may run at the same time.
     *
     * # Errors
     * When the document does not describe a picture this module can read.
     */
    constructor(document: string, cache_mib: number, fetches: number);
    /**
     * What was opened, as JSON of the type `Opened`.
     *
     * # Errors
     * Never in practice.
     */
    opened(): string;
    /**
     * Asks for the threshold that divides the samples of a channel best in two, at one time point.
     */
    otsu(job: number, time: number, channel: number): void;
    /**
     * Works for a moment and says what to do next, as JSON of the type `EventMessage`.
     *
     * # Errors
     * Never in practice.
     */
    poll(): string;
    /**
     * Asks for the exact values of one level-0 sample in these channels, out of what slices across
     * x (0), y (1) or z (2) are cut from. `index` is its place along x, y and z.
     */
    probe(job: number, time: number, index: Uint32Array | number[], across: number, channels: Uint32Array | number[]): void;
    /**
     * Asks for a block. `rank` and `request` come from the renderer.
     *
     * # Errors
     * When the text is not a request.
     */
    read(job: number, rank: number, request: string): void;
    /**
     * The block of the last `block` event. Its buffers can be transferred.
     */
    takeBlock(): BlockMessage | undefined;
    /**
     * Bytes have come over the line. That took so long, and so long until the first of them.
     */
    took(id: number, ms: number, until_begin_ms: number): void;
}

/**
 * Tells the console where a panic happened, before it ends the module.
 */
export function start(): void;

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_blockmessage_free: (a: number, b: number) => void;
    readonly __wbg_lensreader_free: (a: number, b: number) => void;
    readonly blockmessage_samples: (a: number) => any;
    readonly blockmessage_stats: (a: number) => any;
    readonly lensreader_absent: (a: number, b: number) => void;
    readonly lensreader_arriving: (a: number, b: number, c: number, d: number) => number;
    readonly lensreader_cancel: (a: number, b: number) => void;
    readonly lensreader_contrast: (a: number, b: number, c: number, d: number) => void;
    readonly lensreader_contrastInSight: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number) => void;
    readonly lensreader_failed: (a: number, b: number, c: number, d: number) => [number, number];
    readonly lensreader_fetched: (a: number, b: number, c: number, d: number) => void;
    readonly lensreader_measure: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number) => void;
    readonly lensreader_new: (a: number, b: number, c: number, d: number) => [number, number, number];
    readonly lensreader_opened: (a: number) => [number, number, number, number];
    readonly lensreader_otsu: (a: number, b: number, c: number, d: number) => void;
    readonly lensreader_poll: (a: number) => [number, number, number, number];
    readonly lensreader_probe: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number) => void;
    readonly lensreader_read: (a: number, b: number, c: number, d: number, e: number) => [number, number];
    readonly lensreader_takeBlock: (a: number) => number;
    readonly lensreader_took: (a: number, b: number, c: number, d: number) => void;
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
