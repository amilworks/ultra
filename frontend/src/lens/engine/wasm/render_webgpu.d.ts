/* tslint:disable */
/* eslint-disable */

/**
 * Pixels that were read back.
 */
export class Capture {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Red, green, blue and 255 for every pixel.
     */
    readonly pixels: Uint8Array;
    /**
     * Rows.
     */
    readonly height: number;
    /**
     * Pixels per row.
     */
    readonly width: number;
}

/**
 * Draws one canvas.
 */
export class LensRenderer {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    /**
     * A decoder is at work, although there is no block yet.
     */
    alive(): void;
    /**
     * Hands over an answer of a data worker. The server has sent chunks with so many samples
     * for it, and has begun after so many milliseconds.
     */
    blockArrived(job: number, stats: Float64Array, samples: Uint8Array, sent: number, after_ms?: number | null): void;
    /**
     * A request has failed. `failure` is JSON of the type `Failure`.
     *
     * # Errors
     * When the text is not a failure.
     */
    blockFailed(job: number, failure: string): void;
    /**
     * Starts to read the canvas back, at its present size. Returns `false` if there is
     * nothing to read.
     */
    capture(): boolean;
    /**
     * The pixels of a capture as red, green, blue, 255, or `undefined` as long as they
     * are on their way. The canvas had `width` pixels per row when it was captured.
     *
     * # Errors
     * When the GPU did not deliver.
     */
    captured(): Capture | undefined;
    /**
     * Forgets the source and empties the viewports.
     */
    closeSource(): void;
    /**
     * The GPU, as JSON of the type `GpuDescription`.
     *
     * # Errors
     * Never in practice.
     */
    describe(): string;
    /**
     * Moves the camera of a viewport. `gesture` is JSON of the type `Gesture`.
     *
     * # Errors
     * When the text is not a gesture.
     */
    gesture(viewport: number, gesture: string): void;
    /**
     * Forgets the source. Its picture stays on the canvas until there is one of the next source,
     * and for a quarter of a second at most.
     */
    leaveSource(): void;
    /**
     * Shows another source, given as JSON of the type `SourceInfo`.
     *
     * # Errors
     * When the description contradicts itself.
     */
    openSource(info: string): void;
    /**
     * Opens the GPU for a canvas. `machine` is JSON of the type `Machine`. `retreat` is
     * how often the GPU was lost before; each time the renderer uses less memory.
     * `may_compile_ahead` says whether programs may be compiled that nobody needs yet.
     *
     * # Errors
     * When there is no GPU for this module.
     */
    static open(canvas: OffscreenCanvas, machine: string, retreat: number, may_compile_ahead: boolean): Promise<LensRenderer>;
    /**
     * Lets the GPU report finished work. Call it as soon as the worker is free after a tick, and
     * then again and again as long as it returns `true`; only `WebGL2` needs that.
     */
    poll(): boolean;
    /**
     * Tries every failed request again.
     */
    retry(): void;
    /**
     * The canvas and its viewports, given as JSON of the type `Stage`.
     *
     * # Errors
     * When the text is not a stage.
     */
    setStage(stage: string): void;
    /**
     * Changes what is shown, given as JSON of the type `View`.
     *
     * # Errors
     * When the text is not a view.
     */
    setView(view: string): void;
    /**
     * Does what is to be done now. Whoever waits for the exact pictures says so, and gets them
     * sooner. Returns JSON of the type `TickMessage`.
     *
     * # Errors
     * Never in practice.
     */
    tick(is_waited_for: boolean): string;
}

/**
 * Tells the console where a panic happened, before it ends the module.
 */
export function start(): void;

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_capture_free: (a: number, b: number) => void;
    readonly __wbg_get_capture_height: (a: number) => number;
    readonly __wbg_get_capture_width: (a: number) => number;
    readonly __wbg_lensrenderer_free: (a: number, b: number) => void;
    readonly capture_pixels: (a: number) => any;
    readonly lensrenderer_alive: (a: number) => void;
    readonly lensrenderer_blockArrived: (a: number, b: number, c: any, d: any, e: number, f: number, g: number) => void;
    readonly lensrenderer_blockFailed: (a: number, b: number, c: number, d: number) => [number, number];
    readonly lensrenderer_capture: (a: number) => number;
    readonly lensrenderer_captured: (a: number) => [number, number, number];
    readonly lensrenderer_closeSource: (a: number) => void;
    readonly lensrenderer_describe: (a: number) => [number, number, number, number];
    readonly lensrenderer_gesture: (a: number, b: number, c: number, d: number) => [number, number];
    readonly lensrenderer_leaveSource: (a: number) => void;
    readonly lensrenderer_open: (a: any, b: number, c: number, d: number, e: number) => any;
    readonly lensrenderer_openSource: (a: number, b: number, c: number) => [number, number];
    readonly lensrenderer_poll: (a: number) => number;
    readonly lensrenderer_retry: (a: number) => void;
    readonly lensrenderer_setStage: (a: number, b: number, c: number) => [number, number];
    readonly lensrenderer_setView: (a: number, b: number, c: number) => [number, number];
    readonly lensrenderer_tick: (a: number, b: number) => [number, number, number, number];
    readonly start: () => void;
    readonly wasm_bindgen_f9f72003fa1068ab___convert__closures_____invoke___js_sys_ca6bb4be3e2849a8___Function_fn_wasm_bindgen_f9f72003fa1068ab___JsValue_____wasm_bindgen_f9f72003fa1068ab___sys__Undefined___js_sys_ca6bb4be3e2849a8___Function_fn_wasm_bindgen_f9f72003fa1068ab___JsValue_____wasm_bindgen_f9f72003fa1068ab___sys__Undefined_______true_: (a: number, b: number, c: any, d: any) => void;
    readonly wasm_bindgen_f9f72003fa1068ab___convert__closures_____invoke___wasm_bindgen_f9f72003fa1068ab___JsValue__core_6a51abefd5362b2___result__Result_____wasm_bindgen_f9f72003fa1068ab___JsError___true_: (a: number, b: number, c: any) => [number, number];
    readonly wasm_bindgen_f9f72003fa1068ab___convert__closures_____invoke___wasm_bindgen_f9f72003fa1068ab___JsValue__core_6a51abefd5362b2___result__Result_wasm_bindgen_f9f72003fa1068ab___JsValue__wasm_bindgen_f9f72003fa1068ab___JsValue___true_: (a: number, b: number, c: any) => [number, number, number];
    readonly wasm_bindgen_f9f72003fa1068ab___convert__closures_____invoke___wasm_bindgen_f9f72003fa1068ab___sys__JsNullable_wgpu_a36dfa464dc8f7a2___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_6a51abefd5362b2___result__Result_____wasm_bindgen_f9f72003fa1068ab___JsError___true_: (a: number, b: number, c: any) => [number, number];
    readonly wasm_bindgen_f9f72003fa1068ab___convert__closures_____invoke___wasm_bindgen_f9f72003fa1068ab___sys__JsNullable_wgpu_a36dfa464dc8f7a2___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_6a51abefd5362b2___result__Result_____wasm_bindgen_f9f72003fa1068ab___JsError___true__26: (a: number, b: number, c: any) => [number, number];
    readonly wasm_bindgen_f9f72003fa1068ab___convert__closures_____invoke___wasm_bindgen_f9f72003fa1068ab___sys__JsNullable_wgpu_a36dfa464dc8f7a2___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_6a51abefd5362b2___result__Result_____wasm_bindgen_f9f72003fa1068ab___JsError___true__27: (a: number, b: number, c: any) => [number, number];
    readonly wasm_bindgen_f9f72003fa1068ab___convert__closures_____invoke___wgpu_a36dfa464dc8f7a2___backend__webgpu__webgpu_sys__gen_GpuDeviceLostInfo__GpuDeviceLostInfo______true_: (a: number, b: number, c: any) => void;
    readonly wasm_bindgen_f9f72003fa1068ab___convert__closures_____invoke___wgpu_a36dfa464dc8f7a2___backend__webgpu__webgpu_sys__gen_GpuDeviceLostInfo__GpuDeviceLostInfo______true__25: (a: number, b: number, c: any) => void;
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __wbindgen_realloc: (a: number, b: number, c: number, d: number) => number;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __wbindgen_exn_store: (a: number) => void;
    readonly __externref_table_alloc: () => number;
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __wbindgen_destroy_closure: (a: number, b: number) => void;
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
