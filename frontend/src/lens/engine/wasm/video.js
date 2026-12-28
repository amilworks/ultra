/* @ts-self-types="./video.d.ts" */

/**
 * Makes the chunks of one video.
 */
export class LensVideo {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        LensVideoFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_lensvideo_free(ptr, 0);
    }
    /**
     * What was to be fetched is there.
     * @param {number | null | undefined} part
     * @param {Uint8Array | number[]} bytes
     */
    arrived(part, bytes) {
        const val2 = +(isLikeNone(part) ? Number.MAX_SAFE_INTEGER : (part) >>> 0);
        const ptr0 = passArray8ToWasm0(bytes, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        wasm.lensvideo_arrived(this.__wbg_ptr, val2, ptr0, len0);
    }
    /**
     * The decoder has ended with an error.
     */
    broke() {
        wasm.lensvideo_broke(this.__wbg_ptr);
    }
    /**
     * A picture has come out of the decoder. Returns whether to copy it and to call `copied`.
     * @param {number} stamp
     * @param {number} width
     * @param {number} height
     * @returns {boolean}
     */
    cameOut(stamp, width, height) {
        const ret = wasm.lensvideo_cameOut(this.__wbg_ptr, stamp, width, height);
        return ret !== 0;
    }
    /**
     * Gives up a request. There will be no answer.
     * @param {number} id
     */
    cancel(id) {
        wasm.lensvideo_cancel(this.__wbg_ptr, id);
    }
    /**
     * The samples of a picture, in one of the layouts of WebCodecs. Without a layout that is known here
     * it counts as one that could not be copied. `is_full` is what the decoder says of their range.
     * @param {number} stamp
     * @param {string} layout
     * @param {Uint8Array | number[]} samples
     * @param {boolean | null} [is_full]
     */
    copied(stamp, layout, samples, is_full) {
        const val3 = +stamp;
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passStringToWasm0(layout, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArray8ToWasm0(samples, wasm.__wbindgen_malloc);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 1, 1); }
            throw e;
        }
        wasm.lensvideo_copied(this.__wbg_ptr, val3, ptr0, len0, ptr1, len1, isLikeNone(is_full) ? 0xFFFFFF : is_full ? 1 : 0);
    }
    /**
     * A fetch has failed. `failure` is JSON of the type `Failure`.
     *
     * # Errors
     * When the text is not a failure.
     * @param {number | null | undefined} part
     * @param {string} failure
     */
    failed(part, failure) {
        const val2 = +(isLikeNone(part) ? Number.MAX_SAFE_INTEGER : (part) >>> 0);
        const ptr0 = passStringToWasm0(failure, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.lensvideo_failed(this.__wbg_ptr, val2, ptr0, len0);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * The decoder has given away everything.
     */
    finished() {
        wasm.lensvideo_finished(this.__wbg_ptr);
    }
    /**
     * Whether somebody waits for a chunk.
     * @returns {boolean}
     */
    get isAwaited() {
        const ret = wasm.lensvideo_isAwaited(this.__wbg_ptr);
        return ret !== 0;
    }
    /**
     * Takes what `ultra.video` says (`docs/wire.md`). `levels` has four numbers for each level: its
     * width and height, and those of a chunk. `memory_mib` is for decoded pictures, and
     * `has_software` says whether there is a decoder that does without the hardware.
     *
     * # Errors
     * When the numbers contradict each other.
     * @param {number} width
     * @param {number} height
     * @param {number} turned
     * @param {number} red
     * @param {number} blue
     * @param {boolean} is_full
     * @param {number} part_bytes
     * @param {bigint} bytes
     * @param {Uint32Array | number[]} levels
     * @param {number} times
     * @param {number} memory_mib
     * @param {boolean} has_software
     */
    constructor(width, height, turned, red, blue, is_full, part_bytes, bytes, levels, times, memory_mib, has_software) {
        const val2 = +width;
        const val3 = +height;
        const val4 = +turned;
        const val5 = +red;
        const val6 = +blue;
        const val7 = +is_full;
        const val8 = +part_bytes;
        const val9 = BigInt.asIntN(64, bytes);
        const val10 = +times;
        const val11 = +memory_mib;
        const val12 = +has_software;
        const ptr0 = passArray32ToWasm0(levels, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.lensvideo_new(val2, val3, val4, val5, val6, val7, val8, val9, ptr0, len0, val10, val11, val12);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        this.__wbg_ptr = ret[0];
        LensVideoFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * Says what to do next, as JSON of the type `StepMessage`. `queue` is how many pictures wait for
     * the decoder.
     *
     * # Errors
     * Never in practice.
     * @param {number} queue
     * @returns {string}
     */
    poll(queue) {
        let deferred2_0;
        let deferred2_1;
        try {
            const ret = wasm.lensvideo_poll(this.__wbg_ptr, queue);
            var ptr1 = ret[0];
            var len1 = ret[1];
            if (ret[3]) {
                ptr1 = 0; len1 = 0;
                throw takeFromExternrefTable0(ret[2]);
            }
            deferred2_0 = ptr1;
            deferred2_1 = len1;
            return getStringFromWasm0(ptr1, len1);
        } finally {
            wasm.__wbindgen_free(deferred2_0, deferred2_1, 1);
        }
    }
    /**
     * Asks for a chunk of a level at a time point, `x` and `y` counted in chunks. If what came last was
     * no good, `is_fresh` makes the reader fetch the file again.
     * @param {number} id
     * @param {number} level
     * @param {number} time
     * @param {number} x
     * @param {number} y
     * @param {boolean} is_fresh
     */
    read(id, level, time, x, y, is_fresh) {
        wasm.lensvideo_read(this.__wbg_ptr, id, level, time, x, y, is_fresh);
    }
    /**
     * The browser may have a decoder again.
     */
    rested() {
        wasm.lensvideo_rested(this.__wbg_ptr);
    }
    /**
     * The decoder has had nothing to do and has said nothing for a while.
     */
    stalled() {
        wasm.lensvideo_stalled(this.__wbg_ptr);
    }
    /**
     * The bytes of the last `decode` or `chunk`.
     * @returns {Uint8Array | undefined}
     */
    takeBytes() {
        const ret = wasm.lensvideo_takeBytes(this.__wbg_ptr);
        let v1;
        if (ret[0] !== 0) {
            v1 = getArrayU8FromWasm0(ret[0], ret[1]).slice();
            wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
        }
        return v1;
    }
    /**
     * The browser needs the decoder for something else. None begins until `rested`.
     */
    takenAway() {
        wasm.lensvideo_takenAway(this.__wbg_ptr);
    }
    /**
     * Asks for the first chunk of a level at the first time point that has a picture.
     * @param {number} id
     * @param {number} level
     */
    tryOut(id, level) {
        wasm.lensvideo_tryOut(this.__wbg_ptr, id, level);
    }
}
if (Symbol.dispose) LensVideo.prototype[Symbol.dispose] = LensVideo.prototype.free;

/**
 * Tells the console where a panic happened, before it ends the module.
 */
export function start() {
    wasm.start();
}
function __wbg_get_imports() {
    const import0 = {
        __proto__: null,
        __wbg_Error_208446807d0d1e30: function(arg0, arg1) {
            const ret = Error(getStringFromWasm0(arg0, arg1));
            return ret;
        },
        __wbg___wbindgen_throw_4c88d8bf264fd984: function(arg0, arg1) {
            throw new Error(getStringFromWasm0(arg0, arg1));
        },
        __wbg_error_d1fc0193610e0e39: function(arg0) {
            console.error(arg0);
        },
        __wbindgen_generic_0000000000000001: function(arg0, arg1) {
            // Cast intrinsic for `Ref(String) -> Externref`.
            const ret = getStringFromWasm0(arg0, arg1);
            return ret;
        },
        __wbindgen_init_externref_table: function() {
            const table = wasm.__wbindgen_externrefs;
            table.set(0, undefined);
            table.set(1024, undefined);
            table.set(1025, null);
            table.set(1026, true);
            table.set(1027, false);
        },
    };
    return {
        __proto__: null,
        "./video_bg.js": import0,
    };
}

const LensVideoFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_lensvideo_free(ptr, 1));

function getArrayU8FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getUint8ArrayMemory0().subarray(ptr / 1, ptr / 1 + len);
}

function getStringFromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return decodeText(getUint8ArrayMemory0().subarray(ptr, ptr + len));
}

let cachedUint32ArrayMemory0 = null;
function getUint32ArrayMemory0() {
    if (cachedUint32ArrayMemory0 === null || cachedUint32ArrayMemory0.byteLength === 0) {
        cachedUint32ArrayMemory0 = new Uint32Array(wasm.memory.buffer);
    }
    return cachedUint32ArrayMemory0;
}

let cachedUint8ArrayMemory0 = null;
function getUint8ArrayMemory0() {
    if (cachedUint8ArrayMemory0 === null || cachedUint8ArrayMemory0.byteLength === 0) {
        cachedUint8ArrayMemory0 = new Uint8Array(wasm.memory.buffer);
    }
    return cachedUint8ArrayMemory0;
}

function isLikeNone(x) {
    return x === undefined || x === null;
}

function passArray32ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 4, 4) >>> 0;
    getUint32ArrayMemory0().set(arg, ptr / 4);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
}

function passArray8ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 1, 1) >>> 0;
    getUint8ArrayMemory0().set(arg, ptr / 1);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
}

function passStringToWasm0(arg, malloc, realloc) {
    if (realloc === undefined) {
        const buf = cachedTextEncoder.encode(arg);
        const ptr = malloc(buf.length, 1) >>> 0;
        getUint8ArrayMemory0().subarray(ptr, ptr + buf.length).set(buf);
        WASM_VECTOR_LEN = buf.length;
        return ptr;
    }

    let len = arg.length;
    let ptr = malloc(len, 1) >>> 0;

    const mem = getUint8ArrayMemory0();

    let offset = 0;

    for (; offset < len; offset++) {
        const code = arg.charCodeAt(offset);
        if (code > 0x7F) break;
        mem[ptr + offset] = code;
    }
    if (offset !== len) {
        if (offset !== 0) {
            arg = arg.slice(offset);
        }
        ptr = realloc(ptr, len, len = offset + arg.length * 3, 1) >>> 0;
        const view = getUint8ArrayMemory0().subarray(ptr + offset, ptr + len);
        const ret = cachedTextEncoder.encodeInto(arg, view);

        offset += ret.written;
        ptr = realloc(ptr, len, offset, 1) >>> 0;
    }

    WASM_VECTOR_LEN = offset;
    return ptr;
}

function takeFromExternrefTable0(idx) {
    const value = wasm.__wbindgen_externrefs.get(idx);
    wasm.__externref_table_dealloc(idx);
    return value;
}

let cachedTextDecoder = new TextDecoder('utf-8', { ignoreBOM: true });
cachedTextDecoder.decode();
const MAX_SAFARI_DECODE_BYTES = 2146435072;
let numBytesDecoded = 0;
function decodeText(bytes) {
    numBytesDecoded += bytes.length;
    if (numBytesDecoded >= MAX_SAFARI_DECODE_BYTES) {
        cachedTextDecoder = new TextDecoder('utf-8', { ignoreBOM: true });
        cachedTextDecoder.decode();
        numBytesDecoded = bytes.length;
    }
    return cachedTextDecoder.decode(bytes);
}

const cachedTextEncoder = new TextEncoder();

if (!('encodeInto' in cachedTextEncoder)) {
    cachedTextEncoder.encodeInto = function (arg, view) {
        const buf = cachedTextEncoder.encode(arg);
        view.set(buf);
        return {
            read: arg.length,
            written: buf.length
        };
    };
}

let WASM_VECTOR_LEN = 0;

let wasmModule, wasmInstance, wasm;
function __wbg_finalize_init(instance, module) {
    wasmInstance = instance;
    wasm = instance.exports;
    wasmModule = module;
    cachedUint32ArrayMemory0 = null;
    cachedUint8ArrayMemory0 = null;
    wasm.__wbindgen_start();
    return wasm;
}

async function __wbg_load(module, imports) {
    if (typeof Response === 'function' && module instanceof Response) {
        if (!module.ok) {
            throw new Error(`failed to fetch Wasm: ${module.status} ${module.statusText} fetching '${module.url}'`);
        }

        if (typeof WebAssembly.instantiateStreaming === 'function') {
            try {
                return await WebAssembly.instantiateStreaming(module, imports);
            } catch (e) {
                const validResponse = expectedResponseType(module.type);

                if (validResponse && module.headers.get('Content-Type') !== 'application/wasm') {
                    console.warn("`WebAssembly.instantiateStreaming` failed because your server does not serve Wasm with `application/wasm` MIME type. Falling back to `WebAssembly.instantiate` which is slower. Original error:\n", e);

                } else { throw e; }
            }
        }

        const bytes = await module.arrayBuffer();
        return await WebAssembly.instantiate(bytes, imports);
    } else {
        const instance = await WebAssembly.instantiate(module, imports);

        if (instance instanceof WebAssembly.Instance) {
            return { instance, module };
        } else {
            return instance;
        }
    }

    function expectedResponseType(type) {
        switch (type) {
            case 'basic': case 'cors': case 'default': return true;
        }
        return false;
    }
}

function initSync(module) {
    if (wasm !== undefined) return wasm;


    if (module !== undefined) {
        if (Object.getPrototypeOf(module) === Object.prototype) {
            ({module} = module)
        } else {
            console.warn('using deprecated parameters for `initSync()`; pass a single object instead')
        }
    }

    const imports = __wbg_get_imports();
    if (!(module instanceof WebAssembly.Module)) {
        module = new WebAssembly.Module(module);
    }
    const instance = new WebAssembly.Instance(module, imports);
    return __wbg_finalize_init(instance, module);
}

let __wbg_init_promise;
async function __wbg_init(module_or_path) {
    if (wasm !== undefined) return wasm;
    if (__wbg_init_promise === undefined) {
        __wbg_init_promise = __wbg_init_once(module_or_path);
        __wbg_init_promise.catch(() => { __wbg_init_promise = undefined; });
    }
    return __wbg_init_promise;
}

async function __wbg_init_once(module_or_path) {

    if (module_or_path !== undefined) {
        if (Object.getPrototypeOf(module_or_path) === Object.prototype) {
            ({module_or_path} = module_or_path)
        } else {
            console.warn('using deprecated parameters for the initialization function; pass a single object instead')
        }
    }


    const imports = __wbg_get_imports();

    if (typeof module_or_path === 'string' || (typeof Request === 'function' && module_or_path instanceof Request) || (typeof URL === 'function' && module_or_path instanceof URL)) {
        module_or_path = fetch(module_or_path);
    }

    const { instance, module } = await __wbg_load(await module_or_path, imports);

    return __wbg_finalize_init(instance, module);
}

export { initSync, __wbg_init as default };
