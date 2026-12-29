/* @ts-self-types="./data.d.ts" */

/**
 * The bricks of a block, ready to travel to the renderer.
 */
export class BlockMessage {
    static __wrap(ptr) {
        const obj = Object.create(BlockMessage.prototype);
        obj.__wbg_ptr = ptr;
        BlockMessageFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        BlockMessageFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_blockmessage_free(ptr, 0);
    }
    /**
     * The samples of the bricks that need any.
     * @returns {Uint8Array}
     */
    get samples() {
        const ret = wasm.blockmessage_samples(this.__wbg_ptr);
        return ret;
    }
    /**
     * Three numbers per brick.
     * @returns {Float64Array}
     */
    get stats() {
        const ret = wasm.blockmessage_stats(this.__wbg_ptr);
        return ret;
    }
}
if (Symbol.dispose) BlockMessage.prototype[Symbol.dispose] = BlockMessage.prototype.free;

/**
 * Reads one file.
 */
export class LensReader {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        LensReaderFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_lensreader_free(ptr, 0);
    }
    /**
     * The store has no such object.
     * @param {number} id
     */
    absent(id) {
        wasm.lensreader_absent(this.__wbg_ptr, id);
    }
    /**
     * So many bytes of an answer are there, of this many if that is known. Returns whether another
     * fetch may begin now.
     * @param {number} id
     * @param {number} bytes
     * @param {number | null} [length]
     * @returns {boolean}
     */
    arriving(id, bytes, length) {
        const ret = wasm.lensreader_arriving(this.__wbg_ptr, id, bytes, isLikeNone(length) ? Number.MAX_SAFE_INTEGER : (length) >>> 0);
        return ret !== 0;
    }
    /**
     * Gives up a request. There will be no answer.
     * @param {number} job
     */
    cancel(job) {
        wasm.lensreader_cancel(this.__wbg_ptr, job);
    }
    /**
     * Asks for a window for what is on screen: samples of level 0 at one time point, drawn from
     * this level. `ends` is the first of them along x, y and z, and the one behind the last. A
     * glance looks at a few places of this level only.
     * @param {number} job
     * @param {number} channel
     * @param {number} time
     * @param {number} level
     * @param {Uint32Array | number[]} ends
     * @param {boolean} is_glance
     */
    contrastInSight(job, channel, time, level, ends, is_glance) {
        const val2 = +job;
        const val3 = +channel;
        const val4 = +time;
        const val5 = +level;
        const val6 = +is_glance;
        const ptr0 = passArray32ToWasm0(ends, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        wasm.lensreader_contrastInSight(this.__wbg_ptr, val2, val3, val4, val5, ptr0, len0, val6);
    }
    /**
     * Asks for a display window for a channel whose file does not state one. A glance looks at
     * a few places only.
     * @param {number} job
     * @param {number} channel
     * @param {boolean} is_glance
     */
    contrast(job, channel, is_glance) {
        wasm.lensreader_contrast(this.__wbg_ptr, job, channel, is_glance);
    }
    /**
     * A fetch has failed. `failure` is JSON of the type `Failure`.
     *
     * # Errors
     * When the text is not a failure.
     * @param {number} id
     * @param {string} failure
     */
    failed(id, failure) {
        const val2 = +id;
        const ptr0 = passStringToWasm0(failure, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.lensreader_failed(this.__wbg_ptr, val2, ptr0, len0);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * The bytes of an answer are there.
     * @param {number} id
     * @param {Uint8Array | number[]} bytes
     */
    fetched(id, bytes) {
        const val2 = +id;
        const ptr0 = passArray8ToWasm0(bytes, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        wasm.lensreader_fetched(this.__wbg_ptr, val2, ptr0, len0);
    }
    /**
     * Asks for a histogram of a channel between two physical values, or of all values that
     * are found if one of them is missing.
     * @param {number} job
     * @param {number} channel
     * @param {number} bins
     * @param {number | null} [low]
     * @param {number | null} [high]
     */
    measure(job, channel, bins, low, high) {
        wasm.lensreader_measure(this.__wbg_ptr, job, channel, bins, !isLikeNone(low), isLikeNone(low) ? 0 : low, !isLikeNone(high), isLikeNone(high) ? 0 : high);
    }
    /**
     * Reads a document (`docs/wire.md`). `cache_mib` is the memory for chunks that may be
     * needed again, `fetches` how many requests may run at the same time.
     *
     * # Errors
     * When the document does not describe a picture this module can read.
     * @param {string} document
     * @param {number} cache_mib
     * @param {number} fetches
     */
    constructor(document, cache_mib, fetches) {
        const val2 = +cache_mib;
        const val3 = +fetches;
        const ptr0 = passStringToWasm0(document, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.lensreader_new(ptr0, len0, val2, val3);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        this.__wbg_ptr = ret[0];
        LensReaderFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * What was opened, as JSON of the type `Opened`.
     *
     * # Errors
     * Never in practice.
     * @returns {string}
     */
    opened() {
        let deferred2_0;
        let deferred2_1;
        try {
            const ret = wasm.lensreader_opened(this.__wbg_ptr);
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
     * Asks for the threshold that divides the samples of a channel best in two, at one time point.
     * @param {number} job
     * @param {number} time
     * @param {number} channel
     */
    otsu(job, time, channel) {
        wasm.lensreader_otsu(this.__wbg_ptr, job, time, channel);
    }
    /**
     * Works for a moment and says what to do next, as JSON of the type `EventMessage`.
     *
     * # Errors
     * Never in practice.
     * @returns {string}
     */
    poll() {
        let deferred2_0;
        let deferred2_1;
        try {
            const ret = wasm.lensreader_poll(this.__wbg_ptr);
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
     * Asks for the exact values of one level-0 sample in these channels, out of what slices across
     * x (0), y (1) or z (2) are cut from. `index` is its place along x, y and z.
     * @param {number} job
     * @param {number} time
     * @param {Uint32Array | number[]} index
     * @param {number} across
     * @param {Uint32Array | number[]} channels
     */
    probe(job, time, index, across, channels) {
        const val3 = +job;
        const val4 = +time;
        const val5 = +across;
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passArray32ToWasm0(index, wasm.__wbindgen_malloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArray32ToWasm0(channels, wasm.__wbindgen_malloc);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 4, 4); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 4, 4); }
            throw e;
        }
        wasm.lensreader_probe(this.__wbg_ptr, val3, val4, ptr0, len0, val5, ptr1, len1);
    }
    /**
     * Asks for a block. `rank` and `request` come from the renderer.
     *
     * # Errors
     * When the text is not a request.
     * @param {number} job
     * @param {number} rank
     * @param {string} request
     */
    read(job, rank, request) {
        const val2 = +job;
        const val3 = +rank;
        const ptr0 = passStringToWasm0(request, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.lensreader_read(this.__wbg_ptr, val2, val3, ptr0, len0);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * The block of the last `block` event. Its buffers can be transferred.
     * @returns {BlockMessage | undefined}
     */
    takeBlock() {
        const ret = wasm.lensreader_takeBlock(this.__wbg_ptr);
        return ret === 0 ? undefined : BlockMessage.__wrap(ret);
    }
    /**
     * Bytes have come over the line. That took so long, and so long until the first of them.
     * @param {number} id
     * @param {number} ms
     * @param {number} until_begin_ms
     */
    took(id, ms, until_begin_ms) {
        wasm.lensreader_took(this.__wbg_ptr, id, ms, until_begin_ms);
    }
}
if (Symbol.dispose) LensReader.prototype[Symbol.dispose] = LensReader.prototype.free;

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
        __wbg_new_from_slice_aaf85a9746711968: function(arg0, arg1) {
            const ret = new Float64Array(getArrayF64FromWasm0(arg0, arg1));
            return ret;
        },
        __wbg_new_from_slice_b8daf545a41c6aa0: function(arg0, arg1) {
            const ret = new Uint8Array(getArrayU8FromWasm0(arg0, arg1));
            return ret;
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
        "./data_bg.js": import0,
    };
}

const BlockMessageFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_blockmessage_free(ptr, 1));
const LensReaderFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_lensreader_free(ptr, 1));

function getArrayF64FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getFloat64ArrayMemory0().subarray(ptr / 8, ptr / 8 + len);
}

function getArrayU8FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getUint8ArrayMemory0().subarray(ptr / 1, ptr / 1 + len);
}

let cachedFloat64ArrayMemory0 = null;
function getFloat64ArrayMemory0() {
    if (cachedFloat64ArrayMemory0 === null || cachedFloat64ArrayMemory0.byteLength === 0) {
        cachedFloat64ArrayMemory0 = new Float64Array(wasm.memory.buffer);
    }
    return cachedFloat64ArrayMemory0;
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
    cachedFloat64ArrayMemory0 = null;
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
