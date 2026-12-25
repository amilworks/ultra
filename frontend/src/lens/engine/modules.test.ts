import { beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("./wasm/data_bg.wasm?url", () => ({ default: "data.wasm" }));
vi.mock("./wasm/render_webgl_bg.wasm?url", () => ({ default: "webgl.wasm" }));
vi.mock("./wasm/render_webgpu_bg.wasm?url", () => ({ default: "webgpu.wasm" }));

const MINUTE = 60_000;
/** The shortest module there is. */
const wasm = Uint8Array.of(0, 97, 115, 109, 1, 0, 0, 0);
const fetching = vi.fn<typeof fetch>();

/** Without what other tests have compiled. */
const start = () => {
  vi.resetModules();
  return import("./modules");
};

beforeEach(() => {
  fetching.mockReset();
  vi.stubGlobal("fetch", fetching);
});

describe("a module of the engine", () => {
  it("compiles a module once, with or without its type", async () => {
    const { moduleOf } = await start();
    const headers = { "Content-Type": "application/wasm" };
    fetching.mockResolvedValueOnce(new Response(wasm, { headers }));
    fetching.mockResolvedValueOnce(new Response(wasm));
    const [data, again, webgl] = await Promise.all([
      moduleOf("data"),
      moduleOf("data"),
      moduleOf("webgl"),
    ]);
    expect(data).toBeInstanceOf(WebAssembly.Module);
    expect(again).toBe(data);
    expect(webgl).not.toBe(data);
    expect(fetching.mock.calls.map(([url]) => url)).toEqual(["data.wasm", "webgl.wasm"]);
  });

  it("does not take a page about an error for a module, and tries again when asked", async () => {
    const { moduleOf } = await start();
    fetching.mockResolvedValueOnce(new Response(wasm, { status: 503 }));
    await expect(moduleOf("data")).rejects.toThrow("data.wasm: 503");
    fetching.mockResolvedValueOnce(new Response(wasm));
    await expect(moduleOf("data")).resolves.toBeInstanceOf(WebAssembly.Module);
  });

  it("does not wait for ever for a module", async () => {
    const timeout = vi.spyOn(AbortSignal, "timeout");
    const { moduleOf } = await start();
    fetching.mockReturnValue(new Promise(() => undefined));
    void moduleOf("data");
    expect(timeout.mock.calls).toEqual([[2 * MINUTE]]);
    expect(fetching.mock.calls[0][1]?.signal).toBe(timeout.mock.results[0].value);
  });

  it.each([
    ["with WebGPU", { gpu: {} }, "webgpu.wasm"],
    ["without it", {}, "webgl.wasm"],
  ])("is on its way before anybody uses it (%s)", async (_, navigator, graphics) => {
    vi.stubGlobal("navigator", navigator);
    const { moduleOf, prepareModules } = await start();
    fetching.mockResolvedValueOnce(new Response(wasm));
    fetching.mockRejectedValueOnce(new TypeError("offline"));
    prepareModules();
    expect(fetching.mock.calls.map(([url]) => url)).toEqual(["data.wasm", graphics]);
    await expect(moduleOf("data")).resolves.toBeInstanceOf(WebAssembly.Module);
    expect(fetching).toHaveBeenCalledTimes(2);
  });
});
