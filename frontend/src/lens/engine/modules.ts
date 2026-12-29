/** The engine's WebAssembly modules. They are the largest part of the viewer, so the page asks
 * for them as soon as it knows that it needs them. */
import { DOWNLOAD_MS } from "./http";
import type { GraphicsInterface } from "./protocol";
import dataUrl from "./wasm/data_bg.wasm?url";
import videoUrl from "./wasm/video_bg.wasm?url";
import webglUrl from "./wasm/render_webgl_bg.wasm?url";
import webgpuUrl from "./wasm/render_webgpu_bg.wasm?url";

export type ModuleName = "data" | "video" | GraphicsInterface;

export const hasWebGpu = (): boolean => "gpu" in navigator;

const urls: Record<ModuleName, string> = {
  data: dataUrl,
  video: videoUrl,
  webgpu: webgpuUrl,
  webgl: webglUrl,
};
const compiled = new Map<ModuleName, Promise<WebAssembly.Module>>();

const compile = async (url: string): Promise<WebAssembly.Module> => {
  const response = await fetch(url, { signal: AbortSignal.timeout(DOWNLOAD_MS) });
  if (!response.ok) throw new Error(`${url}: ${response.status}`);
  // Streaming only works if the server names the right type.
  return response.headers.get("Content-Type")?.startsWith("application/wasm")
    ? WebAssembly.compileStreaming(response)
    : WebAssembly.compile(await response.arrayBuffer());
};

/** Compiled once per page, however often it is asked for. */
export const moduleOf = (name: ModuleName): Promise<WebAssembly.Module> => {
  const known = compiled.get(name);
  if (known) return known;
  const module = compile(urls[name]);
  compiled.set(name, module);
  // A download that failed may succeed next time.
  module.catch(() => compiled.delete(name));
  return module;
};

/** Begins to load what every file needs. Who uses it hears of errors. */
export const prepareModules = (): void => {
  void moduleOf("data");
  void moduleOf(hasWebGpu() ? "webgpu" : "webgl");
};
