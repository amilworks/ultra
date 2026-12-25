/** Which switches let Chromium show what WebGPU has drawn on a computer without a graphics card?
 *   node scripts/probe-linux.mjs <way> */
import fs from "node:fs/promises";
import http from "node:http";
import os from "node:os";
import path from "node:path";

import { chromium } from "playwright";

import { fromPng } from "./verify-lens/png.mjs";

const ALWAYS = ["--enable-unsafe-webgpu", "--disable-lcd-text"];
const TODAY = [...ALWAYS, "--use-webgpu-adapter=swiftshader", "--use-angle=swiftshader"];
const features = (...more) => `--enable-features=${["CDPScreenshotNewSurface", ...more].join()}`;
const vulkan = [features("Vulkan"), "--use-vulkan=swiftshader"];
const native = [features("Vulkan"), "--use-vulkan=native"];
const lavapipe = { VK_DRIVER_FILES: process.env.LAVAPIPE ?? "" };
const WAYS = {
  today: { args: TODAY },
  vulkan: { args: [...TODAY, ...vulkan] },
  "vulkan without surface": { args: [...TODAY, ...vulkan, "--disable-vulkan-surface"] },
  "vulkan from angle": {
    args: [...TODAY, features("Vulkan", "DefaultANGLEVulkan", "VulkanFromANGLE")],
  },
  "opengles compat": {
    args: [
      ...ALWAYS,
      "--use-angle=swiftshader",
      "--use-webgpu-adapter=opengles",
      "--force-webgpu-compat",
    ],
  },
  lavapipe: {
    args: [...ALWAYS, "--ignore-gpu-blocklist", "--use-angle=vulkan", ...native],
    env: lavapipe,
  },
  "lavapipe, webgpu on swiftshader": {
    args: [...TODAY, "--ignore-gpu-blocklist", ...native],
    env: lavapipe,
  },
  "window today": { args: TODAY, headless: false },
  "window vulkan": { args: [...TODAY, ...vulkan], headless: false },
  "window lavapipe": {
    args: [...ALWAYS, "--ignore-gpu-blocklist", "--use-angle=vulkan", ...native],
    env: lavapipe,
    headless: false,
  },
};

const PAGE = `<!doctype html><style>body{margin:0}canvas{position:absolute;top:0;width:100px;height:100px}</style>
<canvas id=a width=100 height=100 style="left:0"></canvas>
<canvas id=b width=100 height=100 style="left:100px"></canvas>
<canvas id=c width=100 height=100 style="left:200px"></canvas>
<script id=code type=module>
const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const frame = () => new Promise(requestAnimationFrame);
const drawGpu = async (canvas, [r, g, b]) => {
  const said = [];
  for (let turn = 0; turn < 4; turn += 1) {
    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter) { said.push("no adapter"); await wait(100); continue; }
    const { vendor, architecture, device: name, description, isFallbackAdapter } = adapter.info;
    const who = [vendor, architecture, name, description, isFallbackAdapter ? "fallback" : "no fallback"].join("|");
    let frames = 0;
    let lost = null;
    try {
      const device = await adapter.requestDevice();
      device.lost.then(({ reason, message }) => { lost = reason + ": " + message; });
      const context = canvas.getContext("webgpu");
      context.configure({ device, format: navigator.gpu.getPreferredCanvasFormat() });
      while (!lost && frames < 40) {
        const encoder = device.createCommandEncoder();
        const view = context.getCurrentTexture().createView();
        encoder.beginRenderPass({ colorAttachments: [{ view, loadOp: "clear", storeOp: "store", clearValue: { r, g, b, a: 1 } }] }).end();
        device.queue.submit([encoder.finish()]);
        await device.queue.onSubmittedWorkDone();
        await frame();
        frames += 1;
      }
    } catch (error) { await wait(50); said.push(String(error)); }
    said.push(who + ", " + frames + " frames, " + (lost ?? "alive"));
    if (!lost && frames === 40) break;
  }
  return said;
};
const drawGl = async (canvas, [r, g, b]) => {
  const gl = canvas.getContext("webgl2");
  if (!gl) return ["no webgl2"];
  for (let i = 0; i < 40; i += 1) { gl.clearColor(r, g, b, 1); gl.clear(gl.COLOR_BUFFER_BIT); await frame(); }
  return [gl.getParameter(gl.getExtension("WEBGL_debug_renderer_info").UNMASKED_RENDERER_WEBGL) + (gl.isContextLost() ? ", lost" : ", alive")];
};
if (typeof document === "undefined") {
  onmessage = async ({ data: { kind, canvas, color } }) => postMessage(await (kind === "gpu" ? drawGpu : drawGl)(canvas, color));
} else {
  const inWorker = (id, kind, color) => new Promise((resolve) => {
    const worker = new Worker(URL.createObjectURL(new Blob([document.getElementById("code").textContent], { type: "text/javascript" })), { type: "module" });
    worker.onmessage = ({ data }) => resolve(data);
    worker.onerror = ({ message }) => resolve(["error: " + message]);
    const canvas = document.getElementById(id).transferControlToOffscreen();
    worker.postMessage({ kind, canvas, color }, [canvas]);
  });
  const known = (id) => document.getElementById(id);
  window.results = (async () => {
    const a = await drawGpu(known("a"), [1, 0.5, 0]);
    const [b, c] = await Promise.all([inWorker("b", "gpu", [0, 1, 0.5]), inWorker("c", "gl", [0.5, 0, 1])]);
    return { "webgpu on the page": a, "webgpu in a worker": b, "webgl2 in a worker": c };
  })();
}
</script>`;

const [name] = process.argv.slice(2);
const { args, env, headless = true } = WAYS[name];
const server = http.createServer((_, response) => {
  response.writeHead(200, { "Content-Type": "text/html" }).end(PAGE);
});
await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
const log = path.join(os.tmpdir(), `probe-${process.pid}.txt`);
const began = performance.now();
const at = () => `${((performance.now() - began) / 1000).toFixed(1)} s`;
let browser;
try {
  browser = await chromium.launch({
    channel: "chromium",
    headless,
    args: [...args, "--enable-logging=stderr"],
    env: { ...process.env, ...env },
  });
  console.log(`browser ${browser.version()} after ${at()}`);
  const session = await browser.newBrowserCDPSession();
  const processOf = async () => {
    const { processInfo } = await session.send("SystemInfo.getProcessInfo");
    return processInfo.filter(({ type }) => type === "GPU").map(({ id }) => id).join();
  };
  const first = await processOf();
  const page = await browser.newPage({ viewport: { width: 300, height: 100 } });
  page.on("console", (message) => console.log(`  page says: ${message.text().slice(0, 300)}`));
  await page.goto(`http://127.0.0.1:${server.address().port}/`);
  const results = await Promise.race([
    page.evaluate(() => window.results),
    new Promise((resolve) => setTimeout(resolve, 60_000, { "no answer": ["after 60 s"] })),
  ]);
  for (const [what, said] of Object.entries(results)) console.log(`  ${what}: ${said.join(" / ")}`);
  const { width, pixels } = fromPng(await page.screenshot());
  const colourAt = (x) => [...pixels.subarray(4 * (50 * width + x), 4 * (50 * width + x) + 3)].join();
  console.log(`  screen: page ${colourAt(50)} (255,128,0), worker ${colourAt(150)} (0,255,128), webgl2 ${colourAt(250)} (128,0,255)`);
  const last = await processOf();
  console.log(`  GPU process ${first} at the start, ${last} at the end`);
  const { gpu } = await session.send("SystemInfo.getInfo");
  const status = Object.entries(gpu.featureStatus ?? {}).map(([key, value]) => `${key}=${value}`);
  console.log(`  status: ${status.join(" ")}`);
  console.log(`  done after ${at()}`);
} catch (error) {
  console.log(`  failed after ${at()}: ${String(error.message).slice(0, 1500)}`);
}
await Promise.race([browser?.close(), new Promise((resolve) => setTimeout(resolve, 5000))]);
await fs.rm(log, { force: true });
process.exit();
