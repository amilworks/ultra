/** Browsers with an engine on a page. */
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import { setTimeout as pause } from "node:timers/promises";

import { chromium } from "playwright";

import { openSafari } from "./safari.mjs";
import { server } from "./server.mjs";

/** `drawers` is how many browsers draw the scenes: most of the time goes into compiling
 * programs, and a browser compiles one after the other. */
export const GPUS = {
  hardware: {
    args: ["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"],
    drawers: 3,
    patienceMs: 60_000,
  },
  software: {
    args: [
      "--use-webgpu-adapter=swiftshader",
      "--use-angle=swiftshader",
      "--enable-unsafe-swiftshader",
      // Without these two a browser on Linux puts its pages together with GL, and has no kind of
      // picture that WebGPU can draw to: the first canvas ends every device. A Mac ignores them.
      // Only the last list of features counts, so the one of Playwright is in it, too.
      "--use-vulkan=swiftshader",
      "--enable-features=CDPScreenshotNewSurface,Vulkan",
    ],
    drawers: 5,
    // A program takes up to 20 seconds, and minutes if others need the processor, too.
    patienceMs: 300_000,
  },
  /** The engine of Safari on a Mac, with the GPU. It draws the scenes, and little else. */
  safari: { drawers: 2, patienceMs: 60_000 },
};
export const isSafari = (where) => where.startsWith("safari");
export const gpuOf = (where) => GPUS[where.split(" ")[0]];
/** What is known never to come is not given more time than this. */
export const SHORT_MS = 30_000;
/** Data workers of an engine. */
export const WORKERS = 2;

/** Puts an engine on a page and waits until it has a GPU. */
export const placeOn = async ({ where, patienceMs, page }, left = 0) => {
  const place = await page.evaluateHandle((left) => new window.lens.Place(left), left);
  const gpu = await place.evaluate((place, ms) => place.start(ms), patienceMs);
  const present = `${gpu.software ? "software" : "hardware"} ${gpu.interface}`;
  // An engine without WebGPU takes WebGL2, and its pictures are right.
  const why = (await faultsOf({ place })).join("\n  ");
  const expected = where.replace("safari", "hardware");
  assert.ok(present === expected, `it draws with ${present}\n  ${why}`);
  return place;
};

/** Starts a browser with the graphics of a place such as `software webgl`. It writes what it says
 * itself into the file `log`. */
export const launch = async (where, { log, more = [] }) => {
  const { args, patienceMs } = gpuOf(where);
  const options = { channel: "chromium", headless: true, timeout: patienceMs };
  const logging = log ? ["--enable-logging", `--log-file=${log}`] : [];
  // On Linux words get coloured edges, but not in every layer: a film would show other ones.
  const always = ["--enable-unsafe-webgpu", "--disable-lcd-text"];
  const all = [...always, ...args, ...logging, ...more];
  const browser = await chromium.launch({ ...options, args: all });
  return { where, patienceMs, browser };
};

/** A browser that draws in software says how slow that is. */
export const SLOW = /GL Driver Message \(OpenGL, Performance/;

/** What a browser has said about graphics in its log, such as that its GPU process has crashed. A
 * page hears no more than that the GPU is lost. */
export const graphicsIn = async (log) => {
  const said = await fs.readFile(log, "utf8").catch(() => "");
  // A line begins with the part of the browser that it comes from.
  const isAbout = (line) => /^\[[^\]]*(gpu|viz|dawn|vulkan|angle|swiftshader|\/gl)/i.test(line);
  return said.split("\n").filter((line) => isAbout(line) && !SLOW.test(line));
};

const addressFor = (where) => {
  const { port } = server.address();
  return `http://127.0.0.1:${port}/?graphics=${where.split(" ")[1]}&workers=${WORKERS}`;
};

/** A browser with the page of the engine. */
const openFor = async (where, { ratio = 1, screen = [1280, 720], prelude, log }) => {
  if (isSafari(where)) {
    const page = await openSafari(addressFor(where), screen);
    const { patienceMs } = gpuOf(where);
    return { where, patienceMs, browser: page, page, errors: [], complaints: page.complaints };
  }
  const { browser, patienceMs } = await launch(where, { log });
  const context = await browser.newContext({
    deviceScaleFactor: ratio,
    viewport: { width: screen[0], height: screen[1] },
  });
  context.setDefaultTimeout(patienceMs);
  const page = await context.newPage();
  const [errors, complaints] = [[], []];
  page.on("pageerror", (error) => {
    if (error.message !== "made up") errors.push(String(error));
  });
  page.on("console", (message) => {
    if (message.type() === "error") complaints.push(message.text());
  });
  if (prelude) {
    await page.route("**/assets/render.worker*.js", async (route) => {
      const response = await route.fetch();
      await route.fulfill({ response, body: `(${prelude})();\n${await response.text()}` });
    });
  }
  await page.goto(addressFor(where));
  return { where, patienceMs, browser, context, page, errors, complaints };
};

/** A browser of its own with an engine on a page. `prelude` is code that the render worker runs
 * before its own. */
export const visit = async (where, options = {}) => {
  const visitor = await openFor(where, options);
  try {
    return { ...visitor, place: await placeOn(visitor) };
  } catch (error) {
    await leave(visitor);
    throw error;
  }
};

/** Ends a browser. One whose GPU process hangs does not answer. */
export const leave = ({ browser }) => Promise.race([browser.close(), pause(5000)]);

export const workers = ({ page }, name) =>
  page.workers().filter((worker) => worker.url().includes(name));
export const renderer = (visitor) => workers(visitor, "render.worker")[0];

/** Waits until there are as many of something as there should be. */
export const expectCount = async ({ patienceMs }, what, expected, count) => {
  const end = performance.now() + patienceMs;
  let found = await count();
  while (found !== expected && performance.now() < end) {
    await pause(20);
    found = await count();
  }
  assert.ok(found === expected, `there are ${found} ${what}, not ${expected}`);
};
export const expectOneCanvas = (visitor) =>
  expectCount(visitor, "canvases", 1, () => visitor.page.locator("canvas").count());

export const faultsOf = ({ place }) => place.evaluate((place) => place.faults);

/** The next words of the engine are then about what happens next. */
export const forget = ({ place }) =>
  place.evaluate((place) => {
    place.reports = [];
  });
