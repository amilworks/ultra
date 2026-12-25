/** The whole app in a browser. */
import assert from "node:assert/strict";
import { setTimeout as pause } from "node:timers/promises";
import { isDeepStrictEqual } from "node:util";

import { expectCount, launch, leave, WORKERS } from "../browsers.mjs";
import { EYES } from "./eyes.mjs";
import { serveApp } from "./server.mjs";

/** Runs in the page before the app. */
const prepare = ({ cores, hasWebGpu }) => {
  // As many data workers on every machine, and the kind of graphics that is asked for.
  Object.defineProperty(Navigator.prototype, "hardwareConcurrency", { get: () => cores });
  if (!hasWebGpu) delete Navigator.prototype.gpu;
  // An empty page has no clipboard.
  if (!window.Clipboard) return;
  // What somebody at this machine has copied stays there: a page without a window has the same
  // clipboard.
  window.copied = [];
  Clipboard.prototype.write = async (items) => {
    for (const item of items) {
      for (const type of item.types) {
        const blob = await item.getType(type);
        window.copied.push({ type, bytes: [...new Uint8Array(await blob.arrayBuffer())] });
      }
    }
  };
  Clipboard.prototype.writeText = async (text) => {
    window.copied.push({ type: "text/plain", bytes: [...new TextEncoder().encode(text)] });
  };
};

/** A browser that draws in software says how slow that is. */
const SLOW = /GL Driver Message \(OpenGL, Performance/;

/** A browser of its own, in which no file is open yet. While the visitor has an `answer`, it
 * decides what becomes of a request for a file. */
const visitApp = async (where, { screen = [1440, 900], ratio = 1, isTouch = false } = {}) => {
  // Where a page is enlarged, a browser lays it out in pixels of the screen. Another ratio of a
  // context would enlarge the finished picture.
  const isEnlarged = !Number.isInteger(ratio);
  const enlarged = [`--force-device-scale-factor=${ratio}`, `--window-size=${screen}`];
  const launched = await launch(where, isEnlarged ? enlarged : []);
  const visitor = { ...launched, errors: [], complaints: [] };
  const { browser, patienceMs } = visitor;
  try {
    const imitated = {
      viewport: { width: screen[0], height: screen[1] },
      deviceScaleFactor: ratio,
      hasTouch: isTouch,
      isMobile: isTouch,
    };
    const context = await browser.newContext(isEnlarged ? { viewport: null } : imitated);
    context.setDefaultTimeout(patienceMs);
    const machine = { cores: WORKERS + 2, hasWebGpu: where.endsWith("webgpu") };
    await context.addInitScript(prepare, machine);
    await context.addInitScript(...EYES);
    const page = await context.newPage();
    page.on("pageerror", (error) => visitor.errors.push(String(error)));
    page.on("console", (message) => {
      const isBad = ["error", "warning"].includes(message.type());
      if (isBad && !SLOW.test(message.text())) visitor.complaints.push(message.text());
    });
    const server = await serveApp((asked) =>
      visitor.answer ? visitor.answer(asked) : asked.give(),
    );
    browser.on("disconnected", () => server.close());
    const origin = `http://127.0.0.1:${server.address().port}`;
    return Object.assign(visitor, { context, page, origin });
  } catch (error) {
    await leave(visitor);
    throw error;
  }
};

/** What has to be true after everything that somebody can do. A check that lets a server fail has
 * `complaints`: what a browser may then write into its console. */
const expectOrder = async (visitor, { complaints = /$^/, workers = 1 + WORKERS }) => {
  const { page } = visitor;
  await expectCount(visitor, "workers", workers, () => page.workers().length);
  assert.ok((await page.locator(".lens-canvas").count()) <= 1, "there is more than one canvas");
  assert.deepEqual(visitor.errors, []);
  assert.deepEqual(visitor.complaints.filter((words) => !complaints.test(words)), []);
};

/** For checks of the whole app. */
export const WHOLE_APP = { visit: visitApp, expectOrder };

/** Goes to the page that opens these files. */
export const goTo = ({ page, origin }, ...files) =>
  page.goto(`${origin}/?view=lens&resource=${files.map(({ id }) => id).join(",")}`);

/** Something that a server does not say yet. */
export const heldBack = () => {
  let release;
  const wait = new Promise((resolve) => (release = resolve));
  return { wait, release, isAsked: false };
};

/** Looks until something is true or the time is over. Returns what was found last. */
export const until = async ({ patienceMs }, find, isRight) => {
  const end = performance.now() + patienceMs;
  for (;;) {
    const found = await find();
    if (isRight(found) || performance.now() > end) return found;
    await pause(20);
  }
};

/** Waits until something is as it should be. */
export const expectSoon = async (visitor, find, right) =>
  assert.deepEqual(await until(visitor, find, (found) => isDeepStrictEqual(found, right)), right);
