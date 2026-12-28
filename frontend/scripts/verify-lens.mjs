/**
 * Proves in real browsers that the Lens engine draws what `engine/docs/picture.md` defines, that
 * it survives what happens to browsers, and that its interface shows what the files hold.
 *
 *   pnpm --dir frontend verify:lens [--gpu hardware|software|safari] [--graphics webgpu,webgl]
 *                                   [--only pictures|life|interface|speed] [--scenes <word>]
 *
 * - `pictures`: every scene of `lens_testkit::cases()` is opened as a file, drawn by the engine
 *   with its workers, and compared with the picture of the reference renderer.
 * - `life`: workers crash, the GPU goes away, servers refuse, sizes are odd. Afterwards the
 *   right picture has to be there again.
 * - `interface`: somebody opens files in the whole app, as it is built for production, and uses
 *   mouse, keys and fingers. Every picture and every number has to be that of the file.
 * - `speed`: how soon large volumes appear and how smoothly they move. Only when asked for,
 *   because nothing else may run on the machine meanwhile.
 *
 * `--scenes` takes only the scenes and checks that have the word in their name. On a Mac it also
 * draws with the graphics card, because Chromium is told to use Metal, and the scenes with Safari's
 * engine. What only that engine does is tried there.
 *
 * It builds what it needs, except for the engine's modules (`cargo xtask build-wasm`). It says so
 * if they are older than the engine. Pictures that are wrong are in `.tmp/lens/wrong`. Exits
 * with 1 if anything fails that is not in `KNOWN`.
 */
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { parseArgs } from "node:util";

import { GPUS, isSafari } from "./verify-lens/browsers.mjs";
import { buildFor } from "./verify-lens/building.mjs";
import { atMost, printKnown, printTable, results, visitFor } from "./verify-lens/checks.mjs";
import { drawAll } from "./verify-lens/drawing.mjs";
import { startMock } from "./verify-lens/interface/server.mjs";
import { INTERFACE } from "./verify-lens/interface.mjs";
import { LIFE } from "./verify-lens/life.mjs";
import { FIRST, pickScenes, SCREENS, SLICE } from "./verify-lens/pictures.mjs";
import { OUT, SCENES } from "./verify-lens/places.mjs";
import { server } from "./verify-lens/server.mjs";
import { measureAll } from "./verify-lens/speed.mjs";

/** How many browsers there are at the same time, without those that only wait. With more of them
 * nothing is ready sooner, and nobody else can work. */
const BROWSERS = Math.max(Math.floor(os.availableParallelism() / 2), 2);

/** An option that has to be one of these words, or several of them. */
const pick = (name, value, words) => {
  const picked = value.split(",");
  for (const word of picked) {
    assert.ok(words.includes(word), `--${name} is one of ${words.join(", ")}, not ${word}`);
  }
  return picked;
};

const { values: options } = parseArgs({
  options: {
    gpu: { type: "string" },
    graphics: { type: "string", default: "webgpu,webgl" },
    only: { type: "string", default: "pictures,life,interface" },
    scenes: { type: "string", default: "" },
  },
});
const only = pick("only", options.only, ["pictures", "life", "interface", "speed"]);
const isSpeed = only.includes("speed");
assert.ok(!isSpeed || only.length === 1, "nothing else may run while speed is measured");
const hasEngine = only.includes("pictures") || only.includes("life");
const onMac = isSpeed ? "hardware" : `hardware,software${hasEngine ? ",safari" : ""}`;
const isMac = process.platform === "darwin";
const gpus = pick("gpu", options.gpu ?? (isMac ? onMac : "software"), Object.keys(GPUS));
assert.ok(isMac || gpus.join() === "software", "only software draws here: the others need a Mac");
assert.ok(hasEngine || !gpus.includes("safari"), "nobody drives the interface in Safari's engine");
const graphics = pick("graphics", options.graphics, ["webgpu", "webgl"]);
const wheres = gpus.flatMap((gpu) => graphics.map((one) => `${gpu} ${one}`));

// Playwright ends all browsers when this process ends. Without this it would close them one by
// one first, and the checks would go on meanwhile and fail.
for (const signal of ["SIGINT", "SIGTERM", "SIGHUP"]) {
  process.on(signal, () => process.exit(128 + os.constants.signals[signal]));
}

await fs.rm(path.join(OUT, "wrong"), { recursive: true, force: true });
await fs.mkdir(path.join(OUT, "wrong"), { recursive: true });
await fs.mkdir(SCENES);
await buildFor(only, gpus);
if (only.includes("interface")) await startMock();
await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));

if (isSpeed) {
  await measureAll(wheres);
} else {
  const hasScenes = only.some((part) => part !== "interface");
  const scenes = hasScenes
    ? JSON.parse(await fs.readFile(path.join(SCENES, "scenes.json"), "utf8"))
    : [];
  const [slice] = pickScenes(scenes, hasScenes ? [SLICE] : []);
  const wanted = (kind, all) =>
    only.includes(kind) ? all.filter(({ name }) => name.includes(options.scenes)) : [];
  const pictures = wanted("pictures", scenes);
  const others = [
    ...wanted("pictures", SCREENS),
    ...wanted("life", LIFE),
    ...wanted("interface", INTERFACE),
  ];
  const count = pictures.length + others.length;
  assert.ok(count > 0, `no scene and no check has "${options.scenes}" in its name`);
  // Where this fails nothing else is tried.
  const first = hasScenes ? FIRST : INTERFACE[0];
  const isRight = await Promise.all(wheres.map((where) => visitFor(first, where, scenes, slice)()));
  const places = wheres.filter((_, i) => isRight[i]);
  const tasksFor = (checks) =>
    checks.flatMap((one) => {
      if (one === first) return [];
      const suited = places.filter(
        (where) =>
          isSafari(where) === Boolean(one.isForSafari) && where.endsWith(one.graphics ?? ""),
      );
      const here = one.isOnce ? suited.slice(0, 1) : suited;
      return here.map((where) => visitFor(one, where, scenes, slice));
    });
  const together = others.filter(({ isAlone }) => !isAlone);
  await Promise.all([
    // Not all at once either: also those that only wait have to open a GPU first.
    atMost(BROWSERS, tasksFor(together.filter(({ isLong }) => isLong))),
    atMost(BROWSERS, [
      ...places.flatMap((where) => drawAll(where, pictures)),
      ...tasksFor(together.filter(({ isLong }) => !isLong)),
    ]),
  ]);
  await atMost(1, tasksFor(others.filter(({ isAlone }) => isAlone)));
  const rows = [FIRST, { name: "pictures" }, ...SCREENS, ...LIFE, ...INTERFACE];
  printTable(
    rows.map(({ name }) => name),
    wheres,
  );
  printKnown();
  console.log(`${results.length} checks in ${Math.round(performance.now() / 1000)} s`);
  process.exitCode = results.some(({ error, isKnown }) => error && !isKnown) ? 1 : 0;
}
// Also ends browsers that did not answer.
process.exit();
