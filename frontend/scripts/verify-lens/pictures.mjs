/** The scenes of the test kit, and whether what is drawn is the picture of one. */
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import path from "node:path";

import { expectOneCanvas, faultsOf } from "./browsers.mjs";
import { OUT, SCENES } from "./places.mjs";
import { fromPng, toPng } from "./png.mjs";
import { publish } from "./server.mjs";

export const fileOf = ({ name }) => ({
  document: () => fs.readFile(path.join(SCENES, name, "document.json")),
  chunk: (inStore) => fs.readFile(path.join(SCENES, name, "store", inStore)).catch(() => null),
});
export const expectedOf = ({ name }) => fs.readFile(path.join(SCENES, name, "expected.rgba"));

/** Small, exact, and in several chunks. */
export const SLICE = "slice-u8-nearest";
/** The chunk at its top left. */
export const CORNER = "0/c/0/0/0/0/0";

/** The scenes with these names. None may be missing, or a check would be about nothing. */
export const pickScenes = (scenes, names) =>
  names.map((name) => {
    const scene = scenes.find((one) => one.name === name);
    assert.ok(scene, `there is no scene ${name}`);
    return scene;
  });

/** How much two pictures differ, and whether that is too much. The same rule as in
 * `lens-testkit/src/compare.rs`. */
export const difference = (expected, actual, tolerance) => {
  assert.equal(actual.length, expected.length, "the picture has another size");
  let [outliers, worst, sum] = [0, 0, 0];
  const isSame = (at) => expected[at] === actual[at];
  for (let pixel = 0; pixel < expected.length; pixel += 4) {
    // Nearly all are.
    if (isSame(pixel) && isSame(pixel + 1) && isSame(pixel + 2) && isSame(pixel + 3)) continue;
    let most = 0;
    for (let component = 0; component < 4; component += 1) {
      const d = Math.abs(expected[pixel + component] - actual[pixel + component]);
      if (component < 3) sum += d;
      most = Math.max(most, d);
    }
    if (most > tolerance.limit) outliers += 1;
    worst = Math.max(worst, most);
  }
  const pixels = expected.length / 4;
  const mean = sum / (pixels * 3);
  const isRight = outliers / pixels <= tolerance.outliers && mean <= tolerance.mean;
  return { isRight, outliers, worst, pixels, mean };
};

/** Where two pictures differ by more than `limit`, in words. */
const placesOf = (expected, actual, limit, width) => {
  const [low, high] = [[Infinity, Infinity], [-1, -1]];
  for (let at = 0; at < expected.length; at += 1) {
    if (Math.abs(expected[at] - actual[at]) <= limit) continue;
    const pixel = Math.floor(at / 4);
    for (const [i, place] of [pixel % width, Math.floor(pixel / width)].entries()) {
      low[i] = Math.min(low[i], place);
      high[i] = Math.max(high[i], place);
    }
  }
  return high[0] < 0 ? "" : `, between (${low.join()}) and (${high.join()})`;
};

/** Fails, and leaves pictures to look at, if `actual` is not the picture of the scene. */
export const compare = async ({ where }, title, scene, actual, expected) => {
  const right = expected ?? (await expectedOf(scene));
  const found = difference(right, actual, scene.tolerance);
  if (found.isRight) return;
  const enlarged = Uint8Array.from(right, (value, i) => {
    const d = Math.abs(value - actual[i]);
    return i % 4 === 3 ? 255 : d && Math.min(Math.max(d * 20, 60), 255);
  });
  const name = `${where} ${title}`.replaceAll(/\W+/g, "-");
  const pictures = { expected: right, actual, difference: enlarged };
  for (const [kind, pixels] of Object.entries(pictures)) {
    const file = path.join(OUT, "wrong", `${name}-${kind}.png`);
    await fs.writeFile(file, toPng(pixels, scene.stage.size[0]));
  }
  const { limit } = scene.tolerance;
  const places = placesOf(right, actual, limit, scene.stage.size[0]);
  assert.fail(
    `${found.outliers} of ${found.pixels} pixels differ by more than ${limit}${places}, the worst ` +
      `by ${found.worst}, on average by ${found.mean.toFixed(4)}: .tmp/lens/wrong/${name}-*.png`,
  );
};

/** Opens a file and shows it as the scene says. Does not wait for the picture. */
export const show = ({ place }, scene, address = publish(fileOf(scene))) =>
  place.evaluate(
    async (place, [address, scene]) => {
      await place.open(address);
      place.show(scene);
    },
    [address, scene],
  );

/** Waits until the exact picture is there. */
export const takePicture = async ({ place, patienceMs }) => {
  const taken = await place.evaluate(async (place, ms) => {
    const report = await place.rest(ms);
    return { report, ...(await place.engine.capture()) };
  }, patienceMs);
  assert.equal(taken.isUnfinished, false, "the exact picture is marked as unfinished");
  return taken;
};

/** Waits until the exact picture is there and compares it. Returns the report about it. */
export const expectPicture = async (visitor, title, scene, expected) => {
  const { report, pixels } = await takePicture(visitor);
  await compare(visitor, title, scene, pixels, expected);
  return report;
};

export const drawScene = async (visitor, scene) => {
  await show(visitor, scene);
  const { report, pixels } = await takePicture(visitor);
  const { errors, complaints } = visitor;
  assert.deepEqual([...(await faultsOf(visitor)), ...errors, ...complaints], []);
  assert.equal(report.viewports[0].detail.level, scene.level, "it is another level");
  assert.deepEqual(report.ignored, []);
  await compare(visitor, scene.name, scene, pixels);
};

/** What people see, which the engine cannot know. */
export const screenOf = async ({ page }, { stage: { size, pixelRatio } }) => {
  const [width, height] = size.map((edge) => edge / pixelRatio);
  return fromPng(await page.screenshot({ clip: { x: 0, y: 0, width, height } })).pixels;
};

export const expectScreen = async (visitor, title, scene, expected) => {
  const right = expected ?? (await expectedOf(scene));
  // After a crash the previous canvas covers the new one for a moment.
  await expectOneCanvas(visitor);
  const end = performance.now() + visitor.patienceMs;
  // The browser puts a picture on the screen a moment after it was drawn.
  while (performance.now() < end) {
    const { isRight } = difference(right, await screenOf(visitor, scene), scene.tolerance);
    if (isRight) return;
  }
  await compare(visitor, title, scene, await screenOf(visitor, scene), right);
};

/** The picture comes back, and until then there is something to see: the old picture, or a
 * preview of the new one. */
export const expectNoGap = async (visitor, title, scene) => {
  let isBack = false;
  const back = expectPicture(visitor, title, scene).finally(() => {
    isBack = true;
  });
  const watch = async () => {
    while (!isBack) {
      const colours = new Set(new Uint32Array((await screenOf(visitor, scene)).buffer));
      assert.ok(colours.size > 50, "the screen was empty for a moment");
    }
  };
  await Promise.all([back, watch()]);
};

/** One scene for everything that is drawn in its own way. */
const ON_SCREEN = ["slice-u8-nearest", "eight-channels-added", "labels-u32", "maximum-tilted"];

/** A picture four times, in two rows. */
const fourOf = (picture, width) => {
  const rows = Array.from({ length: picture.length / width / 4 }, (_, y) =>
    picture.subarray(y * width * 4, (y + 1) * width * 4),
  );
  const half = rows.flatMap((row) => [row, row]);
  return Buffer.concat([...half, ...half]);
};

const canvasAt = (ratio) => ({
  name: `the canvas itself, on a screen of ${ratio} : 1`,
  ratio,
  async run(visitor, scenes) {
    for (const scene of pickScenes(scenes, ON_SCREEN)) {
      // The same pixels. Only what is counted in CSS pixels changes.
      const { stage, camera } = scene;
      const viewports = stage.viewports.map(({ width, height, ...rest }) => {
        return { ...rest, width: width / ratio, height: height / ratio };
      });
      const seen = {
        ...scene,
        stage: { ...stage, pixelRatio: ratio, viewports },
        camera: { ...camera, scale: camera.scale * ratio },
      };
      await show(visitor, seen);
      await expectPicture(visitor, `${scene.name} ${ratio}`, seen);
      await expectScreen(visitor, `${scene.name} ${ratio} screen`, seen);
    }
  },
});

const fourPictures = {
  name: "four pictures on one canvas",
  async run(visitor, scenes) {
    for (const scene of pickScenes(scenes, ON_SCREEN)) {
      const { stage } = scene;
      const [viewport] = stage.viewports;
      const { width, height } = viewport;
      const corners = [[0, 0], [width, 0], [0, height], [width, height]];
      const viewports = corners.map(([x, y], i) => ({ ...viewport, id: i + 1, x, y }));
      // All slices have one camera, and so do all volumes.
      const four = { ...scene, stage: { ...stage, size: [2 * width, 2 * height], viewports } };
      const expected = fourOf(await expectedOf(scene), width);
      await show(visitor, four);
      await expectPicture(visitor, `${scene.name} four times`, four, expected);
      await expectScreen(visitor, `${scene.name} four times screen`, four, expected);
    }
  },
};

export const SCREENS = [canvasAt(1), canvasAt(2), fourPictures];

/** Where not even this is right, nothing else is tried. It would take hours to fail. */
export const FIRST = {
  name: "a first picture",
  async run(visitor, scenes, scene) {
    await show(visitor, scene);
    await takePicture(visitor);
    // An engine that has lost its GPU goes on with WebGL2, and the picture is right.
    assert.deepEqual(await faultsOf(visitor), []);
  },
};
