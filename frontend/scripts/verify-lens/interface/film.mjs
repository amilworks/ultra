/** What is seen for a moment only. */
import assert from "node:assert/strict";
import { setTimeout as pause } from "node:timers/promises";

import { renderer } from "../browsers.mjs";
import { compare, difference } from "../pictures.mjs";
import { fromPng } from "../png.mjs";
import { goTo, heldBack, until } from "./app.mjs";
import { CELLS, MASKS, MITOSIS, PHOTO, PLATE, STORE, YEAST } from "./files.mjs";
import { chooseFile, open } from "./hands.mjs";
import { correct, expectSight, stageOn, windowOn } from "./screen.mjs";
import { firstSight, pointOf } from "./sight.mjs";

/** So long the stage keeps the picture of a file until the next one of it is there. */
const KEPT_MS = 250;

/** Does something, and returns every picture that the screen has shown meanwhile, and when. A page
 * that is `slowed` leaves more of them between two steps of its work. */
const film = async (visitor, action, slowed = 1) => {
  const { context, page } = visitor;
  const session = await context.newCDPSession(page);
  await session.send("Emulation.setCPUThrottlingRate", { rate: slowed });
  const frames = [];
  session.on("Page.screencastFrame", ({ data, metadata, sessionId }) => {
    frames.push({ png: Buffer.from(data, "base64"), time: 1000 * metadata.timestamp });
    session.send("Page.screencastFrameAck", { sessionId }).catch(() => {});
  });
  await session.send("Page.startScreencast", { format: "png", everyNthFrame: 1 });
  await action();
  // The picture that has ended the action may still be on its way. It is there once a later one is,
  // and a screenshot brings one.
  const ended = Date.now();
  const newest = async () => {
    await page.screenshot();
    return frames.at(-1)?.time;
  };
  await until(visitor, newest, (time) => time >= ended);
  await session.detach();
  assert.ok(frames.length > 0, "there is no film");
  return frames.map(({ png, time }) => ({ ...fromPng(png), time }));
};

/** Which file is in the picture: only `YEAST` has as much red as green everywhere. Everything
 * around the files is gray, and what fades in over them mixes with it. */
const pictureOn = ({ pixels, width }, box) => {
  let file = null;
  for (let y = Math.ceil(box.y); y < box.y + box.height; y += 3) {
    for (let x = Math.ceil(box.x); x < box.x + box.width; x += 3) {
      const at = 4 * (y * width + x);
      const [red, green, blue] = [pixels[at], pixels[at + 1], pixels[at + 2]];
      if (Math.abs(red - green) > 24) return CELLS;
      if (red - blue > 24) file = YEAST;
    }
  }
  return file;
};

/** The left and the right edge of a part of a picture, and how many lines it has. */
const partOf = ({ x, width, height }) => [x, x + width].map(Math.round).concat(Math.floor(height));

/** All pixels in a part of a picture. */
const pixelsIn = ({ pixels, width }, box) => {
  const [left, right, count] = partOf(box);
  const lines = Array.from({ length: count }, (_, i) => {
    const line = (Math.round(box.y) + i) * width;
    return pixels.subarray(4 * (line + left), 4 * (line + right));
  });
  return Buffer.concat(lines);
};

/** Fails, and leaves pictures to look at, if a part of a picture is not as it should be. */
const compareIn = (box, visitor, title, tolerance, actual, expected) => {
  const [left, right, count] = partOf(box);
  const scene = { stage: { size: [right - left, count] }, tolerance };
  return compare(visitor, title, scene, actual, expected);
};

/** The part of a stage with the slice in it. Below it "Loading" may stand for a moment. */
const sliceBox = (sight, stage) => {
  const [tile] = stage.tiles;
  const [axis] = sight.file.slices[tile.across].down;
  const [top, bottom] = [-0.5, sight.file.size[axis] - 0.5].map(
    (edge) => pointOf(sight, stage, tile.across, sight.point.with(axis, edge))[1],
  );
  return { ...tile, y: top, height: bottom - top };
};

/** The renderer has something else to do for a moment, such as a program. */
const occupyRenderer = (visitor) =>
  renderer(visitor).evaluate(() => {
    setTimeout(() => {
      const end = performance.now() + 500;
      while (performance.now() < end);
    });
  });

/** The server does not describe any file as labels yet. `samples` are those it was asked for. */
const holdLabels = (visitor) => {
  const labels = { ...heldBack(), samples: [] };
  visitor.answer = async ({ part, request, give }) => {
    if (part.includes("/c/")) labels.samples.push(part);
    if (request.url.includes("semantics=labels")) {
      labels.isAsked = true;
      await labels.wait;
    }
    return give();
  };
  return labels;
};

/** Waits until the renderer has done everything that it was told. */
const untilFree = (visitor) =>
  renderer(visitor).evaluate(() => new Promise((resolve) => setTimeout(resolve)));

/** The sizes of the stage that the renderer is told while something is done. */
const sizesTold = async (visitor, action) => {
  const worker = renderer(visitor);
  await worker.evaluate(() => {
    if (!self.sizes) {
      self.addEventListener("message", ({ data }) => {
        if (data.kind === "stage") self.sizes.push(data.stage.size);
      });
    }
    self.sizes = [];
  });
  await action();
  return worker.evaluate(() => self.sizes);
};

/** For a name on the screen and the same one in a film. Another name is off by far more. */
const SAME_NAME = { limit: 24, outliers: 0, mean: 24 };

/** Opens two files. `learnName` keeps what the screen shows of a name, and `expectOwnNames` fails
 * if a film shows a file under another one. */
const openTwo = async (visitor, title) => {
  const { page } = visitor;
  await open(visitor, title, CELLS, YEAST);
  const { tiles } = await stageOn(visitor);
  const box = await page.getByRole("heading", { level: 1 }).boundingBox();
  const names = new Map();
  const learnName = async (file) =>
    names.set(file, pixelsIn(fromPng(await page.screenshot()), box));
  await learnName(CELLS);
  const expectOwnNames = async (frames) => {
    const seen = new Set();
    for (const [number, frame] of frames.entries()) {
      const file = pictureOn(frame, tiles[0]);
      if (!file) continue;
      seen.add(file);
      const place = `picture ${number} of ${frames.length}`;
      const name = pixelsIn(frame, box);
      for (const [other, its] of names) {
        const isOther = other !== file && difference(its, name, SAME_NAME).isRight;
        assert.ok(!isOther, `${file.name} is seen under the name of ${other.name} in ${place}`);
      }
      const words = `${file.name} under its name, ${place}`;
      await compareIn(box, visitor, words, SAME_NAME, name, names.get(file));
    }
    assert.equal(seen.size, 2, "the film shows only one file");
  };
  return { learnName, expectOwnNames };
};

const EXACT = { limit: 1, outliers: 0, mean: 1 };
/** For a picture in its place that was drawn in a hurry. On a slow computer that is with a fifth of
 * the pixels along each side, and off by 2. A picture of another size is off by 25. */
const HURRIED = { limit: 1, outliers: 1, mean: 6 };

/** How much two rows of numbers go up and down together, at most 1. If one goes up where the other
 * goes down, it is negative. */
const likeness = (one, other) => {
  const swings = (row) => {
    const mean = row.reduce((sum, value) => sum + value, 0) / row.length;
    return row.map((value) => value - mean);
  };
  const product = (x, y) => x.reduce((sum, value, i) => sum + value * y[i], 0);
  const [x, y] = [swings(one), swings(other)];
  return product(x, y) / Math.sqrt(product(x, x) * product(y, y));
};

const isBlackIn = (pixels) => (at) => Math.max(...pixels.subarray(at, at + 3)) < 16;

/** Whether cells are seen in whatever colours: between them it is black. */
const hasCells = (actual, expected) => {
  const pixels = Array.from({ length: expected.length / 4 }, (_, pixel) => 4 * pixel);
  const between = pixels.filter(isBlackIn(expected));
  return between.filter(isBlackIn(actual)).length > between.length / 2;
};

/** Whether `YEAST` is seen in whatever colours: one of the three goes up and down as the red of the
 * right picture does, or against it, or most of its place is black. That is also the ground of a
 * volume, which is not quite 0. Samples that have not arrived are gray. */
const isDrawn = (actual, expected) => {
  const places = [];
  for (let at = 0; at < expected.length; at += 4 * 7) {
    if (expected[at] - expected[at + 2] > 8) places.push(at);
  }
  const right = places.map((at) => expected[at]);
  const isLike = (color) => {
    const seen = places.map((at) => actual[at + color]);
    return Math.abs(likeness(seen, right)) > 0.5;
  };
  const black = places.filter(isBlackIn(actual));
  return black.length > places.length / 2 || [0, 1, 2].some(isLike);
};

/** Fails if a film shows `YEAST`, or cells as labels, in another way than it stays, or never. */
const expectOneSight = async (visitor, title, frames, tolerance, sight = firstSight(YEAST)) => {
  const stage = await stageOn(visitor);
  const box = sliceBox(sight, stage);
  let seen = 0;
  for (const frame of frames) {
    const right = { ...frame, pixels: correct(sight, stage, frame).expected };
    const [actual, expected] = [frame, right].map((one) => pixelsIn(one, box));
    const isSeen = sight.isLabels
      ? hasCells(actual, expected)
      : pictureOn(frame, box) === YEAST || isDrawn(actual, expected);
    if (!isSeen) continue;
    seen += 1;
    await compareIn(box, visitor, title, tolerance, actual, expected);
  }
  assert.ok(seen > 0, `the film never shows ${sight.file.name}`);
};

export const FILM = [
  {
    name: "the first picture that is seen is the right one",
    async run(visitor) {
      const { page } = visitor;
      for (let round = 1; round <= 4; round += 1) {
        await page.goto("about:blank");
        const frames = await film(visitor, () => open(visitor, this.name, YEAST), 4);
        await expectOneSight(visitor, this.name, frames, EXACT);
      }
    },
  },
  {
    name: "a file that is called like labels is never seen in grays, unless somebody wants them",
    isOnce: true,
    async run(visitor) {
      const { page } = visitor;
      const labels = holdLabels(visitor);
      const sight = { ...firstSight(MASKS), isLabels: true };
      const next = async () => {
        await goTo(visitor, MASKS, PHOTO);
        assert.ok(await until(visitor, () => labels.isAsked, Boolean), "nobody asks for labels");
        // The film has what a picture of the screen shows.
        await page.screenshot();
        labels.release();
        await expectSight(visitor, this.name, sight);
      };
      await expectOneSight(visitor, this.name, await film(visitor, next, 4), EXACT, sight);
      // The second time they are in the cache of the browser.
      assert.deepEqual(labels.samples, ["0/c/0/0/0/0/0"]);
      await page.getByRole("combobox", { name: "Colors" }).click();
      await page.getByRole("option", { name: "Gray" }).click();
      const inGrays = async () => ({ ...firstSight(MASKS), windows: [await windowOn(visitor)] });
      await expectSight(visitor, `${this.name}, in grays`, firstSight(MASKS), inGrays);
      await chooseFile(visitor, PHOTO);
      await expectSight(visitor, this.name, { ...firstSight(PHOTO), hasPanel: false });
      await chooseFile(visitor, MASKS);
      await expectSight(visitor, `${this.name}, back`, firstSight(MASKS), inGrays);
    },
  },
  {
    name: "the next picture of a file is not seen in grays either, if it is called like labels",
    isOnce: true,
    async run(visitor) {
      const { page } = visitor;
      const labels = holdLabels(visitor);
      await open(visitor, this.name, STORE);
      await page.locator("[data-tile]").focus();
      const sight = { ...firstSight(STORE.labels), isLabels: true };
      const next = async () => {
        await page.keyboard.press("n");
        assert.ok(await until(visitor, () => labels.isAsked, Boolean), "nobody asks for labels");
        // The stage keeps the picture before for a quarter of a second.
        await pause(600);
        labels.release();
        await expectSight(visitor, this.name, sight);
      };
      await expectOneSight(visitor, this.name, await film(visitor, next), HURRIED, sight);
    },
  },
  {
    name: "a file with a panel is seen beside it from the beginning, also after one without",
    async run(visitor) {
      await open(visitor, this.name, PHOTO, YEAST);
      const next = async () => {
        await chooseFile(visitor, YEAST);
        await expectSight(visitor, this.name, firstSight(YEAST));
      };
      for (let round = 1; round <= 4; round += 1) {
        await expectOneSight(visitor, this.name, await film(visitor, next, 4), HURRIED);
        await chooseFile(visitor, PHOTO);
        await expectSight(visitor, this.name, firstSight(PHOTO));
      }
    },
  },
  {
    name: "with one contrast for all files, the next one is seen in it from its first picture on",
    isOnce: true,
    async run(visitor) {
      const { page } = visitor;
      await open(visitor, this.name, MITOSIS, YEAST);
      await page.getByRole("switch", { name: "Same for all files" }).click();
      const sight = { ...firstSight(YEAST), windows: MITOSIS.windows };
      for (let round = 1; round <= 4; round += 1) {
        const next = async () => {
          await chooseFile(visitor, YEAST);
          await expectSight(visitor, this.name, sight);
        };
        const frames = await film(visitor, next, 4);
        await expectOneSight(visitor, this.name, frames, HURRIED, sight);
        await chooseFile(visitor, MITOSIS);
        await expectSight(visitor, this.name, firstSight(MITOSIS));
      }
    },
  },
  {
    name: "the next file is drawn for the stage that it stays on, with a panel and without",
    isOnce: true,
    async run(visitor) {
      const { page } = visitor;
      await open(visitor, this.name, PHOTO, YEAST);
      // Beside the picture is a column for the panel, or in a low and narrow window its place.
      for (const [width, height] of [[1440, 900], [667, 375]]) {
        await page.setViewportSize({ width, height });
        await expectSight(visitor, this.name, firstSight(PHOTO));
        for (const file of [YEAST, PHOTO]) {
          const sizes = await sizesTold(visitor, async () => {
            await chooseFile(visitor, file);
            await expectSight(visitor, this.name, firstSight(file));
          });
          const stage = await page.locator(".lens-stage").boundingBox();
          const title = `${file.name}, ${width} x ${height}`;
          assert.deepEqual(sizes, [[stage.width, stage.height]], title);
        }
      }
    },
  },
  {
    name: "until the next file is open, nothing is seen under its name",
    isOnce: true,
    async run(visitor) {
      const { page } = visitor;
      const { learnName, expectOwnNames } = await openTwo(visitor, this.name);
      const steps = { lens: heldBack(), store: heldBack() };
      visitor.answer = async ({ file, part, give }) => {
        const step = part === "lens" ? steps.lens : steps.store;
        if (file === YEAST && part !== "viewer") {
          step.isAsked = true;
          await step.wait;
        }
        return give();
      };
      const frames = await film(visitor, async () => {
        await occupyRenderer(visitor);
        await chooseFile(visitor, YEAST);
        for (const step of [steps.lens, steps.store]) {
          assert.ok(await until(visitor, () => step.isAsked, Boolean), "nothing was asked for");
          // The film has what a picture of the screen shows.
          await page.screenshot();
          await untilFree(visitor);
          await page.screenshot();
          step.release();
        }
        await expectSight(visitor, this.name, firstSight(YEAST));
        await learnName(YEAST);
      });
      await expectOwnNames(frames);
    },
  },
  {
    name: "from well to well the stage is never empty",
    isOnce: true,
    async run(visitor) {
      const { page } = visitor;
      await open(visitor, this.name, PLATE);
      const { tiles } = await stageOn(visitor);
      await page.locator("[data-tile]").focus();
      const presses = [];
      const frames = await film(visitor, async () => {
        const way = [["n", "B/3/0"], ["p", "B/2/0"], ["p", "A/3/0"], ["Shift+N", "A/3/1"]];
        for (const [key, path] of way) {
          presses.push(Date.now());
          await page.keyboard.press(key);
          await expectSight(visitor, `${this.name}, ${path}`, firstSight(PLATE.fieldAt(path)));
        }
      });
      // On a busy machine the next picture may take longer than the one before is kept.
      const after = ({ time }) => time - Math.max(...presses.filter((press) => press <= time));
      const kept = frames.filter((frame) => after(frame) < KEPT_MS);
      const empty = kept.filter((frame) => !pictureOn(frame, tiles[0])).map(after);
      assert.ok(kept.length > 0, "nothing was seen soon after a key");
      assert.deepEqual(empty, [], `no picture so many ms after a key, of ${kept.length} frames`);
    },
  },
  {
    name: "a picture goes with its name, also while the renderer is busy",
    isOnce: true,
    async run(visitor) {
      const { learnName, expectOwnNames } = await openTwo(visitor, this.name);
      for (const file of [YEAST, CELLS]) {
        await chooseFile(visitor, file);
        await expectSight(visitor, this.name, firstSight(file));
        await learnName(file);
      }
      const frames = await film(visitor, async () => {
        for (const file of [YEAST, CELLS]) {
          await occupyRenderer(visitor);
          await chooseFile(visitor, file);
          await expectSight(visitor, this.name, firstSight(file));
        }
      });
      await expectOwnNames(frames);
    },
  },
  {
    name: "a well goes with its name, also while the renderer is busy",
    isOnce: true,
    async run(visitor) {
      const { page } = visitor;
      await open(visitor, this.name, PLATE);
      const { tiles } = await stageOn(visitor);
      const [{ x, y, width, height }] = tiles;
      // Without what is written over it.
      const middle = { x: x + width / 4, y: y + height / 4, width: width / 2, height: height / 2 };
      const boxes = [await page.getByText("B2, field 1").boundingBox(), middle];
      const partsOf = (frame) => boxes.map((box) => pixelsIn(frame, box));
      const [name, picture] = partsOf(fromPng(await page.screenshot()));
      const samples = heldBack();
      visitor.answer = async ({ part, give }) => {
        if (part.includes("/c/")) {
          samples.isAsked = true;
          await samples.wait;
        }
        return give();
      };
      const frames = await film(visitor, async () => {
        await page.keyboard.press("n");
        // The renderer has said something about the next well, and then has no time to draw it.
        assert.ok(await until(visitor, () => samples.isAsked, Boolean), "nothing was asked for");
        await occupyRenderer(visitor);
        samples.release();
        await expectSight(visitor, this.name, firstSight(PLATE.fieldAt("B/3/0")));
      });
      const isSame = (one, other) => difference(one, other, SAME_NAME).isRight;
      const seen = frames.map(partsOf).filter(([, its]) => isSame(picture, its));
      assert.ok(seen.length > 0, "the film does not show the first well");
      const wrong = seen.filter(([its]) => !isSame(name, its)).length;
      assert.equal(wrong, 0, `${wrong} of ${frames.length} pictures show B2 under another name`);
    },
  },
];
