/** What somebody takes along. */
import assert from "node:assert/strict";
import fs from "node:fs/promises";

import { compare } from "../pictures.mjs";
import { fromPng } from "../png.mjs";
import { goTo, until } from "./app.mjs";
import { CELLS, SCREEN } from "./files.mjs";
import { chooseView, drag, inPixel, open, pointAt, type } from "./hands.mjs";
import { correct, expectSight, stageOn } from "./screen.mjs";
import { loseChannels } from "./server.mjs";
import { pixelsOf, pointOf, zoomed } from "./sight.mjs";

const offer = ({ page }, name) => page.getByRole("menuitem", { name, exact: true });

/** What has come into the clipboard. */
const nextCopy = async (visitor, action) => {
  const read = () => visitor.page.evaluate(() => window.copied.splice(0));
  await action();
  const [copy] = await until(visitor, read, (all) => all.length > 0);
  assert.ok(copy, "nothing was copied");
  return { type: copy.type, body: Buffer.from(copy.bytes) };
};

/** The interface waits so long for the exact picture, and then copies what is there. */
const COPY_MS = 5000;

/** The exact picture, as somebody copies it. A browser that draws in software may need longer for
 * a new program than the interface waits. Then it is copied again. */
export const copyPicture = async (visitor) => {
  const copy = async () => {
    const began = performance.now();
    await visitor.page.locator("[data-tile]").first().click({ button: "right" });
    const { body } = await nextCopy(visitor, () => offer(visitor, "Copy picture").click());
    return { body, isExact: performance.now() - began < COPY_MS };
  };
  const { body } = await until(visitor, copy, ({ isExact }) => isExact);
  return fromPng(body);
};

/** Lays a picture of the stage where the stage is. */
export const inPlace = (screen, stage, picture) => {
  const pixels = Uint8Array.from(screen.pixels);
  const [left, top] = pixelsOf(stage.tiles[0], stage).first;
  for (let line = 0; line < picture.height; line += 1) {
    const from = 4 * line * picture.width;
    const to = 4 * ((top + line) * screen.width + left);
    pixels.set(picture.pixels.subarray(from, from + 4 * picture.width), to);
  }
  return { ...screen, pixels };
};

/** How much a part of two pictures differs on average. */
const differenceIn = ({ x, y, width, height }, one, other) => {
  let [sum, count] = [0, 0];
  for (let line = Math.ceil(y); line < Math.floor(y + height); line += 1) {
    const from = 4 * (line * one.width + Math.ceil(x));
    for (let at = from; at < from + 4 * Math.floor(width - 1); at += 1) {
      sum += Math.abs(one.pixels[at] - other.pixels[at]);
      count += 1;
    }
  }
  return sum / count;
};

export const COPIES = [
  {
    name: "a picture that is copied or saved is what is seen, and so are the numbers",
    isOnce: true,
    async run(visitor) {
      const { page } = visitor;
      let sight = await open(visitor, this.name, CELLS);
      await type(visitor, "Slice", 4);
      await type(visitor, "Time", 3);
      sight = { ...sight, point: sight.point.with(2, 3), time: 2 };
      let stage = await stageOn(visitor);
      const [tile] = stage.tiles;
      await page.getByRole("button", { name: "Zoom in" }).click();
      const middle = [tile.x + tile.width / 2, tile.y + tile.height / 2];
      sight = zoomed(sight, stage, 2, 1.25, middle);
      // A line is measured in the slice that is seen.
      await expectSight(visitor, this.name, sight);
      await page.getByRole("switch", { name: "Measure" }).click();
      const ends = [[9, 5, 3], [16, 5, 3]].map((place) => inPixel(pointOf(sight, stage, 2, place)));
      await drag(visitor, ...ends);
      sight = await pointAt(visitor, sight, 2, [7, 11, 3]);
      await expectSight(visitor, this.name, sight);
      stage = await stageOn(visitor);
      const screen = fromPng(await page.screenshot());

      const choose = async (name) => {
        await page.mouse.click(...sight.pointer, { button: "right" });
        await offer(visitor, name).click();
      };
      const words = await nextCopy(visitor, () => choose("Copy position and value"));
      const values = CELLS.channels.map(({ name }, channel) => {
        return `${name} (c ${channel}) ${CELLS.codeAt([7, 11, 3], channel, 2)}`;
      });
      const line = ["x 7, y 11, z 3, t 2 (from 0)", CELLS.positionText([7, 11, 3]), ...values];
      assert.equal(words.body.toString(), line.join(" · "));

      const expectPicture = async (what, file) => {
        const picture = fromPng(file);
        const size = [tile.width, tile.height];
        assert.deepEqual([picture.width, picture.height], size, what);
        const actual = inPlace(screen, stage, picture);
        const scene = {
          stage: { size: [screen.width, screen.height] },
          tolerance: { limit: 1, outliers: 0, mean: 1 },
        };
        const { expected } = correct(sight, stage, actual);
        await compare(visitor, `${this.name}, ${what}`, scene, actual.pixels, expected);
        // What lies on it has to be in it, too.
        const [[left, line], [right]] = ends;
        const parts = {
          scale: await page.locator(".viewer-scale-bar").boundingBox(),
          line: { x: left + 10, y: line - 2, width: right - left - 20, height: 4 },
          length: await page.locator(".lens-length").boundingBox(),
        };
        for (const [part, box] of Object.entries(parts)) {
          assert.ok(differenceIn(box, screen, actual) < 10, `${what}: the ${part} is another`);
        }
      };
      const copy = await nextCopy(visitor, () => choose("Copy picture"));
      assert.equal(copy.type, "image/png");
      await expectPicture("copied", copy.body);
      const [download] = await Promise.all([page.waitForEvent("download"), choose("Save picture")]);
      assert.equal(download.suggestedFilename(), "cells-xy-4-time-3.png");
      await expectPicture("saved", await fs.readFile(await download.path()));
    },
  },
  {
    name: "so are the words, also where they are higher than the room for them",
    isOnce: true,
    // A small phone, between the bars of its browser.
    screen: [375, 553],
    isTouch: true,
    complaints: /Failed to load resource/,
    async run(visitor) {
      const { page } = visitor;
      visitor.answer = loseChannels([0, 1], 500);
      await goTo(visitor, SCREEN);
      await chooseView(visitor, "Slices");
      const words = page.locator(".lens-words span", { hasText: "couldn’t be loaded" });
      await words.waitFor();
      const picture = await copyPicture(visitor);
      await page.locator(".lens-stage").scrollIntoViewIfNeeded();
      const box = await words.boundingBox();
      const room = await page.locator(".lens-legend").boundingBox();
      assert.ok(box.y < room.y, `there is room for them: ${box.y} is below ${room.y}`);
      const label = await page.locator(".lens-label", { hasText: "YZ" }).boundingBox();
      const isBeside = label.y + label.height < box.y || label.x + label.width < box.x;
      assert.ok(!isBeside, "they do not lie on the name of a slice");
      const screen = fromPng(await page.screenshot());
      const copied = inPlace(screen, await stageOn(visitor), picture);
      // A canvas may round the place of a line in another way than the page.
      for (const [what, place] of Object.entries({ words: box, "name under them": label })) {
        const difference = differenceIn(place, screen, copied);
        assert.ok(difference < 20, `${what}: they differ by ${difference}`);
      }
    },
  },
];
