/** A video that somebody has uploaded, in the viewer and in the player of the browser. */
import assert from "node:assert/strict";

import { fromPng } from "../png.mjs";
import { colorAt, TIMES, WATCHED } from "../watched.mjs";
import { expectSoon, goTo, until } from "./app.mjs";
import { RECORDING } from "./files.mjs";
import { pointAt, type, watchTimes } from "./hands.mjs";
import { linesIn, stageOn } from "./screen.mjs";
import { firstSight, pointOf } from "./sight.mjs";

const [VIDEO] = WATCHED;
/** So many of 255 levels a colour may be away. Videos are packed with losses. */
const AWAY = 16;
/** Places in the picture that are looked at, as columns and rows. */
const PLACES = Array.from({ length: 15 * 10 }, (_, i) => [6 * (i % 15) + 2, 6 * Math.floor(i / 15) + 2]);

/** The first place where the screen does not show this picture of the video. */
const faultOn = async (visitor, time) => {
  const stage = await stageOn(visitor);
  if (stage.tiles.length === 0) return "there is no picture";
  const { pixels, width } = fromPng(await visitor.page.screenshot());
  const sight = firstSight(RECORDING);
  let seen = 0;
  for (const [x, y] of PLACES) {
    const wanted = colorAt(VIDEO, time, [x, y]);
    const [right, down] = pointOf(sight, stage, 2, [x, y, 0]).map((edge) => Math.floor(edge * stage.ratio));
    const isHidden = stage.covers.some(
      (box) => right >= box.x && down >= box.y && right <= box.x + box.width && down <= box.y + box.height,
    );
    if (!wanted || isHidden) continue;
    const at = 4 * (down * width + right);
    const found = [...pixels.subarray(at, at + 3)];
    const isRight = found.every((value, i) => Math.abs(value - wanted[i]) <= AWAY);
    if (!isRight) return `${found} at ${x}, ${y}, and not ${wanted.map(Math.round)}`;
    seen += 1;
  }
  return seen > 100 ? null : `only ${seen} places can be seen`;
};

/** Waits until the screen shows this picture, and the panel says which one it is. */
const expectPicture = async (visitor, time) => {
  const fault = await until(visitor, () => faultOn(visitor, time), (fault) => fault === null);
  assert.equal(fault, null, `picture ${time + 1}: ${fault}`);
  const { words } = await stageOn(visitor);
  const since = `${(time / 10).toFixed(2)} s`;
  assert.deepEqual(words.fields, {
    Time: [String(time + 1), `${time + 1} of ${TIMES}, ${since}`],
  });
};

/** The mock server has no small picture of the video, which the player shows until it is loaded. */
const NO_POSTER = /404 \(Not Found\)/;
const player = ({ page }) => page.getByRole("region", { name: "Video player" });

export const WATCHING = [
  {
    name: "a recording is gone through picture by picture, forwards and backwards",
    async run(visitor) {
      const { page } = visitor;
      await goTo(visitor, RECORDING);
      await expectPicture(visitor, 0);
      const title = [RECORDING.name, "Video · 90 × 62 px · 977 KB", "2D", "Metadata"];
      const head = async () => (await linesIn(visitor, ".viewer-workspace")).slice(0, title.length);
      await expectSoon(visitor, head, title);
      for (const time of [1, 2, 3]) {
        await page.keyboard.press("ArrowRight");
        await expectPicture(visitor, time);
      }
      await page.keyboard.press("ArrowLeft");
      await expectPicture(visitor, 2);
      await type(visitor, "Time", TIMES);
      await expectPicture(visitor, TIMES - 1);
      await type(visitor, "Time", 13);
      await expectPicture(visitor, 12);
      // What is read is what was decoded.
      await pointAt(visitor, firstSight(RECORDING), 2, [40, 24, 0]);
      const read = async () => (await stageOn(visitor)).words.reading;
      const reading = await until(visitor, read, (words) => /^40, 24 px( \d+){3}$/.test(words));
      const values = reading.split(" ").slice(-3).map(Number);
      const wanted = colorAt(VIDEO, 12, [40, 24]);
      const isRight = values.every((value, i) => Math.abs(value - wanted[i]) <= AWAY);
      assert.ok(values.length === 3 && isRight, `${reading}, and not ${wanted}`);
    },
  },
  {
    name: "a recording plays as fast as it was taken, and leaves nothing out",
    async run(visitor) {
      const { page } = visitor;
      await goTo(visitor, RECORDING);
      await expectPicture(visitor, 0);
      await page.evaluate(watchTimes);
      await page.keyboard.press("Space");
      const read = () => page.evaluate(() => window.times);
      const shown = await until(visitor, read, (found) => found.length > TIMES + 5);
      await page.keyboard.press("Space");
      await page.getByRole("button", { name: "Time, play" }).waitFor();
      assert.ok(shown.length > TIMES + 5, `it only came to ${shown.length}`);
      for (const [place, { time }] of shown.entries()) {
        assert.equal(time, (place % TIMES) + 1, `one was left out: ${shown.map((it) => it.time)}`);
      }
      // A slow machine takes longer, but nothing may be faster. The first one began when Space was
      // pressed.
      const [first, last] = [shown[1], shown.at(-1)];
      const pace = (last.now - first.now) / (shown.length - 2);
      assert.ok(pace > 95, `a picture stays for ${pace} ms, and not for 100`);
      // If the last one was only asked for, this is the one before.
      await expectPicture(visitor, (await read()).at(-1).time - 1);
    },
  },
  {
    name: "a recording with sound opens in the player, and each of the two leads to the other",
    complaints: NO_POSTER,
    async run(visitor) {
      const { page } = visitor;
      visitor.answer = ({ give }) =>
        give({ lens: { supported: true, format: "video", has_sound: true } });
      await goTo(visitor, RECORDING);
      const loaded = () => page.locator("video").evaluate(({ videoWidth }) => videoWidth);
      await player(visitor).waitFor();
      await until(visitor, loaded, (width) => width === 90);
      const steps = page.getByRole("button", { name: "Step through frames" });
      await steps.click();
      await expectPicture(visitor, 0);
      assert.equal(await player(visitor).count(), 0, "both are there");
      await page.getByRole("button", { name: "More actions" }).click();
      await page.getByRole("menuitem", { name: "Use the player" }).click();
      await player(visitor).waitFor();
      await expectSoon(visitor, () => steps.evaluate((it) => it === document.activeElement), true);
      assert.equal(await page.locator(".lens-shell").count(), 0, "both are there");
    },
  },
  {
    name: "a recording that this browser does not decode opens in the player, and nothing is said",
    // The reason is written down for whoever looks for it.
    complaints: /404 \(Not Found\)|LensRefusedError/,
    async run(visitor) {
      const { page } = visitor;
      const strange = JSON.parse(await RECORDING.document());
      strange.ultra.video.codec = "made.up";
      visitor.answer = ({ part, response, give }) =>
        part === "lens"
          ? response
              .writeHead(200, { "Content-Type": "application/json" })
              .end(JSON.stringify(strange))
          : give();
      await goTo(visitor, RECORDING);
      await player(visitor).waitFor();
      assert.equal(await page.getByRole("button", { name: "Step through frames" }).count(), 0);
      assert.equal(await page.getByRole("alert").count(), 0);
    },
  },
];
