/** What moves by itself: on the stage, and in a video of it. */
import assert from "node:assert/strict";
import fs from "node:fs/promises";

import { endGpuProcess } from "../harm.mjs";
import { difference } from "../pictures.mjs";
import { fromPng } from "../png.mjs";
import { heldBack, until } from "./app.mjs";
import { inPlace } from "./copies.mjs";
import { CELLS } from "./files.mjs";
import { open } from "./hands.mjs";
import { correct, expectSight, stageOn } from "./screen.mjs";

/** Writes down every time that the panel shows. Runs in the page. */
const watch = () => {
  const field = document.querySelector('.lens-panel input[aria-label="Time"]');
  window.times = [];
  const look = () => {
    if (window.times.at(-1) !== Number(field.value)) window.times.push(Number(field.value));
    requestAnimationFrame(look);
  };
  look();
};

/** The pictures of a video, as this browser plays them. Runs in a page of its own. */
const picturesOf = async ({ bytes, rate }) => {
  const video = document.createElement("video");
  // A video says "seeked" before the picture of that moment is there. This says which one is.
  let [shown, hear] = [-1, () => undefined];
  const look = (_, { mediaTime }) => {
    shown = Math.round(mediaTime * rate);
    hear();
    video.requestVideoFrameCallback(look);
  };
  video.requestVideoFrameCallback(look);
  const isThere = (n) =>
    new Promise((resolve, reject) => {
      hear = () => shown === n && resolve();
      hear();
      video.addEventListener("error", () => reject(video.error), { once: true });
      setTimeout(() => reject(new Error(`picture ${n + 1} does not come`)), 60_000);
    });
  video.src = `data:video/mp4;base64,${bytes}`;
  await isThere(0);
  const { videoWidth: width, videoHeight: height, duration } = video;
  // When the GPU process ends, a canvas that lives there loses what is on it.
  const pen = new OffscreenCanvas(width, height).getContext("2d", { willReadFrequently: true });
  const pictures = [];
  for (let n = 0; n < Math.round(duration * rate); n += 1) {
    video.currentTime = (n + 0.5) / rate;
    await isThere(n);
    pen.drawImage(video, 0, 0);
    const { data } = pen.getImageData(0, 0, width, height);
    let text = "";
    for (let at = 0; at < data.length; at += 8192) {
      text += String.fromCharCode(...data.subarray(at, at + 8192));
    }
    pictures.push(btoa(text));
  }
  return { width, height, pictures };
};

/** Within seconds after the GPU process has ended, a browser may empty the canvases that are there.
 * Runs in the page. */
const watchCanvas = () => {
  const canvas = document.createElement("canvas");
  canvas.getContext("2d", { willReadFrequently: true }).fillRect(0, 0, 1, 1);
  window.emptied = new Promise((resolve) => {
    canvas.addEventListener("contextlost", resolve);
    setTimeout(resolve, 5000);
  });
};

const openDialog = async ({ page }) => {
  await page.getByRole("button", { name: "More actions" }).click();
  await page.getByRole("menuitem", { name: "Save video" }).click();
  return page.getByRole("dialog", { name: "Save video" });
};

/** Lets the open dialog make its video. That has to have the name and the pictures of these
 * `steps`, of all the `sights` that something could show. */
const expectVideo = async (visitor, dialog, { name, rate, sights, steps }, meanwhile) => {
  const { page, context } = visitor;
  const isMade = page.waitForEvent("download");
  // Something else may fail before anybody waits for it.
  isMade.catch(() => undefined);
  await dialog.getByRole("button", { name: "Save video" }).click();
  // No panel is beside a video. So the numbers of slice and time are in it, and on the stage.
  const stage = await stageOn(visitor);
  const screen = fromPng(await page.screenshot());
  await meanwhile?.();
  const download = await isMade;
  assert.equal(download.suggestedFilename(), name);
  const bytes = (await fs.readFile(await download.path())).toString("base64");
  const player = await context.newPage();
  const { width, height, pictures } = await player.evaluate(picturesOf, { bytes, rate });
  await player.close();
  assert.equal(pictures.length, steps.length);
  for (const [n, text] of pictures.entries()) {
    const pixels = Buffer.from(text, "base64");
    const actual = inPlace(screen, stage, { width, height, pixels });
    // A video is not exact. But each of its pictures is much closer to its own step than to others.
    const away = sights.map((sight) => {
      const { expected } = correct(sight, stage, actual);
      return difference(expected, actual.pixels, { limit: 24 }).mean;
    });
    const nearest = away.indexOf(Math.min(...away));
    assert.equal(nearest, steps[n], `picture ${n + 1} of ${name} shows step ${nearest + 1}`);
    assert.ok(away[nearest] < 2, `picture ${n + 1} of ${name} is ${away[nearest]} away`);
  }
};

export const PLAYING = [
  {
    name: "what is played shows one time after the other, and stops at the one that is seen",
    async run(visitor) {
      const { page } = visitor;
      const sight = await open(visitor, this.name, CELLS);
      await page.evaluate(watch);
      await page.keyboard.press("Space");
      const read = () => page.evaluate(() => window.times);
      // More than twice around.
      await until(visitor, read, (times) => times.length > 2 * CELLS.times + 1);
      await page.keyboard.press("Space");
      await page.getByRole("button", { name: "Time, play" }).waitFor();
      const times = await read();
      assert.ok(times.length > 2 * CELLS.times + 1, `it only came to ${times}`);
      for (const [place, time] of times.slice(1, -1).entries()) {
        assert.equal(time, (times[place] % CELLS.times) + 1, `one was left out: ${times}`);
      }
      await expectSight(visitor, this.name, { ...sight, time: times.at(-1) - 1 });
    },
  },
  {
    name: "a video has the picture of every slice, and afterwards nothing has moved",
    async run(visitor) {
      const sight = await open(visitor, this.name, CELLS);
      const dialog = await openDialog(visitor);
      await dialog.getByRole("radio", { name: "Slice" }).click();
      for (const [name, number] of Object.entries({ From: 3, To: 7 })) {
        await dialog.getByRole("textbox", { name }).fill(String(number));
        await dialog.getByRole("textbox", { name }).press("Enter");
      }
      await dialog.getByText("5 slices · 1 s").waitFor();
      await expectVideo(visitor, dialog, {
        name: "cells-xy-3-7-time-1.mp4",
        rate: 5,
        sights: Array.from({ length: CELLS.size[2] }, (_, z) => {
          return { ...sight, point: sight.point.with(2, z) };
        }),
        steps: [2, 3, 4, 5, 6],
      });
      await expectSight(visitor, this.name, sight);
    },
  },
  {
    name: "a video has every picture, also if the graphics card goes away meanwhile",
    complaints: /render worker stopped/,
    async run(visitor) {
      // The sixth slice at the third time comes late, so the card goes away in the middle of the
      // video.
      const late = heldBack();
      visitor.answer = async ({ part, give }) => {
        if (/\/c\/2\/\d\/5\//.test(part)) await late.wait;
        return give();
      };
      const sight = await open(visitor, this.name, CELLS);
      const dialog = await openDialog(visitor);
      await dialog.getByText("4 time points · 2 s").waitFor();
      const video = {
        name: "cells-xy-6-time-1-4.mp4",
        rate: 2,
        sights: Array.from({ length: CELLS.times }, (_, time) => ({ ...sight, time })),
        steps: [0, 1, 2, 3],
      };
      await expectVideo(visitor, dialog, video, async () => {
        await dialog.getByText("Picture 3 of 4").waitFor();
        await visitor.page.evaluate(watchCanvas);
        await endGpuProcess(visitor);
        await visitor.page.evaluate(() => window.emptied);
        late.release();
      });
      await expectSight(visitor, this.name, sight);
    },
  },
];
