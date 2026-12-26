/** Servers that do not give everything, and a graphics card that goes away. */
import assert from "node:assert/strict";

import { endGpuProcess } from "../harm.mjs";
import { compare } from "../pictures.mjs";
import { expectSoon, goTo, heldBack, until } from "./app.mjs";
import { copyPicture } from "./copies.mjs";
import { CELLS } from "./files.mjs";
import { chooseView, open, pointAt, type } from "./hands.mjs";
import { expectPrevious } from "./opening.mjs";
import { expectSight, linesIn, stageOn } from "./screen.mjs";
import { loseChannels } from "./server.mjs";
import { firstSight } from "./sight.mjs";

/** What the page says when a server does not give the file, and what can be done about it. */
const REFUSALS = [
  { status: 500, says: "This file couldn’t be opened", offers: ["Try again"] },
  { status: 401, says: "Your session has ended", offers: ["Sign in again"] },
  { status: 404, says: "This file is not here, or not shared with you", offers: [] },
];

/** Actin is the second channel. */
const loseActin = (status) => loseChannels([1], status);

export const TROUBLE = [
  {
    name: "a server that refuses a file is quoted, and trying again opens it",
    isOnce: true,
    complaints: /Failed to load resource/,
    async run(visitor) {
      const { page } = visitor;
      for (const { status, says, offers } of REFUSALS) {
        visitor.answer = ({ part, response, give }) => {
          if (part !== "lens") return give();
          const json = { "Content-Type": "application/json" };
          return response.writeHead(status, json).end(JSON.stringify({ error: "made up" }));
        };
        await goTo(visitor, CELLS);
        await page.getByText(says).first().waitFor();
        const ways = page.locator(".viewer-panes").locator("button, a");
        assert.deepEqual(await ways.allInnerTexts(), offers, `after ${status}`);
        visitor.answer = null;
        if (!offers.includes("Try again")) continue;
        await ways.click();
        await expectSight(visitor, this.name, firstSight(CELLS));
      }
    },
  },
  {
    name: "while a server prepares a file or is away, the page says so and goes on by itself",
    isOnce: true,
    complaints: /Failed to load resource/,
    async run(visitor) {
      const { page } = visitor;
      const says = page.locator(".lens-stage");
      visitor.answer = ({ part, response, give }) => {
        if (part !== "lens") return give();
        const headers = { "Content-Type": "application/json", "Retry-After": "1" };
        const body = JSON.stringify({ status: "preparing", progress: 0.42 });
        return response.writeHead(202, headers).end(body);
      };
      await goTo(visitor, CELLS);
      await says.getByText("Preparing this file · 42%").waitFor();
      // It gives the file, but not yet the last time point.
      visitor.answer = ({ part, response, give }) =>
        part.split("/")[2] === "3" ? response.destroy() : give();
      let sight = firstSight(CELLS);
      await expectSight(visitor, `${this.name}, prepared`, sight);
      await type(visitor, "Time", 4);
      const away = says.getByText("The server doesn’t answer. Parts that were loaded stay visible");
      await away.waitFor();
      visitor.answer = null;
      sight = { ...sight, time: 3 };
      await expectSight(visitor, `${this.name}, back`, sight);
      await away.waitFor({ state: "detached" });
    },
  },
  {
    name: "a series is seen while the server unpacks it, and no longer if it is damaged in the end",
    isOnce: true,
    complaints: /Failed to load resource|422|LensRefusedError/,
    async run(visitor) {
      const says = visitor.page.locator(".lens-stage").getByText("Preparing this file · 42%");
      const json = { "Content-Type": "application/json" };
      let refused = 0;
      const unpack = ({ file, part, response, give }) => {
        if (part === "lens") {
          const { ultra, ...document } = JSON.parse(file.document());
          const preparing = { progress: 0.42, times: 3 };
          const body = JSON.stringify({ ...document, ultra: { ...ultra, preparing } });
          return response.writeHead(200, json).end(body);
        }
        // The last time point is not there yet.
        if (part.split("/")[2] !== "3") return give();
        refused += 1;
        const headers = { "Retry-After": "1", "X-Ultra-Lens": "preparing" };
        return response.writeHead(503, headers).end();
      };
      visitor.answer = unpack;
      await goTo(visitor, CELLS);
      const sight = firstSight(CELLS);
      await expectSight(visitor, this.name, sight);
      await says.waitFor();
      await type(visitor, "Time", 4);
      // One question for each channel, and later all of them again.
      const isAskedAgain = await until(visitor, async () => refused > 3, Boolean);
      assert.ok(isAskedAgain, "nobody asks for the last time point again");
      await says.waitFor();
      visitor.answer = null;
      await expectSight(visitor, `${this.name}, unpacked`, { ...sight, time: 3 });
      await says.waitFor({ state: "detached" });
      visitor.answer = unpack;
      await goTo(visitor, CELLS);
      await expectSight(visitor, `${this.name}, once more`, sight);
      const broken = JSON.stringify({ error: "lens_unreadable", reason: "damaged" });
      visitor.answer = (asked) =>
        asked.part === "lens" ? asked.response.writeHead(422, json).end(broken) : unpack(asked);
      await expectPrevious(visitor, "This file is damaged and may not be shown correctly.");
    },
  },
  {
    name: "a lost channel is named, the others stay, and trying again brings it back",
    isOnce: true,
    complaints: /Failed to load resource/,
    async run(visitor) {
      const { page } = visitor;
      visitor.answer = loseActin(500);
      await goTo(visitor, CELLS);
      const sight = firstSight(CELLS);
      await expectSight(visitor, `${this.name}, without it`, { ...sight, lost: [1] });
      const says = "Some parts of Actin couldn’t be loaded";
      const find = async () => {
        const parts = [".lens-stage", ".lens-panel"].map((part) => linesIn(visitor, part));
        const lines = (await Promise.all(parts)).flat();
        return [says, "Not loaded"].filter((words) => lines.includes(words));
      };
      await expectSoon(visitor, find, [says, "Not loaded"]);
      visitor.answer = null;
      await page.getByRole("button", { name: "Try again" }).click();
      await expectSight(visitor, `${this.name}, with it`, sight);
      await expectSoon(visitor, find, []);
    },
  },
  {
    name: "a lost channel takes nothing from the others in a volume, however that is drawn",
    complaints: /Failed to load resource/,
    async run(visitor) {
      const { page } = visitor;
      visitor.answer = loseActin(422);
      await goTo(visitor, CELLS);
      await chooseView(visitor, "Volume");
      const sight = { ...firstSight(CELLS), view: "volume", lost: [1] };
      await expectSight(visitor, `${this.name}, Maximum`, sight);
      for (const mode of ["Solid", "Surface"]) {
        await page.getByRole("combobox", { name: "Projection" }).click();
        await page.getByRole("option", { name: mode }).click();
        const pictures = [];
        for (let i = 0; i < 2; i += 1) {
          pictures.push(await copyPicture(visitor));
          await page.getByRole("checkbox", { name: "Actin" }).click();
        }
        // Below the volume a note says what is missing. It belongs into the copy.
        const [{ width, height }] = pictures;
        const rows = Math.floor(0.85 * height);
        const [beside, alone] = pictures.map(({ pixels }) => pixels.subarray(0, 4 * width * rows));
        const tolerance = { limit: 1, outliers: 0, mean: 1 };
        const scene = { stage: { size: [width, rows] }, tolerance };
        await compare(visitor, `${this.name}, ${mode}`, scene, beside, alone);
        const isGround = (_, at) => [0, 1, 2].every((i) => alone[4 * at + i] === alone[i]);
        const ground = Array.from({ length: width * rows }, isGround).filter(Boolean).length;
        assert.ok(ground < 0.9 * width * rows, `${mode}: there is no picture`);
      }
    },
  },
  {
    name: "beside a lost channel the values of the others are still read, and its own when it is back",
    isOnce: true,
    complaints: /Failed to load resource/,
    async run(visitor) {
      const sight = { ...firstSight(CELLS), lost: [1] };
      const expectReading = async (place, actin) => {
        const [nuclei, own, tubulin] = [0, 1, 2].map((channel) => CELLS.codeAt(place, channel, 0));
        const right = `${CELLS.positionText(place)} ${nuclei} ${actin ?? own} ${tubulin}`;
        await expectSoon(visitor, async () => (await stageOn(visitor)).words.reading, right);
      };
      for (const [status, says] of [
        [422, "–"],
        [500, "…"],
      ]) {
        visitor.answer = loseActin(status);
        await goTo(visitor, CELLS);
        await expectSight(visitor, `${this.name}, ${status}`, sight);
        for (const place of [
          [12, 4, 5],
          [7, 11, 5],
        ]) {
          await pointAt(visitor, sight, 2, place);
          await expectReading(place, says);
        }
      }
      visitor.answer = null;
      await expectReading([7, 11, 5]);
    },
  },
  {
    name: "Auto keeps the focus when its channel turns out to be lost, and the keys go on",
    isOnce: true,
    complaints: /Failed to load resource/,
    async run(visitor) {
      const { page } = visitor;
      const actin = heldBack();
      visitor.answer = async (asked) => {
        if (asked.part.split("/")[3] === "1") await actin.wait;
        return loseActin(422)(asked);
      };
      await goTo(visitor, CELLS);
      await page.getByRole("combobox", { name: "Channel" }).click();
      await page.getByRole("option", { name: "Actin" }).click();
      await page.getByRole("radio", { name: "Auto" }).click();
      actin.release();
      await page.getByRole("radio", { name: "Auto", disabled: true }).waitFor();
      await page.keyboard.press("m");
      await page.getByRole("switch", { name: "Measure", checked: true }).waitFor();
    },
  },
  {
    name: "after the graphics card has gone away the picture is as it was",
    complaints: /render worker stopped/,
    async run(visitor) {
      const { page } = visitor;
      let sight = await open(visitor, this.name, CELLS);
      await type(visitor, "Slice", 2);
      await page.getByRole("checkbox", { name: "Nuclei" }).click();
      sight = { ...sight, point: sight.point.with(2, 1), shown: [1, 2] };
      await expectSight(visitor, `${this.name}, before`, sight);
      await endGpuProcess(visitor);
      // Something has to be drawn, or nobody notices.
      await type(visitor, "Slice", 3);
      sight = { ...sight, point: sight.point.with(2, 2) };
      await expectSight(visitor, `${this.name}, after`, sight);
    },
  },
];
