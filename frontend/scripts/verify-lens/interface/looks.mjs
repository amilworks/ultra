/** Channels, their colours and their contrast. */
import assert from "node:assert/strict";
import { isDeepStrictEqual } from "node:util";

import { until } from "./app.mjs";
import { CELLS, DARK, NUCLEI } from "./files.mjs";
import { chooseView, clickAt, dragFrom, open, openUnknown, pointAt, type } from "./hands.mjs";
import { expectSight, windowOn } from "./screen.mjs";

const panelOf = ({ page }) => page.locator(".lens-panel");
const channelLine = (visitor, name) => panelOf(visitor).getByRole("checkbox", { name });

/** The colours beside the names of the channels, and those beside the values. */
const coloursOn = ({ page }) =>
  page.evaluate(() => {
    const groundsOf = (selector) =>
      [...document.querySelectorAll(selector)].map((part) => {
        const parts = getComputedStyle(part).backgroundColor.match(/\d+/g).slice(0, 3);
        return `#${parts.map((one) => Number(one).toString(16).padStart(2, "0")).join("")}`;
      });
    return {
      names: groundsOf('.lens-panel li > button[aria-label^="Color of "] > span'),
      values: groundsOf(".lens-value > i"),
    };
  });

export const LOOKS = [
  {
    name: "channels are part of the picture as the panel and the number keys say",
    isOnce: true,
    async run(visitor) {
      const { page } = visitor;
      let sight = await open(visitor, this.name, CELLS);
      // Its values are read all the time.
      sight = { ...(await clickAt(visitor, sight, 2, [6, 13, 5])), pointer: null };
      const expectShown = async (what, shown) => {
        sight = { ...sight, shown };
        await expectSight(visitor, `${this.name}, ${what}`, sight);
        for (const [channel, { name }] of CELLS.channels.entries()) {
          const isOn = (await channelLine(visitor, name).getAttribute("aria-checked")) === "true";
          assert.equal(isOn, shown.includes(channel), `${what}: ${name}`);
        }
        const values = shown.map((channel) => sight.colors[channel]);
        assert.deepEqual(await coloursOn(visitor), { names: sight.colors, values }, what);
      };
      await channelLine(visitor, "Nuclei").click();
      await expectShown("by the panel", [1, 2]);
      await page.keyboard.press("2");
      await expectShown("by a key", [2]);
      // One stays.
      await channelLine(visitor, "Tubulin").click();
      await channelLine(visitor, "Nuclei").click();
      await expectShown("the last one", [0, 2]);
      await page.getByRole("button", { name: "Color of Nuclei" }).click();
      await page.getByRole("radio", { name: "Magenta" }).click();
      // Its shadow lies on the picture.
      await page.keyboard.press("Escape");
      sight = { ...sight, colors: sight.colors.with(0, "#ff00ff") };
      await expectShown("in another colour", [0, 2]);
      await page.getByRole("button", { name: "Color of Nuclei" }).click();
      await page.getByRole("button", { name: "As in the file" }).click();
      sight = { ...sight, colors: CELLS.colors };
      await expectShown("in its own colour", [0, 2]);
    },
  },
  {
    name: "a window that is typed, dragged or chosen by name is that of the picture",
    isOnce: true,
    async run(visitor) {
      const { page } = visitor;
      let sight = await open(visitor, this.name, CELLS);
      await type(visitor, "Darkest", "10,000");
      await type(visitor, "Brightest", 30000);
      sight = { ...sight, windows: sight.windows.with(0, [10_000, 30_000]) };
      await expectSight(visitor, `${this.name}, typed`, sight);
      const handle = (name) => panelOf(visitor).getByRole("slider", { name });
      await page.getByRole("combobox", { name: "Channel" }).click();
      await page.getByRole("option", { name: "Actin" }).click();
      /** Whatever window Actin has now, the picture and the fields have the same. */
      const expectChanged = async (what) => {
        const before = sight.windows[1];
        const isOther = (window) => !isDeepStrictEqual(window, before);
        const after = await until(visitor, () => windowOn(visitor), isOther);
        assert.ok(isOther(after), `${what}: it is the same as before`);
        const find = async () => {
          sight = { ...sight, windows: sight.windows.with(1, await windowOn(visitor)) };
          return sight;
        };
        await expectSight(visitor, `${this.name}, ${what}`, sight, find);
      };
      await dragFrom(visitor, handle("Brightest"), [-60, 0]);
      await expectChanged("dragged");
      await page.getByRole("radio", { name: "Auto" }).click();
      await expectChanged("Auto");
      await page.keyboard.down("c");
      const pointer = await dragFrom(visitor, page.locator(".lens-stage"), [50, -40]);
      sight = { ...sight, pointer };
      await page.keyboard.up("c");
      await expectChanged("dragged on the picture");
      await page.getByRole("radio", { name: "Full" }).click();
      sight = { ...sight, pointer: null };
      await expectChanged("Full");
    },
  },
  {
    name: "what a window cuts off is marked in the slices, if somebody wants that",
    isOnce: true,
    async run(visitor) {
      const { page } = visitor;
      let sight = await open(visitor, this.name, CELLS);
      await type(visitor, "Darkest", "10,000");
      await type(visitor, "Brightest", 30000);
      await page.getByRole("button", { name: "More contrast" }).click();
      const marks = page.getByRole("switch", { name: "Mark values outside" });
      await marks.click();
      sight = { ...sight, windows: sight.windows.with(0, [10_000, 30_000]), marked: [0] };
      await expectSight(visitor, `${this.name}, in 2D`, sight);
      await chooseView(visitor, "Slices");
      await expectSight(visitor, `${this.name}, in Slices`, { ...sight, view: "slices" });
      // A pixel of a volume stands for many samples.
      await chooseView(visitor, "Volume");
      assert.equal(await marks.count(), 0);
      await expectSight(visitor, `${this.name}, in Volume`, { ...sight, view: "volume" });
      await chooseView(visitor, "2D");
      await marks.click();
      await expectSight(visitor, `${this.name}, off`, { ...sight, marked: [] });
    },
  },
  {
    name: "a window for what is on screen stays, and is marked until something else is there",
    isOnce: true,
    async run(visitor) {
      const { page } = visitor;
      let sight = await open(visitor, this.name, CELLS);
      const inView = page.getByRole("radio", { name: "In view" });
      await inView.click();
      await page.getByRole("radio", { name: "In view", checked: true }).waitFor();
      const find = async () => {
        sight = { ...sight, windows: sight.windows.with(0, await windowOn(visitor)) };
        return sight;
      };
      await expectSight(visitor, this.name, sight, find);
      const [low, high] = sight.windows[0];
      const codes = CELLS.windows[0];
      assert.ok(low >= 0 && low < high && high <= codes[1], `the window is ${low} to ${high}`);
      await type(visitor, "Slice", 2);
      await page.getByRole("radio", { name: "In view", checked: false }).waitFor();
      assert.deepEqual(await windowOn(visitor), [low, high]);
      await expectSight(visitor, `${this.name}, another slice`, {
        ...sight,
        point: sight.point.with(2, 1),
      });
    },
  },
  {
    name: "dark colours in a stack share a contrast that fits, and can be seen as they are stored",
    isOnce: true,
    async run(visitor) {
      const { page } = visitor;
      const found = await openUnknown(visitor, this.name, DARK);
      const [low, high] = found.windows[0];
      // The brightest sample is 40.
      assert.ok(low === 0 && high > 30 && high <= 40, `the window is ${low} to ${high}`);
      for (const [name, window] of [
        ["As in the file", [0, 255]],
        ["Full", [0, 40]],
      ]) {
        await page.getByRole("radio", { name }).click();
        const sight = { ...found, windows: DARK.channels.map(() => window) };
        await expectSight(visitor, `${this.name}, ${name}`, sight);
        assert.deepEqual(await windowOn(visitor), window, name);
      }
    },
  },
  {
    name: "numbers that may be those of objects are offered as labels, until somebody has chosen",
    isOnce: true,
    async run(visitor) {
      const { page } = visitor;
      const sight = await open(visitor, this.name, NUCLEI);
      const contrast = panelOf(visitor).getByRole("region", { name: "Contrast" });
      const offer = contrast.getByText("These may be object numbers");
      await offer.waitFor();
      await contrast.getByRole("button", { name: "Show as labels" }).click();
      const labels = { ...sight, isLabels: true };
      await expectSight(visitor, `${this.name}, as labels`, labels);
      const cell = await pointAt(visitor, labels, 2, [12, 36, 0]);
      await expectSight(visitor, `${this.name}, a cell`, cell);
      await page.getByRole("combobox", { name: "Colors" }).click();
      await page.getByRole("option", { name: "Gray" }).click();
      await expectSight(visitor, `${this.name}, in grays`, sight);
      assert.equal(await offer.count(), 0, "it is offered again");
    },
  },
  {
    name: "gamma, a negative, the brightest channel, smooth and without the lines look like that",
    isOnce: true,
    async run(visitor) {
      const { page } = visitor;
      let sight = await open(visitor, this.name, CELLS);
      await page.getByRole("button", { name: "More contrast" }).click();
      const gamma = page.getByRole("slider", { name: "Gamma" });
      for (let steps = 0; steps < 6; steps += 1) await gamma.press("ArrowRight");
      sight = { ...sight, gammas: sight.gammas.with(0, 2) };
      await expectSight(visitor, `${this.name}, gamma`, sight);
      await page.getByRole("switch", { name: "Negative" }).click();
      sight = { ...sight, negatives: [0] };
      await expectSight(visitor, `${this.name}, negative`, sight);
      await page.getByRole("button", { name: "More", exact: true }).click();
      await page.getByRole("radio", { name: "Brightest" }).click();
      sight = { ...sight, isBrightest: true };
      await expectSight(visitor, `${this.name}, brightest`, sight);
      await page.getByRole("switch", { name: "Smooth" }).click();
      sight = { ...sight, isSmooth: true };
      await expectSight(visitor, `${this.name}, smooth`, sight);
      await chooseView(visitor, "Slices");
      await page.getByRole("switch", { name: "Crosshair" }).click();
      sight = { ...sight, view: "slices", hasLines: false };
      await expectSight(visitor, `${this.name}, without the lines`, sight);
    },
  },
];
