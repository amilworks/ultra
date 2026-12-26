/** Masks by a threshold, and what a file keeps of them. */
import assert from "node:assert/strict";

import { expectSoon, goTo, until } from "./app.mjs";
import { CELLS, PLATE, YEAST } from "./files.mjs";
import { chooseView, open, type } from "./hands.mjs";
import { expectSight, linesIn } from "./screen.mjs";
import { keepMasks } from "./server.mjs";
import { firstSight } from "./sight.mjs";

/** All samples of a channel at a time point. */
const codesOf = ({ size: [columns, rows, layers], codeAt }, channel, time) =>
  Array.from({ length: columns * rows * layers }, (_, i) => {
    const line = Math.floor(i / columns);
    return codeAt([i % columns, line % rows, Math.floor(line / rows)], channel, time);
  });

/** The threshold that divides the samples of a channel best in two: with 256 bins between the
 * smallest and the largest, the last whole number before the end of a bin. */
const otsuOf = (file, channel, time) => {
  const codes = codesOf(file, channel, time);
  const [least, most] = [Math.min(...codes), Math.max(...codes)];
  const bins = new Array(256).fill(0);
  for (const code of codes) {
    bins[Math.min(Math.floor((256 * (code - least)) / (most - least)), 255)] += 1;
  }
  const sum = (some) => some.reduce((a, b) => a + b, 0);
  const middleOf = (some, first) => sum(some.map((count, i) => count * (first + i))) / sum(some);
  const between = bins.slice(0, 255).map((_, last) => {
    const [low, high] = [bins.slice(0, last + 1), bins.slice(last + 1)];
    if (sum(low) === 0 || sum(high) === 0) return 0;
    return sum(low) * sum(high) * (middleOf(low, 0) - middleOf(high, last + 1)) ** 2;
  });
  const best = between.indexOf(Math.max(...between));
  return Math.ceil(least + ((best + 1) * (most - least)) / 256) - 1;
};

/** Whatever is above the threshold is bright. No sample lies between it and the next number. */
const withMask = (sight, channel, threshold) => {
  const window = [threshold + 0.5, threshold + 0.5];
  return { ...sight, windows: sight.windows.with(channel, window) };
};

const contrastOf = ({ page }) =>
  page.locator(".lens-panel").getByRole("region", { name: "Contrast" });
const mask = (visitor) => contrastOf(visitor).getByRole("radio", { name: "Mask" });
const button = (visitor, name) => contrastOf(visitor).getByRole("button", { name, exact: true });
/** Right after an answer a press would count as part of the last one. */
const pressAgain = async (visitor, name) => {
  await visitor.page.waitForTimeout(500);
  await button(visitor, name).click();
};
const thresholdOn = async ({ page }) => {
  const field = page.locator(".lens-panel").getByRole("textbox", { name: "Threshold" });
  return (await field.count()) === 0 ? null : Number(await field.inputValue());
};
const expectThreshold = (visitor, right) =>
  expectSoon(visitor, () => thresholdOn(visitor), right);

export const MASKS = [
  {
    name: "a channel can be a mask of what lies above a threshold, at first of the best one",
    isOnce: true,
    async run(visitor) {
      const { page } = visitor;
      const sight = await open(visitor, this.name, CELLS);
      await mask(visitor).click();
      const best = otsuOf(CELLS, 0, 0);
      await expectThreshold(visitor, best);
      await expectSight(visitor, `${this.name}, the best`, withMask(sight, 0, best));
      // The sample in the middle has this number. It is not above it.
      const typed = CELLS.codeAt(sight.point, 0, 0);
      await type(visitor, "Threshold", typed);
      await expectSight(visitor, `${this.name}, typed`, withMask(sight, 0, typed));
      await type(visitor, "Time", 2);
      await button(visitor, "Otsu").click();
      const later = otsuOf(CELLS, 0, 1);
      await expectThreshold(visitor, later);
      const at = { ...sight, time: 1 };
      await expectSight(visitor, `${this.name}, another time`, withMask(at, 0, later));
      await chooseView(visitor, "Slices");
      const slices = { ...at, view: "slices" };
      await expectSight(visitor, `${this.name}, in Slices`, withMask(slices, 0, later));
      // Pressed again, all values are back.
      await mask(visitor).click();
      await expectSight(visitor, `${this.name}, no more`, slices);
      assert.equal(await thresholdOn({ page }), null);
    },
  },
  {
    name: "a volume of a mask is its surface, and says when nothing is above the threshold",
    isOnce: true,
    async run(visitor) {
      const { page } = visitor;
      await open(visitor, this.name, YEAST);
      await mask(visitor).click();
      await expectThreshold(visitor, otsuOf(YEAST, 0, 0));
      await chooseView(visitor, "Volume");
      const group = page.locator(".lens-panel").getByRole("region", { name: "Volume" });
      await group.getByRole("slider", { name: "Light" }).waitFor();
      assert.equal(await group.getByRole("combobox").count(), 0, "a surface has no projection");
      await type(visitor, "Threshold", 65_535);
      const most = Math.max(...codesOf(YEAST, 0, 0));
      const words = `Nothing here is above ${most}. Lower “Threshold”`;
      await page.locator(".lens-stage").getByText(words).waitFor();
    },
  },
  {
    name: "everybody finds the threshold that is saved with a file, until it is taken away",
    isOnce: true,
    // One of the two is too late.
    complaints: /409/,
    async run(visitor) {
      visitor.answer = keepMasks();
      const { context } = visitor;
      const sight = await open(visitor, this.name, CELLS);
      await mask(visitor).click();
      await type(visitor, "Threshold", 20_000);
      await button(visitor, "Save with the file").click();
      const linesOf = (one) => linesIn(one, ".lens-panel");
      const says = async (one, words) => {
        const lines = await until(one, () => linesOf(one), (all) => all.includes(words));
        assert.ok(lines.includes(words), `"${words}" is not in ${lines.join(" | ")}`);
      };
      await says(visitor, "Saved with the file");
      const other = { ...visitor, page: await context.newPage() };
      const openOther = async (what, seen) => {
        await goTo(other, CELLS);
        await expectSight(other, `${this.name}, ${what}`, seen);
      };
      await openOther("by somebody else", withMask(firstSight(CELLS), 0, 20_000));
      // Both change it, and the other one is faster.
      await type(other, "Threshold", 40_000);
      await button(other, "Replace it").click();
      await says(other, "Saved with the file");
      await type(visitor, "Threshold", 30_000);
      await button(visitor, "Replace it").click();
      await says(visitor, "Somebody else has changed it meanwhile");
      await says(visitor, "Saved: 40000");
      await expectSight(visitor, `${this.name}, too late`, withMask(sight, 0, 30_000));
      await pressAgain(visitor, "Replace it");
      await says(visitor, "Saved with the file");
      await openOther("replaced", withMask(firstSight(CELLS), 0, 30_000));
      await pressAgain(visitor, "Remove the saved threshold");
      await button(visitor, "Save with the file").waitFor();
      await openOther("taken away", firstSight(CELLS));
      await other.page.close();
    },
  },
  {
    name: "a plate has one threshold for all of its wells, wherever it was saved",
    isOnce: true,
    async run(visitor) {
      visitor.answer = keepMasks();
      const { page, context } = visitor;
      const go = (well) => page.getByRole("gridcell", { name: well, exact: true }).click();
      const inField = (path) => firstSight(PLATE.fieldAt(path));
      const expectMask = (one, path) =>
        expectSight(one, `${this.name}, ${path}`, withMask(inField(path), 0, 30_000));
      await open(visitor, this.name, PLATE);
      await go("B3");
      await expectSight(visitor, `${this.name}, gray`, inField("B/3/0"));
      await mask(visitor).click();
      await type(visitor, "Threshold", 30_000);
      await button(visitor, "Save with the file").click();
      await button(visitor, "Remove the saved threshold").waitFor();
      await expectMask(visitor, "B/3/0");
      await go("A1");
      await expectMask(visitor, "A/1/0");
      // Whoever comes later sees another well first.
      const other = { ...visitor, page: await context.newPage() };
      await goTo(other, PLATE);
      await expectMask(other, "B/2/0");
      await other.page.close();
    },
  },
];
