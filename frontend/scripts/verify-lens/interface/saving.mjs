/** How a phone loads less of a large file, and what it still shows in full. */
import assert from "node:assert/strict";
import { setTimeout as pause } from "node:timers/promises";

import { fromPng } from "../png.mjs";
import { expectSoon, goTo, until } from "./app.mjs";
import { BRANCH, DEEP } from "./files.mjs";
import { chooseView, unfold } from "./hands.mjs";
import { coveredOn } from "./room.mjs";
import { stageOn } from "./screen.mjs";
import { PHONE } from "./touch.mjs";

/** How bright the pixel in the middle of a volume is. */
const middleOn = async (visitor) => {
  const [{ x, y, width, height }] = (await stageOn(visitor)).tiles;
  const screen = fromPng(await visitor.page.screenshot());
  const [column, row] = [x + width / 2, y + height / 2].map(Math.floor);
  return screen.pixels[4 * (row * screen.width + column)];
};

export const SAVING = [
  {
    name: "a phone shows slices of a large stack coarser, says so, and loads all if somebody asks",
    isOnce: true,
    ...PHONE,
    // As many pixels as a phone has. For fewer of them nobody would need the finest level.
    ratio: 3,
    async run(visitor) {
      const { page } = visitor;
      let asked = 0;
      /** The slices of the finest level that were asked for. */
      const finest = new Set();
      visitor.answer = ({ part, give }) => {
        asked += 1;
        const [, slice] = /^0\/c\/0\/0\/(\d+)\//.exec(part) ?? [];
        if (slice) finest.add(slice);
        return give();
      };
      const isAtRest = async () => {
        const before = asked;
        await pause(500);
        return asked === before;
      };
      await goTo(visitor, DEEP);
      await chooseView(visitor, "Slices");
      const words = page.locator(".lens-words", { hasText: "Shown at 1/2 detail to save data" });
      await words.waitFor();
      await expectSoon(visitor, () => coveredOn(visitor), []);
      await until(visitor, isAtRest, Boolean);
      // The one across z, and those beside it.
      assert.ok(finest.size < 12, `${finest.size} slices were asked for`);

      await words.getByRole("button", { name: "Full detail" }).click();
      await words.waitFor({ state: "detached" });
      const isEnough = (count) => count > 100;
      assert.ok(isEnough(await until(visitor, () => finest.size, isEnough)), "not all is loaded");
      await unfold(visitor);
      const detail = page.getByRole("switch", { name: "Full detail" });
      assert.equal(await detail.isChecked(), true);
      await detail.click();
      await words.waitFor();
    },
  },
  {
    name: "a phone shows full detail of a volume that is mostly empty and larger than its memory",
    isOnce: true,
    ...PHONE,
    // The store has no chunks for what is empty.
    complaints: /Failed to load resource/,
    async run(visitor) {
      const { page } = visitor;
      const { finest, coarser } = BRANCH.brightness;
      await goTo(visitor, BRANCH);
      await chooseView(visitor, "Volume");
      await expectSoon(visitor, () => middleOn(visitor), coarser);
      const words = page.locator(".lens-words");
      await words.getByRole("button", { name: "Full detail" }).click();
      await expectSoon(visitor, () => middleOn(visitor), finest);
      // Otherwise it would say that this is 1/2 detail.
      await words.waitFor({ state: "detached" });
    },
  },
];
