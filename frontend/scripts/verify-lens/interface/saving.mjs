/** How a phone loads less of a large file. */
import assert from "node:assert/strict";
import { setTimeout as pause } from "node:timers/promises";

import { expectSoon, goTo, until } from "./app.mjs";
import { DEEP } from "./files.mjs";
import { chooseView, unfold } from "./hands.mjs";
import { coveredOn } from "./room.mjs";
import { PHONE } from "./touch.mjs";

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
];
