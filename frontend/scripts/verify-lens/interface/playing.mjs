/** What moves by itself on the stage. */
import assert from "node:assert/strict";

import { until } from "./app.mjs";
import { CELLS } from "./files.mjs";
import { open } from "./hands.mjs";
import { expectSight } from "./screen.mjs";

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
];
