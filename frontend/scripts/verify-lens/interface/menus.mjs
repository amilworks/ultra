/** Where the menu of the picture opens. */
import assert from "node:assert/strict";

import { until } from "./app.mjs";
import { CELLS } from "./files.mjs";
import { inPixel, open, openLow } from "./hands.mjs";
import { expectSight, stageOn } from "./screen.mjs";
import { fingersOf, PHONE } from "./touch.mjs";

/** What is wrong with the menu that was asked for at a point. Runs in the page. */
const menuFault = ([x, y]) => {
  const menu = document.querySelector('[role="menu"][data-state="open"]');
  if (!menu) return "there is no menu";
  const { left, top, right, bottom } = menu.getBoundingClientRect();
  const far = Math.max(left - x, x - right, top - y, y - bottom);
  if (far > 8) return `the menu is ${Math.round(far)} px away`;
  const lines = [...menu.querySelectorAll('[role^="menuitem"]')];
  if (!/previous viewer/.test(lines.at(-1)?.innerText)) return "the menu has another end";
  // In a low window it scrolls.
  const faults = lines.flatMap((line) => {
    window.eyes.show(line);
    return window.eyes.faultsOf(line);
  });
  return faults.join() || null;
};

const expectMenuAt = async (visitor, at) => {
  const { page } = visitor;
  const find = () => page.evaluate(menuFault, at);
  const wrong = await until(visitor, find, (words) => words === null);
  assert.equal(wrong, null, `at ${at.map(Math.round)}`);
  // It takes a timer until the menu notices a press beside it. Nobody is quicker than that.
  await page.evaluate(() => new Promise((resolve) => setTimeout(resolve)));
};

/** The middle of the stage first, and its corners. */
const PLACES = [
  [0.5, 0.5],
  [0.02, 0.02],
  [0.98, 0.98],
  [0.02, 0.98],
  [0.98, 0.3],
];

const placesOn = async (visitor) => {
  const [{ x, y, width, height }] = (await stageOn(visitor)).tiles;
  return PLACES.map(([right, down]) => [x + right * width, y + down * height]);
};

export const MENUS = [
  {
    name: "the menu stands where it is asked for, also twice, and inside the window",
    isOnce: true,
    screen: [1024, 600],
    async run(visitor) {
      const { page } = visitor;
      const expectMenus = async () => {
        for (const at of await placesOn(visitor)) {
          await page.mouse.click(...at, { button: "right" });
          await expectMenuAt(visitor, at);
        }
      };
      await open(visitor, this.name, CELLS);
      await expectMenus();
      // On a page that is enlarged to 400 % there is not enough room for it on either side.
      await page.setViewportSize({ width: 320, height: 256 });
      await openLow(visitor, CELLS);
      await page.locator(".lens-stage").scrollIntoViewIfNeeded();
      await expectMenus();
    },
  },
  {
    name: "a long press opens the menu under the finger, also twice",
    isOnce: true,
    ...PHONE,
    async run(visitor) {
      const { page } = visitor;
      const sight = await open(visitor, this.name, CELLS);
      const fingers = await fingersOf(visitor);
      const places = await placesOn(visitor);
      // Who closes it with a key goes on with the keys, and they are about the middle.
      const after = { ...sight, pointer: inPixel(places[0]) };
      for (const at of places) {
        await fingers.down(at);
        await expectMenuAt(visitor, at);
        // It stays, whatever the finger does then, and the picture stays, too.
        await fingers.move([at[0], at[1] - 40]);
        await fingers.up();
        await expectMenuAt(visitor, at);
        await page.keyboard.press("Escape");
        await page.getByRole("menu").waitFor({ state: "detached" });
        await expectSight(visitor, this.name, after);
      }
    },
  },
];
