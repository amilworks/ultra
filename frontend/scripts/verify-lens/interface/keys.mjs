/** Somebody who has no mouse. */
import assert from "node:assert/strict";

import { fromPng } from "../png.mjs";
import { expectSoon } from "./app.mjs";
import { CELLS, YEAST } from "./files.mjs";
import { chooseView, open, unfold } from "./hands.mjs";
import { expectSight } from "./screen.mjs";

/** What has the focus: its name, what is wrong with its place, and the box that shows it. A field
 * has its line around the words beside it, too. */
const focusOn = ({ page }) =>
  page.evaluate(() => {
    const control = document.activeElement;
    const { x, y, width, height } = (
      control.closest("[data-field-shell]") ?? control
    ).getBoundingClientRect();
    return {
      name: control === document.body ? null : window.eyes.nameOf(control),
      isInViewer: control.closest(".viewer-workspace") !== null,
      faults: window.eyes.faultsOf(control),
      box: { x, y, width, height },
    };
  });

/** All that the Tab key should stop at in the viewer: every control, but of those that belong
 * together the one that is chosen. */
const stopsIn = ({ page }) =>
  page.evaluate(() => {
    const { controlsIn, nameOf } = window.eyes;
    const isStop = (control) => {
      if (control.role === "radio") return control.ariaChecked === "true";
      if (control.role === "tab") return control.ariaSelected === "true";
      return !control.disabled;
    };
    return controlsIn(document.querySelector(".viewer-workspace")).filter(isStop).map(nameOf);
  });

/** How many pixels in a box, and close around it, are clearly others than before. */
const changedIn = ({ x, y, width, height }, one, other) => {
  let count = 0;
  const [left, top] = [Math.max(Math.floor(x) - 4, 0), Math.max(Math.floor(y) - 4, 0)];
  for (let line = top; line < Math.min(y + height + 4, one.height); line += 1) {
    for (let column = left; column < Math.min(x + width + 4, one.width); column += 1) {
      const at = 4 * (line * one.width + column);
      const by = [0, 1, 2].map((part) => Math.abs(one.pixels[at + part] - other.pixels[at + part]));
      if (Math.max(...by) >= 48) count += 1;
    }
  }
  return count;
};

/** Goes on with the Tab key from the first control of the page until nothing has the focus, or
 * the first one again. */
const tabThrough = async (visitor, atStop) => {
  const { page } = visitor;
  await page.locator("button, a[href]").first().focus();
  const first = (await focusOn(visitor)).name;
  for (let stop = 0; stop < 200; stop += 1) {
    await page.keyboard.press("Tab");
    const focus = await focusOn(visitor);
    await atStop(focus);
    if (focus.name === null || focus.name === first) return;
  }
  assert.fail("the Tab key never comes to the end");
};

const isIn = async (locator) => (await locator.count()) > 0;

/** Who gets a press on the words that name a control. Runs in the page. */
const pressOnTip = () => {
  const box = document.querySelector('[data-slot="tooltip-content"]')?.getBoundingClientRect();
  const hit = box && document.elementFromPoint(box.x + box.width / 2, box.y + box.height / 2);
  if (!hit) return "there is no tip";
  return hit.closest("[data-radix-popper-content-wrapper]") ? "the tip" : "what lies under it";
};

export const KEYS = [
  {
    name: "the Tab key comes to every control, and the focus is seen there",
    isOnce: true,
    screen: [1024, 768],
    async run(visitor) {
      const { page } = visitor;
      await open(visitor, this.name, CELLS, YEAST);
      await chooseView(visitor, "Slices");
      await unfold(visitor);
      const right = await stopsIn(visitor);
      const stops = [];
      let before = null;
      await tabThrough(visitor, async (focus) => {
        const screen = fromPng(await page.screenshot());
        if (before?.focus.isInViewer) {
          const { name, box, faults } = before.focus;
          const changed = changedIn(box, before.screen, screen);
          const isSeen = changed > box.width + box.height;
          assert.ok(isSeen, `${name} does not show that it has the focus: ${changed} pixels`);
          assert.deepEqual(faults, []);
          stops.push(name);
        }
        before = { focus, screen };
      });
      assert.deepEqual(stops, right);
    },
  },
  {
    name: "a press on a tip is for what lies under it",
    isOnce: true,
    async run(visitor) {
      const { page } = visitor;
      await open(visitor, this.name, CELLS);
      await page.locator('.lens-panel [aria-label="Time, next"]').focus();
      await page.keyboard.press("Tab");
      await expectSoon(visitor, () => page.evaluate(pressOnTip), "what lies under it");
    },
  },
  {
    name: "Esc closes one thing at a time, and the focus goes back to where it was",
    isOnce: true,
    async run(visitor) {
      const { page } = visitor;
      const sight = await open(visitor, this.name, CELLS);
      await chooseView(visitor, "Slices");
      const nameOn = async () => (await focusOn(visitor)).name;
      const tile = `${CELLS.slices[2].name}, slice 6 of 10`;
      const opens = [
        { from: tile, by: "Shift+F10", what: "menu" },
        { from: tile, by: "?", what: "dialog" },
        // The colour that has the focus there shows its name in a tip.
        { from: "Color of Actin", by: "Enter", what: "dialog" },
        { from: "Channel", by: "Enter", what: "listbox" },
      ];
      const fullScreen = page.locator('.lens-shell[data-viewer-fullscreen="true"]');
      const expectOneClosed = async ({ from, by, what }) => {
        await page.locator(`.lens-shell [aria-label="${from}"]`).focus();
        await page.keyboard.press(by);
        // The keys belong to what has opened.
        await page.locator(`[role="${what}"]:focus, [role="${what}"] :focus`).waitFor();
        await page.keyboard.press("Escape");
        await page.getByRole(what).waitFor({ state: "detached" });
        await expectSoon(visitor, nameOn, from);
      };
      const press = (key) => page.locator("[data-tile]").first().press(key);
      for (const one of opens) await expectOneClosed(one);
      await press("f");
      // Everything opens a second time, and the screen stays full.
      for (const one of opens) {
        await fullScreen.waitFor();
        await expectOneClosed(one);
      }
      await press("f");
      await fullScreen.waitFor({ state: "detached" });

      await chooseView(visitor, "2D");
      await expectSight(visitor, this.name, sight);
      await page.locator("[data-tile]").focus();
      const parts = {
        menu: page.getByRole("menu"),
        measuring: page.locator('.lens-panel [role="switch"][aria-checked="true"]'),
        point: page.locator('.lens-mark[data-kind="point"]'),
        fullScreen,
      };
      for (const key of ["Enter", "f", "m", "Shift+F10"]) await page.keyboard.press(key);
      for (const part of Object.values(parts)) await part.waitFor();
      for (const name of Object.keys(parts)) {
        await page.keyboard.press("Escape");
        const names = Object.keys(parts);
        const right = names.slice(names.indexOf(name) + 1);
        const present = async () => {
          const there = await Promise.all(names.map((one) => isIn(parts[one])));
          return names.filter((_, i) => there[i]);
        };
        await expectSoon(visitor, present, right);
        await expectSoon(visitor, nameOn, tile);
      }
    },
  },
];
