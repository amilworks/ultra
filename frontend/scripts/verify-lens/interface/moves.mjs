/** How large the picture is shown, where, and in what. */
import { CELLS } from "./files.mjs";
import { chooseView, dragFrom, open, pointAt, pointAway } from "./hands.mjs";
import { expectSight, stageOn } from "./screen.mjs";
import { moved, zoomed } from "./sight.mjs";

/** One press of +. */
const STEP = 1.25;

export const MOVES = [
  {
    name: "zoom and place follow wheel, keys, buttons and hand, and the scale is right",
    isOnce: true,
    async run(visitor) {
      const { page } = visitor;
      let sight = await open(visitor, this.name, CELLS);
      const stage = await stageOn(visitor);
      const [{ x, y, width, height }] = stage.tiles;
      const middle = [x + width / 2, y + height / 2];
      const expect = (what) => expectSight(visitor, `${this.name}, ${what}`, sight);
      sight = await pointAt(visitor, sight, 2, [5, 4, 5]);
      await page.keyboard.down("Control");
      await page.mouse.wheel(0, -100);
      await page.keyboard.up("Control");
      sight = zoomed(sight, stage, 2, STEP, sight.pointer);
      await expect("Ctrl and wheel");
      await page.keyboard.press("+");
      sight = zoomed(sight, stage, 2, STEP, middle);
      await expect("a key");
      await page.keyboard.press("Shift+ArrowLeft");
      sight = moved(sight, stage, 2, [-40, 0]);
      await expect("Shift and an arrow");
      sight = await pointAway(visitor, sight);
      await page.getByRole("button", { name: "Zoom out" }).click();
      sight = zoomed(sight, stage, 2, 1 / STEP, middle);
      await expect("a button");
      await dragFrom(visitor, page.locator(".lens-stage"), [70, 30]);
      sight = { ...moved(sight, stage, 2, [70, 30]), pointer: [middle[0] + 70, middle[1] + 30] };
      await expect("the hand");
      await page.getByRole("button", { name: "Fit image to view" }).click();
      sight = { ...sight, scale: null, center: CELLS.size.map((edge) => (edge - 1) / 2) };
      sight = await pointAt(visitor, sight, 2, [15, 12, 5]);
      await expect("Fit");
      await page.mouse.dblclick(...sight.pointer);
      sight = zoomed(sight, stage, 2, 2, sight.pointer);
      await expect("a double click");
      await chooseView(visitor, "Slices");
      sight = { ...(await pointAway(visitor, sight)), view: "slices" };
      await expect("in Slices");
    },
  },
  {
    name: "the picture follows the window, full screen, a hidden panel and the theme",
    isOnce: true,
    async run(visitor) {
      const { page } = visitor;
      const sight = await open(visitor, this.name, CELLS);
      const expect = (what, change = {}) =>
        expectSight(visitor, `${this.name}, ${what}`, { ...sight, ...change });
      await page.setViewportSize({ width: 1201, height: 733 });
      await expect("a smaller window");
      await page.emulateMedia({ colorScheme: "dark" });
      await expect("Night");
      await page.keyboard.press("f");
      await page.locator('.lens-shell[data-viewer-fullscreen="true"]').waitFor();
      await expect("full screen");
      await page.getByRole("button", { name: "Hide panel" }).click();
      await expect("without the panel", { hasPanel: false });
      await page.getByRole("button", { name: "Exit full screen" }).click();
      await page.emulateMedia({ colorScheme: "light" });
      await expect("back");
      // Nobody sees the picture while the window changes.
      await chooseView(visitor, "Metadata");
      await page.locator(".lens-metadata").waitFor();
      await page.setViewportSize({ width: 1322, height: 811 });
      await chooseView(visitor, "2D");
      await expect("after the metadata");
      await chooseView(visitor, "Slices");
      await page.setViewportSize({ width: 1440, height: 420 });
      await expect("a low window", { view: "slices" });
    },
  },
];
