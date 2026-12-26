/** A volume, seen from outside. */
import assert from "node:assert/strict";

import { expectSoon } from "./app.mjs";
import { CELLS, DARK, TISSUE } from "./files.mjs";
import { chooseView, dragFrom, open, openUnknown, pointAway } from "./hands.mjs";
import { expectSight, linesIn } from "./screen.mjs";
import { SEEN_FROM, turned } from "./sight.mjs";

/** At which angle the letters of the axes stand, seen from the middle between them. One that is not
 * seen has none. */
const anglesOn = ({ page }) =>
  page.locator(".lens-axes").evaluate((axes) => {
    const { width, height } = axes.getBoundingClientRect();
    const letters = [...axes.querySelectorAll("span")].filter(({ style }) => style.opacity > 0.01);
    const angles = letters.map(({ textContent, style }) => {
      const [x, y] = [parseFloat(style.left) - width / 2, parseFloat(style.top) - height / 2];
      return [textContent, Math.atan2(y, x)];
    });
    return Object.fromEntries(angles);
  });

/** Waits until every letter stands where its axis goes. One whose axis points at the eye would lie
 * on the others. */
const expectAxes = (visitor, { turn }) => {
  const find = async () => {
    const angles = await anglesOn(visitor);
    return turn.flatMap(([x, y], axis) => {
      const letter = "XYZ"[axis];
      const angle = angles[letter];
      const isAtEye = Math.hypot(x, y) < 0.001;
      if (isAtEye) return angle === undefined ? [] : `${letter} is seen`;
      if (angle === undefined) return `${letter} is not seen`;
      const right = Math.atan2(y, x);
      if (Math.cos(angle - right) > 0.999) return [];
      return `${letter} points to ${angle.toFixed(2)}, not ${right.toFixed(2)}`;
    });
  };
  return expectSoon(visitor, find, []);
};

export const VOLUME = [
  {
    name: "a volume turns with the hand and the keys, and comes to rest exactly",
    async run(visitor) {
      const { page } = visitor;
      let sight = { ...(await open(visitor, this.name, CELLS)), view: "volume" };
      const expect = async (what) => {
        await expectSight(visitor, `${this.name}, ${what}`, sight);
        await expectAxes(visitor, sight);
      };
      await chooseView(visitor, "Volume");
      await expect("at first");
      const stage = page.locator(".lens-stage");
      await dragFrom(visitor, stage, [90, 0]);
      await dragFrom(visitor, stage, [0, -60]);
      sight = turned(turned(sight, [90, 0]), [0, -60]);
      await expect("by hand");
      await page.keyboard.press("ArrowLeft");
      sight = turned(sight, [-40, 0]);
      await expect("by a key");
      await pointAway(visitor, sight);
    },
  },
  {
    name: "a volume is seen from where the panel says, and cut where it says",
    isOnce: true,
    async run(visitor) {
      const { page } = visitor;
      let sight = { ...(await open(visitor, this.name, CELLS)), view: "volume" };
      await chooseView(visitor, "Volume");
      for (const [from, turn] of Object.entries(SEEN_FROM)) {
        await page.getByRole("radio", { name: from }).click();
        sight = { ...sight, turn };
        await expectSight(visitor, `${this.name}, ${from}`, sight);
        await expectAxes(visitor, sight);
      }
      await page.getByRole("button", { name: "Cutaway" }).click();
      const move = async (name, key, times) => {
        await page.getByRole("slider", { name }).focus();
        for (let i = 0; i < times; i += 1) await page.keyboard.press(key);
      };
      await move("X, first", "ArrowRight", 5);
      await move("Z, last", "ArrowLeft", 2);
      sight = { ...sight, cut: [[5, 23], sight.cut[1], [0, 7]] };
      await expectSight(visitor, `${this.name}, cut`, sight);
      /** What the panel says is left. */
      const find = async () => {
        const lines = await linesIn(visitor, ".lens-panel");
        return lines.flatMap((line, i) => (line.includes("–") ? `${lines[i - 1]} ${line}` : []));
      };
      await expectSoon(visitor, find, ["Z 1–8", "Y 1–18", "X 6–24"]);
      await page.getByRole("button", { name: "Reset" }).click();
      sight = { ...sight, cut: CELLS.size.map((edge) => [0, edge - 1]) };
      await expectSight(visitor, `${this.name}, whole again`, sight);
    },
  },
  {
    name: "a volume in colour is solid at first, says when nothing is left of it, and has averages",
    isOnce: true,
    async run(visitor) {
      const { page } = visitor;
      let sight = { ...(await openUnknown(visitor, this.name, DARK)), view: "volume" };
      await chooseView(visitor, "Volume");
      const projection = page.getByRole("combobox", { name: "Projection" });
      await projection.getByText("Solid").waitFor();
      const [hidden, first] = ["Hide below", "Z, first"].map((name) =>
        page.getByRole("slider", { name }),
      );
      await page.getByRole("radio", { name: "As in the file" }).click();
      await hidden.press("End");
      // The brightest sample is 40.
      const stage = page.locator(".lens-stage");
      await stage.getByText("Nothing here is above 40. Lower “Hide below”").waitFor();
      await page.getByRole("radio", { name: "Front" }).click();
      await page.getByRole("button", { name: "Cutaway" }).click();
      for (let i = 0; i < 3; i += 1) await first.press("ArrowRight");
      // However much is hidden, a cut shows its slice.
      sight = {
        ...sight,
        windows: DARK.channels.map(() => [0, 255]),
        turn: SEEN_FROM.Front,
        cut: sight.cut.with(2, [3, 9]),
        mode: "composite",
      };
      await expectSight(visitor, `${this.name}, cut`, sight);
      await projection.click();
      const modes = await page.getByRole("option").allTextContents();
      assert.deepEqual(modes, ["Average", "Solid"]);
      await page.getByRole("option", { name: "Average" }).click();
      sight = { ...sight, mode: "mean" };
      await expectSight(visitor, `${this.name}, averages`, sight);
      await page.getByRole("radio", { name: "Tilted" }).click();
      sight = { ...sight, turn: SEEN_FROM.Tilted };
      await expectSight(visitor, `${this.name}, averages from the side`, sight);
    },
  },
  {
    name: "tissue in a white block is an average at first, which shows what is within",
    isOnce: true,
    async run(visitor) {
      const seen = await openUnknown(visitor, this.name, TISSUE);
      await chooseView(visitor, "Volume");
      const projection = visitor.page.getByRole("combobox", { name: "Projection" });
      await projection.getByText("Average").waitFor();
      await expectSight(visitor, this.name, { ...seen, view: "volume", mode: "mean" });
    },
  },
];
