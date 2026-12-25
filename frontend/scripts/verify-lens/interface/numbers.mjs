/** The numbers beside a picture, and the picture that belongs to them. */
import { LENS } from "../../../design-system/tokens.mjs";
import { fromPng } from "../png.mjs";
import { expectSoon } from "./app.mjs";
import { CELLS, HEIGHTS } from "./files.mjs";
import {
  chooseView,
  clickAt,
  drag,
  dragFrom,
  inPixel,
  open,
  pointAt,
  pointAway,
  type,
} from "./hands.mjs";
import { partsOf } from "./paint.mjs";
import { expectSight, expectWords, linesIn, stageOn } from "./screen.mjs";
import { placeAt, pointOf, zoomed } from "./sight.mjs";

/** The colour of a measured line. */
const MARK = partsOf(LENS.measure);

export const NUMBERS = [
  {
    name: "the reading is the sample of the file under the pointer",
    isOnce: true,
    async run(visitor) {
      const { page } = visitor;
      let sight = await open(visitor, this.name, CELLS);
      for (const place of [
        [0, 0, 5],
        [23.4, 17.4, 5],
      ]) {
        sight = await pointAt(visitor, sight, 2, place);
        await expectSight(visitor, this.name, sight);
      }
      // The pixels around a corner where four samples meet.
      const [right, down] = (await pointAt(visitor, sight, 2, [3.5, 5.5, 5])).pointer;
      for (const by of [-1, 0, 1]) {
        sight = { ...sight, pointer: [right + by, down + by] };
        await page.mouse.move(...sight.pointer);
        await expectSight(visitor, this.name, sight);
      }
      // The pointer stays where it is, and the picture under it changes.
      await page.keyboard.press("ArrowUp");
      await page.keyboard.press("ArrowRight");
      sight = { ...sight, point: sight.point.with(2, 6), time: 1 };
      await expectSight(visitor, this.name, sight);
      await expectSight(visitor, this.name, await pointAway(visitor, sight));
      await chooseView(visitor, "Slices");
      sight = { ...sight, view: "slices" };
      for (const [across, place] of [
        [0, [12, 4.4, 2]],
        [1, [20.4, 9, 8]],
        [2, [2, 13, 6]],
      ]) {
        await expectSight(visitor, this.name, await pointAt(visitor, sight, across, place));
      }
      await expectSight(visitor, this.name, await pointAway(visitor, sight));
    },
  },
  {
    name: "on an enlarged page the pixels still show what is read there",
    isOnce: true,
    // 110 % on a screen of 1440 × 900.
    screen: [1309, 818],
    ratio: 1.1,
    async run(visitor) {
      const { page } = visitor;
      let sight = await open(visitor, this.name, CELLS);
      /** Goes over it from pixel to pixel. A mouse is at the corner of a pixel. */
      const expectAround = async (across, place) => {
        const pointed = await pointAt(visitor, sight, across, place);
        await expectSight(visitor, `${this.name}, ${CELLS.slices[across].name}`, pointed);
        for (const by of [-2, -1, 0, 1, 2]) {
          const pointer = pointed.pointer.map((at) => (Math.floor(at * 1.1) + by) / 1.1);
          await page.mouse.move(...pointer);
          await expectWords(visitor, `${this.name}, ${by} pixels`, { ...sight, pointer });
        }
      };
      // Corners where four samples meet.
      await expectAround(2, [3.5, 5.5, 5]);
      await expectAround(2, [17.5, 12.5, 5]);
      await chooseView(visitor, "Slices");
      sight = { ...sight, view: "slices" };
      await expectAround(0, [12, 4.5, 2.5]);
      await expectAround(1, [20.5, 9, 7.5]);
      await expectAround(2, [2.5, 13.5, 5]);
    },
  },
  {
    name: "a click in one slice moves the others there, and so does a hand that takes the lines",
    isOnce: true,
    ratio: 2,
    async run(visitor) {
      const { page } = visitor;
      let sight = await open(visitor, this.name, CELLS);
      sight = await clickAt(visitor, sight, 2, [4, 14, 5]);
      await expectSight(visitor, `${this.name}, in 2D`, sight);
      sight = await pointAway(visitor, sight);
      await expectSight(visitor, `${this.name}, in 2D`, sight);
      // From now on the picture is enlarged around it.
      await page.keyboard.press("+");
      const stage = await stageOn(visitor);
      const at = pointOf(sight, stage, 2, sight.point);
      const larger = zoomed(sight, stage, 2, 1.25, at);
      await expectSight(visitor, `${this.name}, enlarged`, larger);
      await page.keyboard.press("0");
      await chooseView(visitor, "Slices");
      sight = { ...sight, view: "slices" };
      await expectSight(visitor, `${this.name}, in Slices`, sight);
      for (const [across, place] of [
        [0, [4, 3, 8]],
        [1, [19, 3, 1]],
        [2, [9, 11, 1]],
      ]) {
        sight = await clickAt(visitor, sight, across, place);
        await expectSight(visitor, `${this.name}, across ${across}`, sight);
      }
      const slices = await stageOn(visitor);
      const point = [16, 5, 6];
      const [from, to] = [sight.point, point].map((place) =>
        inPixel(pointOf(sight, slices, 1, place)),
      );
      await drag(visitor, from, to);
      sight = { ...sight, point: point.with(1, sight.point[1]), pointer: to };
      await expectSight(visitor, `${this.name}, by the lines`, sight);
      // Two clicks open a slice alone, and the point stays where it is.
      sight = await pointAt(visitor, sight, 0, [16, 12, 2]);
      await page.mouse.dblclick(...sight.pointer);
      await expectSight(visitor, `${this.name}, opened alone`, { ...sight, view: "2d" });
    },
  },
  {
    name: "a place without a value is gray, and the words and the reading say what that means",
    isOnce: true,
    async run(visitor) {
      const { page } = visitor;
      const expectSaid = (...words) =>
        expectSoon(visitor, () => linesIn(visitor, ".lens-words"), words);
      const says = "Flat gray areas have no data";
      let sight = await open(visitor, this.name, HEIGHTS);
      await expectSaid(says);
      for (const place of [
        [2, 3, 5],
        [13, 10, 5],
      ]) {
        sight = await pointAt(visitor, sight, 2, place);
        await expectSight(visitor, `${this.name}, ${HEIGHTS.valueText(HEIGHTS.codeAt(place))}`, sight);
      }
      // There is something everywhere in the last slice.
      await page.keyboard.press("End");
      sight = { ...sight, point: sight.point.with(2, 9) };
      await expectSight(visitor, `${this.name}, the last slice`, sight);
      await expectSaid();
      sight = await pointAway(visitor, sight);
      await chooseView(visitor, "Slices");
      await expectSight(visitor, `${this.name}, in Slices`, { ...sight, view: "slices" });
      await expectSaid(says);
      // One looks through such a place in a volume.
      await chooseView(visitor, "Volume");
      await expectSaid();
    },
  },
  {
    name: "slices and time follow the wheel, the keys, the slider and what is typed",
    isOnce: true,
    async run(visitor) {
      const { page } = visitor;
      let sight = await open(visitor, this.name, CELLS);
      sight = await pointAt(visitor, sight, 2, [7, 7, 5]);
      const expectAt = async (what, slice, time) => {
        sight = { ...sight, point: sight.point.with(2, slice - 1), time: time - 1 };
        await expectSight(visitor, `${this.name}, ${what}`, sight);
      };
      await page.mouse.wheel(0, 100);
      await page.mouse.wheel(0, 100);
      await expectAt("wheel", 8, 1);
      await page.keyboard.press("Home");
      await page.keyboard.press("ArrowUp");
      await page.keyboard.press("ArrowRight");
      await expectAt("keys", 2, 2);
      await type(visitor, "Slice", 9);
      await type(visitor, "Time", 4);
      sight = { ...sight, pointer: null };
      await expectAt("typed", 9, 4);
      await page.getByRole("button", { name: "Slice, previous" }).click();
      await page.getByRole("button", { name: "Time, previous" }).click();
      await expectAt("buttons", 8, 3);
      await dragFrom(visitor, page.getByRole("slider", { name: "Slice" }), [-400, 0]);
      await expectAt("slider", 1, 3);
      // A wheel goes through the slices that it is over.
      await chooseView(visitor, "Slices");
      sight = { ...sight, view: "slices" };
      await expectSight(visitor, `${this.name}, in Slices`, sight);
      for (const [across, down] of [
        [0, 1],
        [1, -1],
        [2, 1],
      ]) {
        sight = await pointAt(visitor, sight, across, sight.point);
        await page.mouse.wheel(0, 100 * down);
        sight = { ...sight, point: sight.point.with(across, sight.point[across] + down) };
        await expectSight(visitor, `${this.name}, in ${CELLS.slices[across].name}`, sight);
      }
    },
  },
  {
    name: "a thick slice shows the most, the least or the average, and the reading says of what",
    isOnce: true,
    async run(visitor) {
      const { page } = visitor;
      let sight = await open(visitor, this.name, CELLS);
      await page.getByRole("button", { name: "More", exact: true }).click();
      const thickness = page.getByRole("slider", { name: "Thickness" });
      for (let slices = 2; slices <= 4; slices += 1) await thickness.press("ArrowRight");
      sight = { ...sight, thickness: 4 * CELLS.spacing[2] };
      for (const [name, projection] of [
        ["Maximum", "maximum"],
        ["Average", "mean"],
        ["Minimum", "minimum"],
      ]) {
        await page.getByRole("radio", { name }).click();
        sight = await pointAt(visitor, { ...sight, projection }, 2, [4, 7, 5]);
        await expectSight(visitor, `${this.name}, ${name}`, sight);
      }
      // It ends with the file.
      await page.locator("[data-tile]").press("End");
      sight = { ...sight, point: sight.point.with(2, 9) };
      await expectSight(visitor, `${this.name}, at the end`, sight);
      await chooseView(visitor, "Slices");
      sight = await pointAt(visitor, { ...sight, view: "slices" }, 0, [12, 3, 8]);
      await expectSight(visitor, `${this.name}, in Slices`, sight);
    },
  },
  {
    name: "a measured line is as long as the file says, and stays where it was drawn",
    isOnce: true,
    async run(visitor) {
      const { page } = visitor;
      let sight = { ...(await open(visitor, this.name, CELLS)), view: "slices" };
      await chooseView(visitor, "Slices");
      await expectSight(visitor, this.name, sight);
      const stage = await stageOn(visitor);
      const measure = page.getByRole("switch", { name: "Measure" });
      await measure.click();
      /** A line between two places in the slice across y: its ends on the page, and its length. */
      const lineBetween = (...places) => {
        const ends = places.map((place) => inPixel(pointOf(sight, stage, 1, place)));
        const [from, to] = ends.map((end) => placeAt(sight, stage, end));
        const parts = from.map((at, axis) => (to[axis] - at) * CELLS.spacing[axis]);
        return { ends, text: `${Number(Math.hypot(...parts).toPrecision(4))} µm` };
      };
      const middleOf = ({ ends: [from, to] }) => from.map((at, i) => (at + to[i]) / 2);
      /** Waits until a line is seen in its middle with its length beside it, or is gone. */
      const expectLine = (line, isThere = true) => {
        const [x, y] = middleOf(line).map(Math.floor);
        const find = async () => {
          const { pixels, width } = fromPng(await page.screenshot());
          const at = 4 * (y * width + x);
          const isSeen = MARK.every((part, i) => Math.abs(part - pixels[at + i]) < 24);
          return [isSeen, ...(await page.locator(".lens-length").allTextContents())];
        };
        return expectSoon(visitor, find, isThere ? [true, line.text] : [false]);
      };
      const first = lineBetween([20, 9, 2], [5, 9, 6]);
      await drag(visitor, ...first.ends);
      await expectLine(first);
      const line = lineBetween([3, 9, 1], [17, 9, 7]);
      for (const end of line.ends) await page.mouse.click(...end);
      await expectLine(line);
      await page.keyboard.press("ArrowUp");
      await expectLine(line, false);
      await page.keyboard.press("ArrowDown");
      await expectLine(line);
      // It lies where it was in the file.
      const middle = middleOf(line);
      await page.mouse.move(...middle);
      await page.keyboard.down("Control");
      await page.mouse.wheel(0, -100);
      await page.keyboard.up("Control");
      sight = zoomed({ ...sight, pointer: middle }, stage, 1, 1.25, inPixel(middle));
      await expectWords(visitor, this.name, sight);
      await expectLine(line);
      await measure.click();
      await expectLine(line, false);
    },
  },
];
