/** A plate of wells: every way to a well leads to the right picture, and all have one contrast. */
import assert from "node:assert/strict";

import { fromPng } from "../png.mjs";
import { expectSoon, goTo, heldBack } from "./app.mjs";
import { DOSES, PLATE } from "./files.mjs";
import { open, type } from "./hands.mjs";
import { expectSight, linesIn, windowOn } from "./screen.mjs";
import { firstSight } from "./sight.mjs";
import { PHONE } from "./touch.mjs";

const mapOn = ({ page }) => page.getByRole("grid", { name: "Wells" });
const wellOn = (visitor, name) => mapOn(visitor).getByRole("gridcell", { name, exact: true });

/** The well that is marked on the map, and the one in the field. */
const markedOn = async (visitor) => [
  await mapOn(visitor).locator('[aria-selected="true"]').getAttribute("aria-label"),
  await visitor.page.getByRole("textbox", { name: "Well", exact: true }).inputValue(),
];

/** What is seen of a well: how wide and high it is, and the colours in its middle and beside it. */
const lookOf = async (visitor, name) => {
  const { width, height, pixels } = fromPng(await wellOn(visitor, name).screenshot());
  const colorAt = (x, y) => pixels.subarray(4 * (y * width + x), 4 * (y * width + x) + 3).join();
  const beside = colorAt(0, 0);
  const isDrawn = (x, y) => colorAt(x, y) !== beside;
  const [columns, rows] = [width, height].map((count) => [...Array(count).keys()]);
  const wide = columns.filter((x) => rows.some((y) => isDrawn(x, y))).length;
  const high = rows.filter((y) => columns.some((x) => isDrawn(x, y))).length;
  return { wide, high, middle: colorAt(width >> 1, height >> 1), beside };
};

/** Lets the plate have so many wells. All of them but the second hold a picture. */
const withWells = (rowCount, columnCount) => ({ part, request, response, file, give }) => {
  if (part !== "lens") return give();
  const names = (count, nameOf) => Array.from({ length: count }, (_, at) => nameOf(at));
  const letter = (at) => (at < 26 ? "" : "A") + String.fromCharCode(65 + (at % 26));
  const [rows, columns] = [names(rowCount, letter), names(columnCount, (at) => String(at + 1))];
  const all = rows.flatMap((row) => columns.map((column) => `${row}/${column}`));
  const wells = all.toSpliced(1, 1);
  const { searchParams } = new URL(request.url, "http://localhost");
  const document = JSON.parse(file.document(null, searchParams.get("image") ?? "A/1/0"));
  document.ultra.plate = { ...document.ultra.plate, rows, columns, wells };
  response.writeHead(200, { "Content-Type": "application/json" });
  return response.end(JSON.stringify(document));
};

export const WELLS = [
  {
    name: "a press on the map, a key, a name and a button lead to the right well",
    async run(visitor) {
      const { page } = visitor;
      await open(visitor, this.name, PLATE);
      const expect = async (path, well, how) => {
        const sight = firstSight(PLATE.fieldAt(path));
        await expectSight(visitor, `${this.name}, ${how}`, sight);
        await expectSoon(visitor, () => markedOn(visitor), [well, well]);
      };
      await expect("B/2/0", "B2", "opened");
      await wellOn(visitor, "A3").click();
      await expect("A/3/0", "A3", "a press");
      // A2 between them holds nothing.
      await page.keyboard.press("ArrowLeft");
      await expect("A/1/0", "A1", "an arrow key");
      await type(visitor, "Well", "b 03");
      await expect("B/3/0", "B3", "its name");
      await page.getByRole("button", { name: "Well, previous" }).click();
      await expect("B/2/0", "B2", "a button");
      await page.locator("[data-tile]").focus();
      await page.keyboard.press("Shift+N");
      await expect("B/2/1", "B2", "the next field");
      await page.keyboard.press("p");
      await expect("A/3/1", "A3", "the well before, with the same field");
      const [name, context] = await linesIn(visitor, ".viewer-workspace");
      assert.deepEqual([name, context], [PLATE.name, "A3, field 2 · Image · 24 × 18 px"]);
      await wellOn(visitor, "A2, no picture").click({ force: true });
      await expect("A/3/1", "A3", "a press on nothing");
    },
  },
  {
    name: "all wells have the contrast of the brightest one that was open",
    isOnce: true,
    async run(visitor) {
      const { page } = visitor;
      await goTo(visitor, DOSES);
      const chosen = page.getByRole("radio", { name: "All wells", checked: true });
      await chosen.waitFor();
      const inB2 = await windowOn(visitor);
      const go = async (well) => {
        await wellOn(visitor, well).click();
        await expectSoon(visitor, () => markedOn(visitor), [well, well]);
        await chosen.waitFor();
      };
      const expectWindow = (path, window) => {
        const sight = { ...firstSight(DOSES.fieldAt(path)), windows: [window] };
        return expectSight(visitor, `${this.name}, ${path}`, sight);
      };
      await expectWindow("B/2/0", inB2);
      await go("B3");
      const isLarger = async () => (await windowOn(visitor))[1] > inB2[1];
      await expectSoon(visitor, isLarger, true);
      const inB3 = await windowOn(visitor);
      await expectWindow("B/3/0", inB3);
      // Nothing is brighter there, so nothing changes. An empty one is as dark as it is.
      for (const well of ["B2", "A1"]) {
        await go(well);
        await expectWindow(`${well[0]}/${well[1]}/0`, inB3);
      }
      // What somebody has chosen holds for all wells, until they go back.
      await go("B2");
      await page.getByRole("radio", { name: "Full" }).click();
      const full = await windowOn(visitor);
      await wellOn(visitor, "A3").click();
      await expectWindow("A/3/0", full);
      await page.getByRole("radio", { name: "All wells" }).click();
      await chosen.waitFor();
      await expectWindow("A/3/0", inB3);
    },
  },
  {
    name: "a key counts also after a well on its way has taken the focus away",
    isOnce: true,
    async run(visitor) {
      const { page } = visitor;
      await open(visitor, this.name, PLATE);
      const isGone = () => page.evaluate(() => !document.activeElement.closest(".lens-shell"));
      const pressTwice = async (key, well) => {
        const next = heldBack();
        visitor.answer = async ({ part, give }) => {
          if (part === "lens") await next.wait;
          return give();
        };
        await page.keyboard.press(key);
        await expectSoon(visitor, isGone, true);
        await page.keyboard.press(key);
        next.release();
        const path = `${well[0]}/${well[1]}/0`;
        await expectSight(visitor, `${this.name}, ${well}`, firstSight(PLATE.fieldAt(path)));
        await expectSoon(visitor, () => markedOn(visitor), [well, well]);
      };
      // The picture is hidden if this takes long, and a control is switched off at once.
      await pressTwice("p", "A1");
      await page.getByRole("button", { name: "More contrast" }).click();
      await pressTwice("n", "B2");
    },
  },
  {
    name: "a well that cannot be opened is named, and the one before stays",
    isOnce: true,
    complaints: /422/,
    async run(visitor) {
      const { page } = visitor;
      const sight = await open(visitor, this.name, PLATE);
      visitor.answer = ({ request, response, give }) => {
        if (!request.url.includes("image=B%2F3")) return give();
        const reason = JSON.stringify({ error: "lens_unreadable", reason: "damaged" });
        return response.writeHead(422, { "Content-Type": "application/json" }).end(reason);
      };
      await wellOn(visitor, "B3").click();
      await page.getByText("Well B3 couldn’t be opened. It is damaged").first().waitFor();
      await expectSight(visitor, this.name, sight);
      await expectSoon(visitor, () => markedOn(visitor), ["B2", "B2"]);
      // It is not on offer any more.
      await page.getByRole("button", { name: "Well, next", disabled: true }).waitFor();
    },
  },
  {
    name: "a contrast theme shows which wells hold a picture, and which one is open",
    isOnce: true,
    async run(visitor) {
      await visitor.page.emulateMedia({ forcedColors: "active" });
      await goTo(visitor, PLATE);
      await expectSoon(visitor, () => markedOn(visitor), ["B2", "B2"]);
      const [opened, full, empty] = [
        await lookOf(visitor, "B2"),
        await lookOf(visitor, "B3"),
        await lookOf(visitor, "A2, no picture"),
      ];
      assert.ok(empty.wide > 0 && empty.wide < full.wide, `${empty.wide} and ${full.wide} px`);
      assert.equal(opened.wide, full.wide);
      // A full one is a ring, and the other two are filled in different colours.
      assert.equal(full.middle, full.beside);
      assert.equal(new Set([opened, full, empty].map(({ middle }) => middle)).size, 3);
    },
  },
  ...[{ on: "a desk" }, { on: "a phone", ...PHONE }].map(({ on, ...screen }) => ({
    name: `the map has room for every plate on ${on}, and its wells are round`,
    isOnce: true,
    ...screen,
    async run(visitor) {
      const { page } = visitor;
      // The last one is no plate, but a list of places, as long as one may be that has a map.
      const plates = [[2, 3, 5], [8, 12, 5], [16, 24, 5], [32, 48, 5], [1, 98, 3]];
      for (const [rows, columns, least] of plates) {
        visitor.answer = withWells(rows, columns);
        await goTo(visitor, PLATE);
        await mapOn(visitor).waitFor();
        const last = mapOn(visitor).getByRole("gridcell").last();
        const seen = await page.evaluate(() => {
          const boxOf = (one) => document.querySelector(one).getBoundingClientRect();
          const [map, panel, cell] = [".lens-wells-plate", ".lens-panel", ".lens-well"].map(boxOf);
          const { scrollWidth, clientWidth } = document.querySelector(".lens-panel");
          return { map, panel, cell, isWide: scrollWidth > clientWidth };
        });
        const title = `${rows} × ${columns} on ${on}`;
        assert.ok(!seen.isWide && seen.map.right <= seen.panel.right, `${title}: it is too wide`);
        assert.ok(seen.map.height <= 260, `${title}: it is ${seen.map.height} high`);
        assert.ok(seen.cell.width >= least, `${title}: a well is ${seen.cell.width} wide`);
        for (const well of ["A1", "A2, no picture", "A3"]) {
          const { wide, high } = await lookOf(visitor, well);
          assert.ok(wide > 0 && wide === high, `${title}: ${well} is ${wide} × ${high} px`);
        }
        await last.click();
        const name = await last.getAttribute("aria-label");
        await expectSoon(visitor, () => markedOn(visitor), [name, name]);
        await page.locator('.lens-stage[data-status="open"]').waitFor();
      }
    },
  })),
];
