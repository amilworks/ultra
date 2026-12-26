/** Which viewer opens a file, and what is there then. */
import assert from "node:assert/strict";

import { compare } from "../pictures.mjs";
import { fromPng } from "../png.mjs";
import { expectSoon, goTo, heldBack } from "./app.mjs";
import { CELLS, HEAD, HOLLOW, METAL, PHOTO, PLAIN, UNSTAINED } from "./files.mjs";
import {
  chooseFile,
  chooseView,
  open,
  openUnknown,
  pointAt,
  pointAway,
  type,
  viewsOn,
} from "./hands.mjs";
import { expectSight, linesIn, stageOn } from "./screen.mjs";
import { firstSight, zoomed } from "./sight.mjs";

/** The browser may round the edge of a colour in another way when it draws the page again. */
const SAME = { limit: 1, outliers: 0, mean: 1 };

/** All that can be read around the picture and on it. */
const wordsOn = (visitor) => linesIn(visitor, ".viewer-workspace");

/** Waits until the previous viewer has opened the first file. */
export const expectPrevious = async (visitor, ...more) => {
  // The letters of its axes stand on its picture, and "Fit" once that is there.
  const isLetter = (words) => /^-?[XY]$/.test(words);
  const find = async () => (await wordsOn(visitor)).filter((words) => !isLetter(words));
  const head = [CELLS.name, "Image · 512 × 512 px"];
  await expectSoon(visitor, find, [...head, ...more, "2D", "Metadata", "Fit"]);
  assert.equal(await visitor.page.locator(".lens-shell").count(), 0, "both viewers are there");
};

const PANEL = [
  ["Position", "XY", "XZ", "YZ", "Slice", "/10", "Time", "0.0 s", "/4"],
  ["Channels", "Nuclei", "Actin", "Tubulin"],
  ["Contrast", "Nuclei", "Darkest", "Brightest"],
  ["Auto", "Full", "In view", "As in the file", "Mask"],
  ["More contrast", "More", "Measure"],
];

export const OPENING = [
  {
    name: "a file opens with its name, its views, its panel and the right picture",
    async run(visitor) {
      await open(visitor, this.name, CELLS);
      const head = [CELLS.name, "Volume · 24 × 18 × 10 vox"];
      const views = ["2D", "Slices", "Volume", "Metadata"];
      const right = [...head, ...views, "2 µm", "Fit", ...PANEL.flat()];
      await expectSoon(visitor, () => wordsOn(visitor), right);
    },
  },
  {
    name: "a CT opens with the brain window, and each letter stands on its side",
    isOnce: true,
    async run(visitor) {
      const { page } = visitor;
      let sight = await open(visitor, this.name, HEAD);
      await page.getByRole("radio", { name: "Brain", checked: true }).waitFor();
      const expectSides = async (across) => {
        const { name, right, down, letters } = sight.file.slices[across];
        await page.getByRole("radio", { name }).click();
        // The last sample in the lower right corner, where the reading says the sides, too.
        const corner = [...sight.point];
        for (const [axis, sign] of [right, down]) corner[axis] = sign > 0 ? HEAD.size[axis] - 1 : 0;
        const seen = await pointAt(visitor, sight, across, corner);
        await expectSight(visitor, `${this.name}, ${name}`, seen);
        const edges = await page.locator(".viewer-orientation-label").allTextContents();
        assert.deepEqual(edges, letters, name);
        const reading = await page.locator(".lens-reading").innerText();
        for (const letter of letters) assert.match(reading, new RegExp(`${letter} [1-9]`), name);
      };
      for (const across of [0, 1, 2]) await expectSides(across);
      await page.getByRole("button", { name: "More", exact: true }).click();
      await page.getByRole("combobox", { name: "Left and right" }).click();
      await page.getByRole("option", { name: "Radiological" }).click();
      // As if the patient was seen from the feet, and from the front.
      const turned = HEAD.slices.map((slice, across) =>
        across === 0 ? slice : { ...slice, right: [0, 1], letters: ["L", slice.letters[1]] },
      );
      sight = { ...sight, file: { ...HEAD, slices: turned } };
      for (const across of [1, 2]) await expectSides(across);
    },
  },
  {
    name: "a file that says nothing about itself gets a contrast that fits, and counts in voxels",
    isOnce: true,
    async run(visitor) {
      const sight = await openUnknown(visitor, this.name, PLAIN);
      const codes = Array.from({ length: 24 * 18 * 10 }, (_, i) =>
        PLAIN.codeAt([i % 24, Math.floor(i / 24) % 18, Math.floor(i / 24 / 18)]),
      );
      const [low, high] = sight.windows[0];
      const inside = codes.filter((code) => code >= low && code <= high).length / codes.length;
      const isWide = low < Math.min(...codes) || high > Math.max(...codes);
      assert.ok(inside > 0.95 && !isWide, `the window is ${low} to ${high}`);
      await expectSight(visitor, this.name, await pointAt(visitor, sight, 2, [7, 11, 5]));
    },
  },
  {
    name: "a file in which nothing would be seen at first opens where there is something in it",
    isOnce: true,
    async run(visitor) {
      // The slices 0, 1, 2, 8 and 9 are not empty.
      await openUnknown(visitor, `${this.name}, a slice`, HOLLOW, { point: [12, 9, 2] });
      await openUnknown(visitor, `${this.name}, a channel`, UNSTAINED);
    },
  },
  {
    name: "a photo is seen and read in its colours, the wheel enlarges it, and it has channels",
    isOnce: true,
    async run(visitor) {
      const { page } = visitor;
      await goTo(visitor, PHOTO);
      // There is nothing to set.
      let sight = { ...firstSight(PHOTO), hasPanel: false };
      await expectSight(visitor, this.name, sight);
      sight = await pointAt(visitor, sight, 2, [7, 11, 0]);
      // As far as one press of +.
      await page.mouse.wheel(0, -110);
      sight = zoomed(sight, await stageOn(visitor), 2, 1.25, sight.pointer);
      await expectSight(visitor, `${this.name}, larger`, sight);
      await page.mouse.click(...sight.pointer, { button: "right" });
      await page.getByRole("menuitem", { name: "Show as channels" }).click();
      sight = { ...(await pointAway(visitor, sight)), hasPanel: true };
      await expectSight(visitor, `${this.name}, as channels`, sight);
      await page.getByRole("checkbox", { name: "Green" }).click();
      await expectSight(visitor, `${this.name}, without green`, { ...sight, shown: [0, 2] });
    },
  },
  {
    name: "an HDF5 file has its pictures here, and the rest of what is in it under Data",
    isOnce: true,
    async run(visitor) {
      const { page } = visitor;
      const viewNames = () => viewsOn(visitor).getByRole("tab").allTextContents();
      const expectViews = (names) => expectSoon(visitor, viewNames, names);
      const asked = new Set();
      page.on("request", (request) => asked.add(new URL(request.url()).pathname));
      const isRead = () => [...asked].some((path) => path.includes("/hdf5/"));
      const sight = await open(visitor, this.name, METAL, CELLS);
      await expectViews(["2D", "Slices", "Volume", "Data", "Metadata"]);
      assert.equal(isRead(), false, "the datasets are read before anybody wants to see them");
      await chooseView(visitor, "Data");
      const data = page.getByRole("group", { name: "Data", exact: true });
      await data.getByRole("option", { name: /^GoodVoxels/ }).click();
      const chosen = data.getByRole("heading", { name: "GoodVoxels" });
      await chosen.waitFor();
      assert.equal(isRead(), true);
      assert.equal(await page.locator(".lens-stage").isVisible(), false, "the picture is seen, too");
      // The picture is as it was, and so are the data afterwards.
      await chooseView(visitor, "2D");
      await expectSight(visitor, `${this.name}, again`, sight);
      assert.equal(await data.isVisible(), false, "the data are still there");
      await chooseView(visitor, "Data");
      await chosen.waitFor();
      // Another file has none.
      await chooseFile(visitor, CELLS);
      await expectViews(["2D", "Slices", "Volume", "Metadata"]);
      await expectSight(visitor, `${this.name}, another file`, firstSight(CELLS));
    },
  },
  {
    name: "Metadata looks the same before the first picture is there and afterwards",
    isOnce: true,
    async run(visitor) {
      const { context, page } = visitor;
      const renderer = heldBack();
      await context.route(/render_web.*\.wasm/, async (route) => {
        await renderer.wait;
        await route.continue();
      });
      await goTo(visitor, CELLS);
      const stageWith = (picture) => page.locator(`.lens-stage[data-has-picture="${picture}"]`);
      await stageWith(false).and(page.locator('[data-status="open"]')).waitFor();
      await chooseView(visitor, "Metadata");
      const look = async () => fromPng(await page.locator(".lens-metadata").screenshot());
      const before = await look();
      renderer.release();
      await stageWith(true).waitFor({ state: "attached" });
      const after = await look();
      const scene = { stage: { size: [before.width] }, tolerance: SAME };
      await compare(visitor, this.name, scene, after.pixels, before.pixels);
    },
  },
  {
    name: "a file that takes long to open says so, also to somebody who reads about another one",
    isOnce: true,
    async run(visitor) {
      const { page } = visitor;
      for (const view of ["2D", "Metadata"]) {
        const lens = heldBack();
        visitor.answer = async ({ file, part, give }) => {
          if (file === PHOTO && part === "lens") await lens.wait;
          return give();
        };
        await open(visitor, `${this.name}, ${view}`, CELLS, PHOTO);
        await chooseView(visitor, view);
        await chooseFile(visitor, PHOTO);
        // The first of them is only spoken.
        await page.getByText("Opening this file").last().waitFor();
        lens.release();
        await expectSight(visitor, this.name, { ...firstSight(PHOTO), hasPanel: false });
      }
    },
  },
  {
    name: "the previous viewer opens what this one cannot show, and what somebody wants there",
    isOnce: true,
    complaints: /415|422|LensRefusedError/,
    async run(visitor) {
      const { page } = visitor;
      const json = { "Content-Type": "application/json" };
      const empty = { format: "ultra-lens", version: 1, store: "lens/store/x/", metadata: {} };
      const cases = {
        "the server says nothing about it": { viewer: ({ give }) => give({ lens: undefined }) },
        "the server refuses it": { lens: ({ response }) => response.writeHead(415).end() },
        "the engine refuses it": {
          lens: ({ response }) => response.writeHead(200, json).end(JSON.stringify(empty)),
        },
      };
      for (const answers of Object.values(cases)) {
        const giveAsItIs = ({ give }) => give();
        visitor.answer = (asked) => (answers[asked.part] ?? giveAsItIs)(asked);
        await goTo(visitor, CELLS);
        await expectPrevious(visitor);
      }
      // Then it may show only a part of it.
      const broken = JSON.stringify({ error: "lens_unreadable", reason: "truncated" });
      visitor.answer = ({ part, response, give }) =>
        part === "lens" ? response.writeHead(422, json).end(broken) : give();
      await goTo(visitor, CELLS);
      await expectPrevious(visitor, "This file is damaged and may not be shown correctly.");
      visitor.answer = null;
      const sight = await open(visitor, this.name, CELLS);
      await type(visitor, "Slice", 3);
      await page.locator("[data-tile]").click({ button: "right" });
      await page.getByRole("menuitem", { name: "Use the previous viewer" }).click();
      await expectPrevious(visitor, "Use the new viewer");
      await page.getByRole("button", { name: "Use the new viewer" }).click();
      const again = await pointAway(visitor, { ...sight, point: sight.point.with(2, 2) });
      await expectSight(visitor, this.name, again);
    },
  },
  {
    name: "a browser that cannot draw in a worker gets the previous viewer, and no engine stays",
    isOnce: true,
    workers: 0,
    async run(visitor) {
      await visitor.page.addInitScript(() => {
        delete HTMLCanvasElement.prototype.transferControlToOffscreen;
      });
      await goTo(visitor, CELLS);
      await expectPrevious(visitor);
    },
  },
];
