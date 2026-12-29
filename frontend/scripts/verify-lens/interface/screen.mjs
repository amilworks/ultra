/** What is on the screen, and whether it is what the file holds. */
import assert from "node:assert/strict";
import { isDeepStrictEqual } from "node:util";

import { DAY, NIGHT } from "../../../design-system/tokens.mjs";
import { compare, difference } from "../pictures.mjs";
import { fromPng } from "../png.mjs";
import { until } from "./app.mjs";
import { paintSlice, partsOf } from "./paint.mjs";
import { paintVolume } from "./rays.mjs";
import {
  pixelsOf,
  placeUnder,
  scaleOf,
  shownAt,
  slabOf,
  slicesOf,
  sliceUnder,
} from "./sight.mjs";

/** The stage, what lies over it, and what the page says in words about it. */
export const stageOn = ({ page }) =>
  page.evaluate(() => {
    const all = (selector) => [...document.querySelectorAll(selector)];
    const boxOf = (element) => {
      const { x, y, width, height } = element.getBoundingClientRect();
      return { x, y, width, height };
    };
    const covers = all(".lens-over *").filter((element) => {
      const style = getComputedStyle(element);
      if (style.visibility !== "visible" || element.closest(".lens-corners")) return false;
      const hasWords = [...element.childNodes].some((node) => node.nodeType === Node.TEXT_NODE);
      const hasGround = !/^rgba\(.*, 0\)$/.test(style.backgroundColor);
      return hasWords || hasGround || element.matches("path, line");
    });
    const bar = document.querySelector(".viewer-scale-bar");
    return {
      ratio: window.devicePixelRatio,
      isDark: document.documentElement.dataset.theme === "dark",
      tiles: all("[data-tile]").map((tile) => {
        return { ...boxOf(tile), across: Number(tile.dataset.tile) };
      }),
      covers: covers.map(boxOf),
      bar: bar && {
        width: boxOf(bar.querySelector(".viewer-scale-bar-line")).width,
        text: bar.textContent,
      },
      words: {
        tiles: all("[data-tile]").map((tile) => tile.ariaLabel),
        fields: Object.fromEntries(
          all('.lens-panel input[aria-label][inputmode="numeric"]')
            .filter((field) => field.checkVisibility())
            .map(({ ariaLabel: name, value }) => {
              const [slider] = all(`.lens-panel [role="slider"][aria-label="${name}"]`);
              return [name, [value, slider.ariaValueText]];
            }),
        ),
        zoom: document.querySelector('[data-testid="viewer-zoom-readout"]')?.textContent,
        reading: all(".lens-reading .lens-steady > :last-child")
          .map(({ textContent }) => textContent)
          .join(" "),
      },
    };
  });

/** The window of the channel that the panel shows. */
export const windowOn = async ({ page }) => {
  const read = (name) =>
    page.locator(".lens-panel").getByRole("textbox", { name, exact: true }).inputValue();
  return [Number(await read("Darkest")), Number(await read("Brightest"))];
};

/** All words that can be read in a part of the page, line by line. Which ones are only spoken
 * depends on how long something took. */
export const linesIn = ({ page }, selector) =>
  page.evaluate((selector) => {
    const style = document.head.appendChild(document.createElement("style"));
    style.textContent = ".sr-only { display: none !important }";
    const { innerText = "" } = document.querySelector(selector) ?? {};
    style.remove();
    return innerText.split(/\s*\n\s*/).filter(Boolean);
  }, selector);

/** How large a slice is shown: 100% is a pixel for each sample, where samples are closest. In a
 * narrow or low tile there is no room for it, and in a volume less than in a slice. */
const zoomText = (sight, stage) => {
  const [first] = stage.tiles;
  const least = first?.across === 3 ? 132 : 112;
  if (!first || first.width < 300 || first.height < least) return undefined;
  if (sight.scale === null) return "Fit";
  const { right, down } = sight.file.slices[first.across];
  const closest = Math.min(sight.file.spacing[right[0]], sight.file.spacing[down[0]]);
  const percent = (100 * closest * stage.ratio) / scaleOf(sight, stage);
  return `${percent < 1000 ? Math.round(percent) : 100 * Math.round(percent / 100)}%`;
};

/** What is in the field for a slice or a time, and what its slider says. People count from 1. */
const counted = (index, count, more = "") => [String(index + 1), `${index + 1} of ${count}${more}`];

/** Which slices are shown as one, if there are several. */
const slabText = (sight, across) => {
  const [first, end] = slabOf(sight, across);
  return end - first > 1 ? `, ${first + 1}–${end}` : "";
};

/** What the words on the page have to be. */
const wordsFor = (sight, stage) => {
  const { file, view, point, time, shown, pointer } = sight;
  const under = pointer && sliceUnder(stage, pointer);
  const here = slicesOf(stage).map(({ across }) => ({ across, ...file.slices[across] }));
  const deep = here.filter(({ across }) => file.size[across] > 1);
  const fields = deep.map(({ across, slider }) => [
    view === "2d" ? "Slice" : slider,
    counted(point[across], file.size[across], slabText(sight, across)),
  ]);
  if (file.field?.count > 1) fields.push(["Field", counted(file.field.index, file.field.count)]);
  if (file.times > 1) {
    const since = `, ${(time * file.step).toFixed(1)} s`;
    fields.push(["Time", counted(time, file.times, since)]);
  }
  const isMarked = view === "slices" ? sight.hasLines : sight.isPointSet;
  const place = (under && placeUnder(sight, stage, pointer)) ?? (isMarked ? point : null);
  const valueAt = (channel) => {
    const { code, slice } = shownAt(sight, (under ?? here[0])?.across ?? 2, place, channel);
    const text = sight.isLabels ? `Label ${code}` : file.valueText(code);
    return text + (slice === undefined ? "" : `, slice ${slice + 1}`);
  };
  return {
    tiles: stage.tiles.map(({ across }) => {
      if (across === 3) return "Volume";
      if (file.size[across] === 1) return "Picture";
      return `${file.slices[across].name}, slice ${point[across] + 1} of ${file.size[across]}`;
    }),
    fields: sight.hasPanel ? Object.fromEntries(fields) : {},
    zoom: zoomText(sight, stage),
    reading: place ? [file.positionText(place), ...shown.map(valueAt)].join(" ") : "",
  };
};

/** So much of a tile may lie under something at most. */
const COVERED = 0.4;
/** Corners are round, and the line of the focus lies along the edges. */
const CORNER = 14;
const RIM = 4;
/** What lies there has soft edges, and a line is wider than the box around its path. */
const SOFT = 3;

/** The parts of a tile that nobody can compare, from its top left. */
const hiddenIn = ({ x, y, width, height }, covers) => {
  const [right, bottom] = [width - CORNER, height - CORNER];
  const corners = [[0, 0], [right, 0], [0, bottom], [right, bottom]];
  return [
    { x: 0, y: 0, width, height: RIM },
    { x: 0, y: height - RIM, width, height: RIM },
    { x: 0, y: 0, width: RIM, height },
    { x: width - RIM, y: 0, width: RIM, height },
    ...corners.map(([x, y]) => ({ x, y, width: CORNER, height: CORNER })),
    ...covers.map((box) => ({
      x: box.x - x - SOFT,
      y: box.y - y - SOFT,
      width: box.width + 2 * SOFT,
      height: box.height + 2 * SOFT,
    })),
  ];
};

/** Puts what is on the screen into these parts of the calculated picture. Returns how much of the
 * tile that is. */
const leaveOut = (tile, stage, expected, { pixels, width }) => {
  const { covers, ratio } = stage;
  const {
    first: [left, top],
    room: [columns, rows],
  } = pixelsOf(tile, stage);
  const isHidden = new Uint8Array(columns * rows);
  const within = (edge, most) => Math.min(Math.max(Math.round(edge * ratio), 0), most);
  for (const box of hiddenIn(tile, covers)) {
    const [from, to] = [box.x, box.x + box.width].map((edge) => within(edge, columns));
    const [first, last] = [box.y, box.y + box.height].map((edge) => within(edge, rows));
    for (let y = first; y < last && from < to; y += 1) {
      isHidden.fill(1, y * columns + from, y * columns + to);
      const line = (top + y) * width + left;
      expected.set(pixels.subarray(4 * (line + from), 4 * (line + to)), 4 * (line + from));
    }
  }
  return isHidden.reduce((sum, one) => sum + one, 0) / columns / rows;
};

/** Where a slice ends is certain. A ray may just touch a volume, or not. */
const toleranceOf = ({ view }, { width, height }) => {
  return { limit: 1, outliers: view === "volume" ? 9 / (width * height) : 0, mean: 1 };
};
/** A GPU finds the ends of a line only to a sixteenth of a pixel. */
const LINE_LIMIT = 16;

/** The screen and the stage in the same moment. */
const shoot = async (visitor) => {
  let stage = await stageOn(visitor);
  const look = async () => {
    const before = stage;
    const png = await visitor.page.screenshot();
    stage = await stageOn(visitor);
    return { before, png };
  };
  const isStill = ({ before }) => isDeepStrictEqual(before, stage);
  const { before, png } = await until(visitor, look, isStill);
  assert.deepEqual(stage, before, "what lies on the stage never comes to rest");
  return { stage, actual: fromPng(png) };
};

/** What should be on a screen instead of what is there. Only the slices can differ, or some pixels
 * of a volume. */
export const correct = (sight, stage, actual) => {
  const expected = Uint8Array.from(actual.pixels);
  const onScreen = { pixels: expected, width: actual.width };
  const tiles = sight.view === "volume" ? stage.tiles : slicesOf(stage);
  const covered = tiles.map((tile) => {
    if (tile.across === 3) paintVolume(sight, tile, stage, onScreen);
    else {
      const { viewer, viewerPending } = stage.isDark ? NIGHT : DAY;
      const plain = { ground: partsOf(viewer), missing: partsOf(viewerPending) };
      for (const at of paintSlice(sight, tile, stage, plain, onScreen)) {
        const [seen, right] = [actual.pixels, expected].map((all) => all.subarray(at, at + 4));
        if (seen.every((value, i) => Math.abs(value - right[i]) <= LINE_LIMIT)) right.set(seen);
      }
    }
    return leaveOut(tile, stage, expected, actual);
  });
  return { expected, covered: Math.max(...covered) };
};

const lookAt = async (visitor, sight) => {
  const { stage, actual } = await shoot(visitor);
  return { stage, actual, ...correct(sight, stage, actual) };
};

const UNITS = { nm: 0.001, µm: 1, mm: 1000, cm: 10_000, voxels: 1, px: 1 };

/** What is wrong with the scale, which has to be as long as it says. */
const barFault = (sight, stage) => {
  const [, number, unit] = /^([\d.]+) (.+)$/.exec(stage.bar?.text ?? "") ?? [];
  if (!UNITS[unit]) return `the scale says "${stage.bar?.text}"`;
  const said = (Number(number) * UNITS[unit]) / UNITS[sight.file.unit];
  const length = stage.bar.width * scaleOf(sight, stage);
  if (Math.abs(length / said - 1) < 0.02) return null;
  return `the scale says ${stage.bar.text} and is ${length.toFixed(3)} ${sight.file.unit} long`;
};

/** Waits until the words on the page belong to what has to be seen. */
export const expectWords = async (visitor, title, sight, find = () => sight) => {
  const read = async () => {
    const stage = await stageOn(visitor);
    return [stage.words, wordsFor(await find(), stage)];
  };
  // An empty page has no wrong words either.
  const isRight = ([actual, right]) =>
    actual.tiles.length > 0 && isDeepStrictEqual(actual, right);
  const [actual, right] = await until(visitor, read, isRight);
  assert.ok(actual.tiles.length > 0, `${title}: there is no picture`);
  assert.deepEqual({ title, ...actual }, { title, ...right });
};

/** Waits until the picture on the screen is what the file holds. */
const expectPixels = async (visitor, title, find) => {
  const look = async () => {
    const sight = await find();
    const { stage, actual, expected, covered } = await lookAt(visitor, sight);
    const tolerance = toleranceOf(sight, actual);
    const { isRight } = difference(expected, actual.pixels, tolerance);
    return { isRight, fault: barFault(sight, stage), tolerance, actual, expected, covered };
  };
  const seen = await until(visitor, look, ({ isRight, fault }) => isRight && !fault);
  const { isRight, fault, tolerance, actual, expected, covered } = seen;
  const scene = { stage: { size: [actual.width, actual.height] }, tolerance };
  if (!isRight) await compare(visitor, title, scene, actual.pixels, expected);
  assert.equal(fault, null);
  assert.ok(covered < COVERED, `${Math.round(covered * 100)} % of a slice is covered`);
};

/** Waits until picture and words are what the file holds. `find` finds what has to be seen, if
 * that is known only from the page. */
export const expectSight = async (visitor, title, sight, find = () => sight) => {
  await expectWords(visitor, title, sight, find);
  await expectPixels(visitor, title, find);
};
