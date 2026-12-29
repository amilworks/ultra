/** What the hands of somebody do, and what has to be seen afterwards. */
import { goTo } from "./app.mjs";
import { expectSight, expectWords, stageOn, windowOn } from "./screen.mjs";
import { firstSight, pointOf } from "./sight.mjs";

/** Opens files, waits until the first one is there, and returns what is to be seen of it. */
export const open = async (visitor, title, ...files) => {
  await goTo(visitor, ...files);
  const sight = firstSight(files[0]);
  await expectSight(visitor, `${title}, opened`, sight);
  return sight;
};

/** Does so with a file that does not say how bright it is. All its channels have the window that is
 * found and stands in the panel. `other` is what is seen otherwise than of most files. */
export const openUnknown = async (visitor, title, file, other = {}) => {
  await goTo(visitor, file);
  let sight = { ...firstSight(file), ...other };
  const find = async () => {
    const window = await windowOn(visitor);
    sight = { ...sight, windows: file.channels.map(() => window) };
    return sight;
  };
  await expectSight(visitor, `${title}, opened`, sight, find);
  await visitor.page.getByRole("radio", { name: "Auto", checked: true }).waitFor();
  return sight;
};

/** Opens one on a stage that is too low for its picture to be compared. */
export const openLow = async (visitor, file) => {
  await goTo(visitor, file);
  await visitor.page.locator('.lens-stage[data-has-picture="true"]').waitFor();
  const sight = firstSight(file);
  await expectWords(visitor, `${file.name}, opened`, sight);
  return sight;
};

/** The interface takes a pointer to be in the middle of a pixel of the screen. */
export const inPixel = (at, ratio = 1) => at.map((edge) => (Math.floor(edge * ratio) + 0.5) / ratio);

/** Moves the mouse to a place in the slice across an axis. It may lie beside the middle of a
 * sample. */
export const pointAt = async (visitor, sight, across, place) => {
  const stage = await stageOn(visitor);
  const pointer = inPixel(pointOf(sight, stage, across, place), stage.ratio);
  await visitor.page.mouse.move(...pointer);
  return { ...sight, pointer };
};

/** Takes the mouse off the picture. */
export const pointAway = async ({ page }, sight) => {
  await page.mouse.move(2, 2);
  return { ...sight, pointer: null };
};

/** A click there puts the point into the sample. */
export const clickAt = async (visitor, sight, across, place) => {
  const pointed = await pointAt(visitor, sight, across, place);
  await visitor.page.mouse.click(...pointed.pointer);
  const { right, down } = sight.file.slices[across];
  const point = [...sight.point];
  for (const [axis] of [right, down]) point[axis] = Math.round(place[axis]);
  return { ...pointed, point, isPointSet: true };
};

/** Writes into a field of the panel. The keys mean something else on a picture. */
export const type = async ({ page }, name, text) => {
  const field = page.locator(".lens-panel").getByRole("textbox", { name, exact: true });
  await field.click();
  for (const key of ["ControlOrMeta+a", ...String(text), "Enter"]) await field.press(key);
};

/** Writes down in `window.times` when the panel shows which time. The next one may be there before the
 * page has been refreshed. Runs in the page. */
export const watchTimes = () => {
  const slider = document.querySelector('.lens-panel [role="slider"][aria-label="Time"]');
  window.times = [];
  const look = () => {
    window.times.push({ time: Number(slider.ariaValueNow), now: performance.now() });
  };
  look();
  new MutationObserver(look).observe(slider, { attributeFilter: ["aria-valuenow"] });
};

/** The views of the file, and not what there is to choose in one of them. */
export const viewsOn = ({ page }) => page.getByRole("tablist", { name: "View", exact: true });

export const chooseView = (visitor, name) =>
  viewsOn(visitor).getByRole("tab", { name, exact: true }).click();

/** Goes to another of the files that are open. */
export const chooseFile = ({ page }, { name }) => page.getByRole("tab", { name }).click();

/** Opens everything that is folded away in the panel. */
export const unfold = async ({ page }) => {
  for (const name of ["Cutaway", "More contrast", "More"]) {
    const fold = page.locator(".lens-panel").getByRole("button", { name, exact: true });
    if ((await fold.count()) === 0) continue;
    if ((await fold.getAttribute("aria-expanded")) !== "true") await fold.click();
  }
};

/** Drags the mouse from one place on the page to another, in steps. */
export const drag = async ({ page }, from, to, steps = 4) => {
  await page.mouse.move(...from);
  await page.mouse.down();
  await page.mouse.move(...to, { steps });
  await page.mouse.up();
};

/** Drags the mouse from the middle of an element. Returns where it is then. */
export const dragFrom = async (visitor, element, [right, down], steps) => {
  const { x, y, width, height } = await element.boundingBox();
  const from = [x + width / 2, y + height / 2];
  const to = [from[0] + right, from[1] + down];
  await drag(visitor, from, to, steps);
  return to;
};
