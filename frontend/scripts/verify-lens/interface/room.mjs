/** Whether everything has its place: on a large screen, on a small one, and under a finger. */
import assert from "node:assert/strict";

import { expectCount } from "../browsers.mjs";
import { goTo, until } from "./app.mjs";
import { CELLS, HEAD, METAL, SCREEN } from "./files.mjs";
import { chooseView, inPixel, openLow, pointAt, type, unfold } from "./hands.mjs";
import { expectWords, stageOn } from "./screen.mjs";
import { loseChannels } from "./server.mjs";
import { firstSight, placeUnder } from "./sight.mjs";
import { fingersOf, PHONE } from "./touch.mjs";

/** What is wrong with the places of the controls. A finger needs so many pixels around the middle
 * of one. Runs in the page. */
const controlFaults = (finger) => {
  const { controlsIn, faultsOf, isHit, nameOf, show } = window.eyes;
  return controlsIn(document.querySelector(".viewer-workspace")).flatMap((control) => {
    show(control);
    const faults = faultsOf(control);
    if (getComputedStyle(control).pointerEvents === "none") return faults;
    const { left, top, width, height } = control.getBoundingClientRect();
    const reach = (right, down) => {
      const [x, y] = [left + width / 2, top + height / 2];
      let far = 0;
      while (far < finger && isHit(control, x + right * (far + 1), y + down * (far + 1))) far += 1;
      return far;
    };
    const room = [reach(-1, 0) + 1 + reach(1, 0), reach(0, -1) + 1 + reach(0, 1)];
    if (Math.min(...room) >= finger) return faults;
    return [...faults, `a finger has ${room.join(" x ")} for ${nameOf(control)}`];
  });
};

/** What is wrong with the places of the words. Runs in the page. */
const wordFaults = () => {
  const { controlsIn, hasRoom, isSeen, nameOf, partsAbove, roomOf, show } = window.eyes;
  const viewer = document.querySelector(".viewer-workspace");
  const faults = [];
  /** Where something is seen, as if nothing was scrolled. */
  const placeOf = (node, box) => {
    const room = roomOf(node);
    const parts = partsAbove(node.parentElement);
    const x = parts.reduce((sum, { scrollLeft }) => sum + scrollLeft, 0);
    const y = parts.reduce((sum, { scrollTop }) => sum + scrollTop, 0);
    return {
      left: Math.max(box.left, room.left) + x,
      top: Math.max(box.top, room.top) + y,
      right: Math.min(box.right, room.right) + x,
      bottom: Math.min(box.bottom, room.bottom) + y,
    };
  };
  const controls = controlsIn(viewer)
    .filter(({ role }) => role !== "application")
    .map((node) => {
      show(node);
      const at = placeOf(node, node.getBoundingClientRect());
      return { node, name: nameOf(node), at };
    });
  const texts = document.createTreeWalker(viewer, NodeFilter.SHOW_TEXT);
  const words = [];
  while (texts.nextNode()) {
    const node = texts.currentNode;
    const element = node.parentElement;
    if (!node.data.trim() || !isSeen(element)) continue;
    show(element);
    const range = document.createRange();
    range.selectNodeContents(node);
    const box = range.getBoundingClientRect();
    // Some names are longer than their place, and end with three dots.
    const isShortened = partsAbove(element)
      .slice(0, 3)
      .some((part) => getComputedStyle(part).textOverflow === "ellipsis");
    if (!isShortened && !hasRoom(node, box)) faults.push(`"${node.data}" is cut off`);
    words.push({ node, name: node.data, at: placeOf(node, box) });
  }
  for (const [number, one] of words.entries()) {
    for (const other of [...words.slice(number + 1), ...controls]) {
      if (other.node.contains(one.node)) continue;
      const width = Math.min(one.at.right, other.at.right) - Math.max(one.at.left, other.at.left);
      const height = Math.min(one.at.bottom, other.at.bottom) - Math.max(one.at.top, other.at.top);
      if (width > 2 && height > 4) faults.push(`"${one.name}" lies on "${other.name}"`);
    }
  }
  return faults;
};

/** Which pieces of the glass over the picture lie on each other, or in the middle of a slice, where
 * all of a flat one is. Runs in the page. */
const glassFaults = () => {
  const { isSeen } = window.eyes;
  const nameOf = ({ classList }) => [...classList].find((name) => /^(lens|viewer)-/.test(name));
  const pieces = [...document.querySelectorAll(".lens-over *")].filter(
    (part) => getComputedStyle(part).backgroundColor !== "rgba(0, 0, 0, 0)" && isSeen(part),
  );
  const onOthers = pieces.flatMap((one, number) =>
    pieces.slice(number + 1).flatMap((other) => {
      const [a, b] = [one, other].map((piece) => piece.getBoundingClientRect());
      const width = Math.min(a.right, b.right) - Math.max(a.left, b.left);
      const height = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
      if (one.contains(other) || width < 1 || height < 1) return [];
      const size = `${Math.round(width)} x ${Math.round(height)} px`;
      return [`${nameOf(one)} lies on ${nameOf(other)}, ${size}`];
    }),
  );
  const middles = [...document.querySelectorAll("[data-tile]")].map((tile) => {
    const { left, right, top, bottom } = tile.getBoundingClientRect();
    return { left, right, y: (top + bottom) / 2 };
  });
  const isInMiddle = (piece) => {
    const { left, right, top, bottom } = piece.getBoundingClientRect();
    return middles.some((at) => left < at.right && right > at.left && top < at.y && bottom > at.y);
  };
  // The letters of a patient are small, and belong there.
  const words = pieces.filter((piece) => !piece.matches(".viewer-orientation-label"));
  const inMiddle = words.filter(isInMiddle).map((piece) => `${nameOf(piece)} is in the middle`);
  return [...onOthers, ...inMiddle];
};

/** Whether an element is all in sight. Runs in the page. */
const isInSight = (element) => window.eyes.hasRoom(element, element.getBoundingClientRect());

/** What is wrong with a layer that has opened over the page, and with the choices in it. Runs in
 * the page. */
const layerFaults = (layer) => {
  const { controlsIn, faultsOf, show } = window.eyes;
  const choices = layer.querySelectorAll('[role="option"]:not([aria-disabled="true"])');
  return [...controlsIn(layer), ...choices].flatMap((control) => {
    show(control);
    return faultsOf(control);
  });
};

/** The buttons that stand in one line with the first one, from left to right. Runs in the page. */
const lineOf = (toolbar) => {
  const buttons = [...toolbar.querySelectorAll("button")];
  // It may be there before they are.
  if (buttons.length === 0) return [];
  const { top, bottom } = buttons[0].getBoundingClientRect();
  const isBeside = (button) => {
    const box = button.getBoundingClientRect();
    return box.width > 0 && Math.abs(box.top + box.bottom - top - bottom) < 2;
  };
  return buttons.filter(isBeside).map((button) => window.eyes.nameOf(button));
};

/** What can be scrolled sideways. Runs in the page. */
const sidewaysFaults = () => {
  const viewer = document.querySelector(".viewer-workspace");
  return [document.documentElement, viewer, ...viewer.querySelectorAll("*")]
    .filter((part) => {
      const { overflowX } = getComputedStyle(part);
      const scrolls = part === document.documentElement || ["auto", "scroll"].includes(overflowX);
      return scrolls && part.clientWidth > 1 && part.scrollWidth > part.clientWidth + 1;
    })
    .map((part) => `${part.className || part.tagName} scrolls sideways to ${part.scrollWidth} px`);
};

/** The views, and what comes last in each. */
const VIEWS = {
  "2D": ".viewer-scale-bar",
  Slices: ".lens-label >> nth=2",
  Volume: ".lens-axes",
  Data: ".lens-data .viewer-hdf-stage",
  Metadata: ".lens-metadata",
};

/** Beside five views a phone has no room for the button, but the menu has it, too. */
const fillScreen = async (page) => {
  const button = page.getByRole("button", { name: "Full screen" });
  if (await button.isVisible()) return button.click();
  await page.getByRole("button", { name: "More actions" }).click();
  return page.getByRole("menuitem", { name: "Full screen" }).click();
};

/** Looks at everything in all views of files with long names and many numbers. */
const expectRoom = async (visitor, finger = 0) => {
  const { page } = visitor;
  // In full screen the zoom would go away after a while, and with it what is wrong there.
  await page.emulateMedia({ reducedMotion: "reduce" });
  const find = async () => [
    ...(await page.evaluate(controlFaults, finger)),
    ...(await page.evaluate(wordFaults)),
    ...(await page.evaluate(glassFaults)),
    ...(await page.evaluate(sidewaysFaults)),
  ];
  const expectNoFaults = async (where) =>
    assert.deepEqual(await until(visitor, find, (all) => all.length === 0), [], where);
  for (const files of [[SCREEN, CELLS], [HEAD], [METAL]]) {
    await goTo(visitor, ...files);
    // The last numbers are the longest ones.
    const [{ size, times }] = files;
    await type(visitor, "Slice", size[2]);
    if (times > 1) await type(visitor, "Time", times);
    for (const [view, last] of Object.entries(VIEWS)) {
      if (view === "Data" && files[0] !== METAL) continue;
      await chooseView(visitor, view);
      await page.locator(last).waitFor();
      await unfold(visitor);
      await expectNoFaults(`${files[0].name}, ${view}`);
    }
    for (const view of ["Slices", "2D"]) {
      await chooseView(visitor, view);
      if (view === "Slices") await fillScreen(page);
      await page.locator('.lens-shell[data-viewer-fullscreen="true"]').waitFor();
      await page.locator(VIEWS[view]).waitFor();
      await expectNoFaults(`${files[0].name}, ${view} in full screen`);
    }
    // The zoom has more digits then.
    const closer = page.getByRole("button", { name: "Zoom in" });
    for (let step = 0; step < 3; step += 1) await closer.click();
    await expectNoFaults(`${files[0].name}, larger in full screen`);
  }
};

/** Which pieces of the glass lie on each other. A small tile has nothing free in its middle. */
export const coveredOn = async ({ page }) =>
  (await page.evaluate(glassFaults)).filter((fault) => fault.includes(" lies on "));

/** All that is written on the picture can be read, and what is under the pointer is among it. */
const expectAllRead = async (visitor, title, sight) => {
  await expectWords(visitor, title, sight);
  const find = async () => {
    const isRead = await visitor.page.locator(".lens-reading").evaluate(isInSight);
    return [...(await coveredOn(visitor)), ...(isRead ? [] : ["the reading waits"])];
  };
  assert.deepEqual(await until(visitor, find, (all) => all.length === 0), [], title);
};

export const ROOM = [
  {
    name: "on a large screen nothing is covered, cut off or wider than the window",
    isOnce: true,
    screen: [1440, 900],
    run: (visitor) => expectRoom(visitor),
  },
  {
    name: "on a small screen nothing is covered, cut off or wider than the window",
    isOnce: true,
    screen: [1024, 768],
    async run(visitor) {
      await visitor.page.emulateMedia({ colorScheme: "dark" });
      await expectRoom(visitor);
    },
  },
  {
    name: "on a phone nothing is covered or cut off, and a finger finds every control",
    isOnce: true,
    ...PHONE,
    run: (visitor) => expectRoom(visitor, 44),
  },
  {
    name: "on every phone the views and the buttons beside them stand in one line",
    isOnce: true,
    ...PHONE,
    async run(visitor) {
      const { page } = visitor;
      const find = async () => [
        ...(await page.locator(".viewer-surface-toolbar").evaluate(lineOf)),
        ...(await page.evaluate(controlFaults, 44)),
        ...(await page.evaluate(sidewaysFaults)),
      ];
      const expectLine = async (all) => {
        for (const width of [360, 375, 390, 412, 440]) {
          await page.setViewportSize({ width, height: 700 });
          const isRight = (found) => found.join() === all.join();
          assert.deepEqual(await until(visitor, find, isRight), all, `${width} px`);
        }
      };
      await goTo(visitor, HEAD);
      await expectLine(["2D", "Slices", "Volume", "Metadata", "Full screen", "More actions"]);
      // Beside five views there is room for one button.
      await goTo(visitor, METAL);
      const views = ["2D", "Slices", "Volume", "Data", "Metadata"];
      await expectLine([...views, "More actions"]);
      await fillScreen(page);
      await expectLine([...views, "Exit full screen"]);
    },
  },
  {
    name: "above a narrow row of slices the zoom leaves every name in sight",
    isOnce: true,
    screen: [720, 480],
    async run(visitor) {
      const { page } = visitor;
      await goTo(visitor, HEAD);
      await chooseView(visitor, "Slices");
      await expectCount(visitor, "slices", 3, () => page.locator("[data-tile]").count());
      const find = () => coveredOn(visitor);
      assert.deepEqual(await until(visitor, find, (all) => all.length === 0), []);
    },
  },
  {
    name: "in a narrow slice a long name without a space is not cut off, and the scale waits",
    ...PHONE,
    isOnce: true,
    complaints: /Failed to load resource/,
    async run(visitor) {
      const { page } = visitor;
      const [, { path, name }] = SCREEN.images;
      visitor.answer = ({ request, response, give }) => {
        if (!request.url.endsWith(`?image=${path}`)) return give();
        const body = JSON.stringify({ error: "lens_unreadable", reason: "no_coarse_level" });
        return response.writeHead(422, { "Content-Type": "application/json" }).end(body);
      };
      await goTo(visitor, SCREEN);
      await chooseView(visitor, "Slices");
      const words = page.locator(".lens-words", { hasText: name });
      const scale = page.locator(".lens-words ~ .viewer-scale-bar");
      const find = async () => [
        ...(await coveredOn(visitor)),
        ...((await words.evaluate(isInSight)) ? [] : ["the words are cut off"]),
      ];
      // The slices of a larger phone have room for both.
      for (const [screen, isBeside] of [[PHONE.screen, false], [[430, 932], true]]) {
        const [width, height] = screen;
        await page.setViewportSize({ width, height });
        await page.getByRole("combobox", { name: "Picture" }).click();
        await page.getByRole("option", { name }).click();
        await words.waitFor();
        // The scale comes after them, with the picture.
        await scale.waitFor({ state: "attached" });
        // They are gone after 8 s.
        const faults = await until({ patienceMs: 4000 }, find, (all) => all.length === 0);
        assert.deepEqual(faults, []);
        assert.equal(await scale.isVisible(), isBeside, `${width} × ${height}`);
      }
    },
  },
  {
    name: "beside short words the scale stays, and two long names have its place if they need it",
    ...PHONE,
    isOnce: true,
    complaints: /Failed to load resource/,
    async run(visitor) {
      const { page } = visitor;
      const expectScale = async (isBeside, title) => {
        await page.locator(".lens-words", { hasText: "couldn’t be loaded" }).waitFor();
        const scale = page.locator(".lens-words ~ .viewer-scale-bar");
        await scale.waitFor({ state: "attached" });
        const find = async () => [await scale.isVisible(), ...(await coveredOn(visitor))];
        const isRight = ([isVisible, ...faults]) => isVisible === isBeside && faults.length === 0;
        assert.deepEqual(await until(visitor, find, isRight), [isBeside], title);
      };
      visitor.answer = loseChannels([1], 500);
      await goTo(visitor, CELLS);
      await chooseView(visitor, "Slices");
      await expectScale(true, "Actin");
      // A small phone, between the bars of its browser.
      await page.setViewportSize({ width: 375, height: 553 });
      visitor.answer = loseChannels([0, 1], 500);
      await goTo(visitor, SCREEN);
      await chooseView(visitor, "Slices");
      await page.getByRole("button", { name: "Full screen" }).click();
      await expectScale(false, "two long names");
    },
  },
  {
    name: "an enlarged page is one column, and the wheel leads past the picture and back",
    isOnce: true,
    screen: [480, 263],
    async run(visitor) {
      const { page } = visitor;
      const sight = firstSight(CELLS);
      const scrollTo = async (pixels, part) => {
        await page.mouse.wheel(0, pixels);
        const find = () => part.evaluate(isInSight);
        assert.ok(await until(visitor, find, Boolean), `the wheel does not lead to ${part}`);
      };
      // To 300 % and to 400 %.
      for (const [width, height] of [[480, 263], [320, 256]]) {
        await page.setViewportSize({ width, height });
        await goTo(visitor, CELLS);
        await expectWords(visitor, this.name, sight);
        // The picture leaves a strip of all that can be seen, for what comes before or after it.
        const all = await page.locator(".viewer-workspace").boundingBox();
        const stage = await page.locator(".lens-stage").boundingBox();
        assert.deepEqual([stage.width, stage.height], [all.width, all.height - 32]);
        await page.mouse.move(stage.x + 10, stage.y + 10);
        await scrollTo(stage.height + 80, page.getByRole("heading", { name: "Position" }));
        await scrollTo(-2 * stage.height, page.getByRole("tab", { name: "2D" }));
        // No slice has gone by meanwhile.
        await expectWords(visitor, this.name, sight);
      }
      await type(visitor, "Slice", 3);
      await expectWords(visitor, this.name, { ...sight, point: sight.point.with(2, 2) });
      // Metadata takes the place of both and begins at its top, wherever somebody was.
      await chooseView(visitor, "Metadata");
      const name = visitor.page.locator(".lens-metadata").getByText("Name", { exact: true });
      assert.ok(await name.evaluate(isInSight), "Metadata does not begin with the name");
    },
  },
  {
    name: "on an enlarged page all that is written on the picture can be read",
    isOnce: true,
    screen: [320, 200],
    async run(visitor) {
      const { page } = visitor;
      // Beside the zoom, where the slice begins.
      const places = [[CELLS, [2, 13, 5]], [HEAD, [17, 19, 6]]];
      for (const [width, height] of [[320, 200], [360, 225], [320, 256], [480, 300]]) {
        await page.setViewportSize({ width, height });
        for (const [file, place] of places) {
          const first = await openLow(visitor, file);
          await page.locator(".lens-stage").scrollIntoViewIfNeeded();
          const sight = await pointAt(visitor, first, 2, place);
          await expectAllRead(visitor, `${file.name}, ${width} x ${height}`, sight);
        }
      }
    },
  },
  {
    name: "so it can on a small phone that is held sideways",
    isOnce: true,
    isTouch: true,
    screen: [740, 280],
    async run(visitor) {
      const fingers = await fingersOf(visitor);
      for (const file of [CELLS, HEAD]) {
        const sight = await openLow(visitor, file);
        const stage = await stageOn(visitor);
        const [{ x, y, width, height }] = stage.tiles;
        const at = inPixel([x + 0.4 * width, y + 0.7 * height]);
        await fingers.down(at);
        await fingers.up();
        const point = placeUnder(sight, stage, at);
        await expectAllRead(visitor, file.name, { ...sight, point, isPointSet: true });
      }
    },
  },
  {
    name: "what opens from the panel fits into a low window, and its search stays in its place",
    isOnce: true,
    screen: [740, 280],
    async run(visitor) {
      const { page } = visitor;
      // It does not settle into its place then.
      await page.emulateMedia({ reducedMotion: "reduce" });
      await goTo(visitor, SCREEN);
      const expectFits = async (name) => {
        const layer = page.getByRole("dialog", { name });
        await layer.waitFor();
        const find = () => layer.evaluate(layerFaults);
        assert.deepEqual(await until(visitor, find, (all) => all.length === 0), [], name);
      };
      const color = `Color of ${SCREEN.channels[0].name}`;
      await page.getByRole("button", { name: color }).click();
      await expectFits(color);
      await page.keyboard.press("Escape");
      await page.getByRole("button", { name: "Choose channels" }).click();
      await expectFits("Choose channels");
      const field = page.getByPlaceholder("Find a channel");
      const place = await field.boundingBox();
      await field.pressSequentially("11B-12");
      await expectCount(visitor, "channels", 1, () => page.getByRole("option").count());
      assert.deepEqual(await field.boundingBox(), place);
    },
  },
  {
    name: "the dialog for a video fits on a phone that is held sideways, with the longest numbers",
    isOnce: true,
    ...PHONE,
    screen: [844, 330],
    async run(visitor) {
      const { page } = visitor;
      await goTo(visitor, SCREEN);
      await page.getByRole("button", { name: "More actions" }).click();
      await page.getByRole("menuitem", { name: "Save video" }).click();
      const dialog = page.getByRole("dialog", { name: "Save video" });
      await dialog.getByRole("radio", { name: "Time" }).click();
      assert.equal(await dialog.getByRole("textbox", { name: "To" }).inputValue(), "12000");
      const find = () => dialog.evaluate(layerFaults);
      assert.deepEqual(await until(visitor, find, (all) => all.length === 0), []);
    },
  },
];
