import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { DisplayWindow } from "../../engine/protocol";
import { chooseActive, chooseView, setSlice, setWindow, toggleChannel } from "../../model/state";
import {
  CELLS,
  COLOR_STACK,
  contrastLike,
  DEEP_PHOTO,
  ORGANS,
  PHOTO,
  renderInLens,
  reportOn,
  SCAN,
  sessionFor,
  type FileLike,
} from "../../testing";
import type { LensSession } from "../../session/session";
import { LensProvider } from "../context";
import { Panel } from "./Panel";
import {
  at,
  choose,
  click,
  enter,
  field,
  groups,
  marked,
  namesOf,
  open,
  openPanel,
  press,
  release,
} from "./testing";

/** Numbers from 0 to 1, as programs that learn write them. */
const FLOATS: FileLike = { size: [512, 512, 1], dataType: "float32" };
/** A detector that counts further than 16 bits. */
const DETECTOR: FileLike = { size: [512, 512, 1], dataType: "uint32" };

/** Opens a file and answers what it asks about its samples. */
const openSeen = async (
  like: FileLike,
  [low, high]: [number, number],
  auto: DisplayWindow = { low, high },
  looksLikeLabels = false,
) => {
  const panel = openPanel(like);
  panel.see(low, high);
  await act(async () => {
    for (const { answer } of panel.engine.contrasts) {
      answer(contrastLike(auto, { range: { low, high }, looksLikeLabels }));
    }
  });
  return panel;
};

describe("Contrast", () => {
  it("is for one channel at a time, and says for which if several are shown", () => {
    const { state, apply } = openPanel(CELLS);
    const list = () => screen.getByRole("combobox", { name: "Channel" });
    expect(list()).toHaveTextContent("DAPI");
    expect(field("Brightest")).toHaveValue("2000");
    open("Channel");
    expect(namesOf("option")).toEqual(["DAPI", "GFP", "Channel 3"]);
    click("option", "GFP");
    expect(field("Brightest")).toHaveValue("900");
    // One that is switched on for the first time becomes the one.
    click("checkbox", "Cy5");
    expect(list()).toHaveTextContent("Cy5");
    for (const channel of [1, 2, 3]) apply(toggleChannel(channel));
    expect(state().shown).toEqual([0]);
    expect(screen.queryByRole("combobox", { name: "Channel" })).toBeNull();
  });

  it("begins at 0 where the file means 0, and not at what calculating leaves", async () => {
    const channels = [{ scale: { slope: 0.01, intercept: -273.15 } }];
    await openSeen({ size: [512, 512, 1], channels }, [27315 * 0.01 - 273.15, 30]);
    expect(field("Darkest")).toHaveValue("0");
    expect(at("Darkest")).toBe("0");
  });

  it.each([
    ["with more than 8 bits", DEEP_PHOTO, 3000, 4095],
    ["in a stack", COLOR_STACK, 30, 60],
    ["in a series", { ...PHOTO, times: 5 }, 30, 60],
  ])("is one for all three colours of pictures %s, and only a window", async (_, like, most, next) => {
    const { state } = await openSeen(like, [0, most]);
    expect(field("Brightest")).toHaveValue(String(most));
    enter("Brightest", String(next));
    expect(state().channels.map(({ window }) => window?.high)).toEqual([next, next, next]);
    expect(screen.queryByRole("combobox", { name: "Channel" })).toBeNull();
    expect(screen.queryByRole("button", { name: "More contrast" })).toBeNull();
  });

  it("is not there for labels and photos", () => {
    const { unmount } = openPanel(ORGANS);
    expect(groups()).not.toContain("Contrast");
    unmount();
    // It has a panel only because there is another one.
    openPanel({ ...PHOTO, images: ["0", "1"].map((path) => ({ path, name: null })) });
    expect(groups()).not.toContain("Contrast");
  });
});

describe("the two numbers", () => {
  it("are the darkest and the brightest value", () => {
    const { state } = openPanel(CELLS);
    enter("Darkest", "-20.5");
    enter("Brightest", "1200");
    expect(state().channels[0].window).toEqual({ low: -20.5, high: 1200 });
    enter("Brightest", "bright");
    expect(field("Brightest")).toHaveValue("1200");
  });

  it("take the other one along when they are moved past it", () => {
    const { state } = openPanel(CELLS);
    enter("Darkest", "3000");
    expect(state().channels[0].window).toEqual({ low: 3000, high: 3000 });
    enter("Brightest", "50");
    expect(state().channels[0].window).toEqual({ low: 50, high: 50 });
  });

  const rooms = () => [field("Darkest"), field("Brightest")].map(({ style }) => style.width);

  it("have room for a fraction before any is known, so that nothing below them moves", async () => {
    const { see } = openPanel(FLOATS);
    expect(rooms()).toEqual(["8ch", "8ch"]);
    see(-1.97132, 0.147461);
    expect(rooms()).toEqual(["8ch", "8ch"]);
  });

  it("have room for the longest one a handle can give them, so that none is cut off", async () => {
    const { apply } = await openSeen(DETECTOR, [0, 2 ** 32], { low: 12, high: 900 });
    expect(field("Brightest")).toHaveValue("900");
    expect(rooms()).toEqual(["10ch", "10ch"]);
    apply(setWindow(0, { low: -1.234567e-10, high: 900 }));
    expect(field("Darkest")).toHaveValue("-1.23457e-10");
    expect(rooms()).toEqual(["12ch", "12ch"]);
  });

  it("are level and width where the windows of CT are offered", async () => {
    const { state } = await openSeen(SCAN, [-1000, 1500]);
    expect(namesOf("textbox", "Contrast")).toHaveLength(2);
    expect([field("Level"), field("Width")].map(({ value }) => value)).toEqual(["40", "80"]);
    enter("Level", "60");
    enter("Width", "200");
    expect(state().channels[0].window).toEqual({ low: -40, high: 160 });
  });
});

describe("a channel whose window is not known yet", () => {
  it("has no line, no numbers and no mark, and the place for them is kept", () => {
    openPanel(SCAN);
    expect(namesOf("slider", "Contrast")).toEqual([]);
    expect(field("Darkest")).toBeDisabled();
    expect(field("Darkest")).toHaveValue("");
    expect(screen.getByRole("radio", { name: "Full" })).toHaveAttribute("aria-disabled", "true");
    expect(marked("Window")).toEqual([]);
  });

  it("marks none of the windows as long as the one in use only stands in for it", () => {
    const [present] = sessionFor(SCAN).session.state.get().channels;
    const standIn = { ...present, window: { low: 0, high: 1000 }, isProvisional: true };
    const { see } = openPanel(SCAN, { channels: [standIn] });
    see(0, 1000);
    expect(field("Brightest")).toHaveValue("1000");
    expect(marked("Window")).toEqual([]);
  });
});

describe("the line", () => {
  it("shows the window and half its width on either side", async () => {
    const { apply } = await openSeen(SCAN, [-1000, 1500]);
    expect(namesOf("slider", "Contrast")).toEqual(["Darkest", "Brightest"]);
    expect([at("Darkest"), at("Brightest")]).toEqual(["0", "80"]);
    press("Darkest", "Home");
    expect(at("Darkest")).toBe("-40");
    release("Darkest", "Home");
    apply(setSlice(2, 3));
    press("Brightest", "End");
    // From −40 to 80 is 120, and half of that again.
    expect(at("Brightest")).toBe("140");
  });

  it("stays as it is while a handle is held, and has its new scale once it is let go", async () => {
    const { engine } = await openSeen(SCAN, [-1000, 1500]);
    expect(engine.measures).toHaveLength(1);
    press("Brightest", "ArrowLeft", 2);
    expect(at("Brightest")).toBe("78");
    expect(engine.measures).toHaveLength(1);
    release("Brightest", "ArrowLeft");
    expect(engine.measures.map(({ range }) => range)).toEqual([
      { low: -40, high: 120 },
      { low: -39, high: 117 },
    ]);
  });

  it("is let go when the group goes away under the hand", async () => {
    const { engine, session, unmount } = await openSeen(SCAN, [-1000, 1500]);
    press("Brightest", "ArrowLeft", 2);
    unmount();
    renderInLens(<Panel isWaiting={false} />, session);
    expect(engine.measures.map(({ range }) => range)).toEqual([
      { low: -40, high: 120 },
      { low: -39, high: 117 },
    ]);
  });

  it("keeps its bars until the new ones are counted, but never another channel’s", async () => {
    const { engine, see, apply } = openPanel(CELLS);
    see(0, 4000);
    const bars = () => screen.queryByRole("img", { name: "Histogram" });
    const count = () =>
      act(async () => {
        const [last] = engine.measures.slice(-1);
        last.answer({ low: 0, high: 1, counts: [1, 2, 3, 4] });
      });
    expect(bars()).toBeNull();
    await count();
    expect(bars()).toBeInTheDocument();
    apply(setWindow(0, { low: 0, high: 500 }));
    expect(bars()).toBeInTheDocument();
    apply(chooseActive(1));
    expect(bars()).toBeNull();
    await count();
    expect(bars()).toBeInTheDocument();
  });

  it("has steps that suit numbers from 0 to 1", async () => {
    const { state } = await openSeen(FLOATS, [0, 1], { low: 0.25, high: 0.75 });
    expect([at("Darkest"), at("Brightest")]).toEqual(["0.25", "0.75"]);
    press("Darkest", "ArrowRight");
    expect(state().channels[0].window).toEqual({ low: 0.251, high: 0.75 });
    enter("Darkest", "0,125");
    expect(state().channels[0].window).toEqual({ low: 0.125, high: 0.75 });
  });

  it("has two handles where the window has no width, and they can be drawn apart", async () => {
    const { state } = await openSeen(SCAN, [0, 1000]);
    enter("Darkest", "500");
    enter("Brightest", "500");
    expect([at("Darkest"), at("Brightest")]).toEqual(["500", "500"]);
    press("Brightest", "ArrowRight");
    expect(state().channels[0].window).toEqual({ low: 500, high: 501 });
    enter("Brightest", "500");
    press("Darkest", "ArrowLeft");
    expect(state().channels[0].window).toEqual({ low: 499, high: 500 });
  });
});

describe("the named windows", () => {
  it("are marked while they are in use", async () => {
    const { state } = await openSeen(SCAN, [0, 1000], { low: 20, high: 700 });
    expect(namesOf("radio", "Contrast")).toEqual(["Auto", "Full", "In view", "Mask"]);
    expect(marked("Window")).toEqual(["Auto"]);
    click("radio", "Full");
    expect(state().channels[0].window).toEqual({ low: 0, high: 1000 });
    expect(marked("Window")).toEqual(["Full"]);
    press("Darkest", "ArrowRight");
    expect(marked("Window")).toEqual([]);
  });

  it("mark the one that was pressed, where two of them are the same window", async () => {
    await openSeen(SCAN, [0, 1000]);
    expect(marked("Window")).toEqual(["Auto"]);
    click("radio", "Full");
    expect(marked("Window")).toEqual(["Full"]);
    click("radio", "Auto");
    expect(marked("Window")).toEqual(["Auto"]);
  });

  it("have the one of the file if it has one, and those of CT for a CT", async () => {
    const { unmount } = openPanel(CELLS);
    expect(namesOf("radio", "Contrast")).toEqual([
      "Auto",
      "Full",
      "In view",
      "As in the file",
      "Mask",
    ]);
    expect(marked("Window")).toEqual(["As in the file"]);
    unmount();
    await openSeen(SCAN, [-1000, 1500]);
    expect(marked("Window")).toEqual(["Brain"]);
    click("radio", "Posterior fossa");
    expect([field("Level"), field("Width")].map(({ value }) => value)).toEqual(["40", "120"]);
  });

  it("have all that 8 bits hold where dark colours were made brighter", async () => {
    const { state } = await openSeen(COLOR_STACK, [0, 30], { low: 0, high: 25 });
    expect(namesOf("radio", "Contrast")).toEqual(["Auto", "Full", "In view", "As in the file"]);
    expect(marked("Window")).toEqual(["Auto"]);
    click("radio", "As in the file");
    expect(marked("Window")).toEqual(["As in the file"]);
    expect(state().channels.map(({ window }) => window)).toEqual(
      Array(3).fill({ low: 0, high: 255 }),
    );
  });

  it("do nothing while nothing of the channel can be loaded, and keep the focus", () => {
    const { engine, see, session, report } = openPanel({
      ...CELLS,
      channels: [{ name: "DAPI" }],
    });
    const windows = ["Auto", "Full"].map((name) => screen.getByRole("radio", { name }));
    const [auto] = windows;
    const areOff = () => windows.map((one) => one.getAttribute("aria-disabled") === "true");
    expect(areOff()).toEqual([false, true]);
    act(() => auto.focus());
    const seen = reportOn(session);
    const viewports = seen.viewports.map((viewport) => ({
      ...viewport,
      channels: viewport.channels.map((channel) => ({ ...channel, failed: 4, range: null })),
    }));
    report({ ...seen, viewports });
    expect(areOff()).toEqual([true, true]);
    expect(auto).toHaveFocus();
    const asked = engine.contrasts.length;
    windows.forEach((one) => fireEvent.click(one));
    expect(engine.contrasts).toHaveLength(asked);
    // Somebody has pressed "Try again", and it has worked.
    see(0, 4000);
    expect(areOff()).toEqual([false, false]);
  });

  it("mark another one that is chosen while Auto is still being looked for", () => {
    const { see, state } = openPanel(CELLS);
    see(0, 4000);
    click("radio", "Auto");
    click("radio", "As in the file");
    expect(marked("Window")).toEqual(["As in the file"]);
    expect(state().channels[0].window).toEqual({ low: 100, high: 2000 });
    click("radio", "Auto");
    expect(marked("Window")).toEqual(["Auto"]);
  });

  it("mark Auto at once, even if it has to be found first, and keep the focus on it", async () => {
    const { engine, see, state } = openPanel(CELLS);
    see(0, 4000);
    const auto = screen.getByRole("radio", { name: "Auto" });
    act(() => auto.focus());
    fireEvent.click(auto);
    expect(marked("Window")).toEqual(["Auto"]);
    expect(state().channels[0].window).toEqual({ low: 100, high: 2000 });
    await act(async () => engine.contrasts[0].answer(contrastLike({ low: 7, high: 77 })));
    expect(state().channels[0].window).toEqual({ low: 7, high: 77 });
    expect(marked("Window")).toEqual(["Auto"]);
    expect(auto).toHaveFocus();
  });
});

describe("In view", () => {
  const inView = () => screen.queryByRole("radio", { name: "In view" });
  const isOff = () => inView()?.getAttribute("aria-disabled") === "true";

  it("is marked until something else is in view, and can be pressed again there", async () => {
    const { engine, see, state, apply } = await openSeen(SCAN, [0, 1000], { low: 20, high: 700 });
    click("radio", "In view");
    expect(marked("Window")).toEqual(["In view"]);
    const [{ answer, sight }] = engine.contrastsInSight;
    expect(sight.from[2]).toBe(20);
    await act(async () => answer(contrastLike({ low: 100, high: 300 })));
    expect(state().channels[0].window).toEqual({ low: 100, high: 300 });
    expect(marked("Window")).toEqual(["In view"]);
    apply(setSlice(2, 21));
    see(0, 1000);
    expect(state().channels[0].window).toEqual({ low: 100, high: 300 });
    expect(marked("Window")).toEqual([]);
    click("radio", "In view");
    expect(engine.contrastsInSight.map((one) => one.sight.from[2])).toEqual([20, 21]);
  });

  it("is marked in each channel that has it, until something else is in view", async () => {
    const { engine, see, apply } = openPanel(CELLS);
    const marks = () =>
      [0, 1].map((channel) => {
        apply(chooseActive(channel));
        return marked("Window");
      });
    see(0, 1000);
    for (const channel of [0, 1]) {
      apply(chooseActive(channel));
      click("radio", "In view");
      await act(async () => {
        const { answer } = engine.contrastsInSight[channel];
        answer(contrastLike({ low: 100, high: 300 + channel }));
      });
    }
    expect(marks()).toEqual([["In view"], ["In view"]]);
    apply(setSlice(2, 21));
    see(0, 1000);
    expect(marks()).toEqual([[], []]);
  });

  it("does nothing where all that is in view has one value, or nothing has arrived", () => {
    const { engine, see } = openPanel(CELLS);
    expect(isOff()).toBe(true);
    see(7, 7);
    expect(isOff()).toBe(true);
    click("radio", "In view");
    expect(engine.contrastsInSight).toEqual([]);
    see(7, 9);
    expect(isOff()).toBe(false);
  });

  it("is there for a volume, too, but not for CT", () => {
    const { see } = openPanel(SCAN, { view: "volume" });
    expect(inView()).toBeNull();
    see(0, 900);
    expect(isOff()).toBe(false);
    see(-1024, 900);
    expect(inView()).toBeNull();
  });
});

describe("labels", () => {
  /** Numbers of cells, about which the file says nothing. */
  const CELLS_FOUND: FileLike = { size: [512, 512, 1], channels: [{}] };
  const WORDS = "These may be object numbers";
  const isOffered = () => screen.queryByText(WORDS) !== null;

  it("are offered in the group if the samples look so, and one press shows them", async () => {
    const { controller } = await openSeen(CELLS_FOUND, [0, 200], undefined, true);
    const setMeaning = vi.spyOn(controller, "setMeaning").mockImplementation(() => {});
    expect(screen.getByRole("region", { name: "Contrast" })).toHaveTextContent(WORDS);
    click("button", "Show as labels");
    expect(setMeaning.mock.calls).toEqual([["labels"]]);
  });

  it("are not offered before that is known, or if the samples do not look so", async () => {
    const { see } = openPanel(CELLS_FOUND);
    see(0, 200);
    expect(isOffered()).toBe(false);
    cleanup();
    await openSeen(CELLS_FOUND, [0, 200]);
    expect(isOffered()).toBe(false);
  });

  it.each<[string, () => void]>([
    ["a window", () => click("radio", "Full")],
    ["a number", () => enter("Brightest", "90")],
    ["a color", () => choose("Colors", "Viridis")],
    ["the negative", () => click("switch", "Negative")],
  ])("are not offered any more to somebody who has chosen %s", async (_, change) => {
    await openSeen(CELLS_FOUND, [0, 200], undefined, true);
    click("button", "More contrast");
    expect(isOffered()).toBe(true);
    change();
    expect(isOffered()).toBe(false);
  });
});

describe("Same for all files", () => {
  const switches = () => namesOf("switch", "Contrast");
  const hint = () => {
    const one = screen.getByRole("switch", { name: /^Same for all/ });
    const id = one.getAttribute("aria-describedby");
    return id && document.getElementById(id)?.textContent;
  };

  it("is there if there are others, and is called by what there are several of", () => {
    const images = ["0", "1"].map((path) => ({ path, name: null }));
    expect([openPanel(SCAN), switches()][1]).toEqual([]);
    cleanup();
    openPanel(SCAN, {}, { hasOthers: true });
    expect(switches()).toEqual(["Same for all files"]);
    cleanup();
    openPanel({ ...SCAN, images });
    expect(switches()).toEqual(["Same for all pictures"]);
    cleanup();
    openPanel({ ...SCAN, images }, {}, { hasOthers: true });
    expect(switches()).toEqual(["Same for all files"]);
  });

  it("stays for as long as it is on, and keeps the focus", () => {
    const { controller } = openPanel(SCAN, {}, { hasOthers: true });
    const setCommon = vi.spyOn(controller, "setCommon").mockImplementation((isOn) => {
      controller.common.set({ isOn, alone: [] });
    });
    const one = screen.getByRole("switch", { name: "Same for all files" });
    act(() => one.focus());
    fireEvent.click(one);
    expect(setCommon.mock.calls).toEqual([[true]]);
    expect(one).toBeChecked();
    expect(one).toHaveFocus();
    cleanup();
    const alone = openPanel(SCAN);
    expect(switches()).toEqual([]);
    act(() => alone.controller.common.set({ isOn: true, alone: [] }));
    expect(switches()).toEqual(["Same for all files"]);
  });

  it("says where it does nothing, for the channel that is set", () => {
    const { controller, apply } = openPanel(CELLS, {}, { hasOthers: true });
    expect(hint()).toBeNull();
    act(() => controller.common.set({ isOn: true, alone: [1] }));
    expect(hint()).toBeNull();
    apply(chooseActive(1));
    expect(hint()).toBe("No other file so far has this channel");
    cleanup();
    const picture = openPanel(COLOR_STACK, {}, { hasOthers: true });
    act(() => picture.controller.common.set({ isOn: true, alone: [0, 1, 2] }));
    expect(hint()).toBe("No other file so far is like this one");
    cleanup();
    const images = ["0", "1"].map((path) => ({ path, name: null }));
    const store = openPanel({ ...SCAN, images });
    act(() => store.controller.common.set({ isOn: true, alone: [0] }));
    expect(hint()).toBe("No other picture so far has this channel");
  });
});

describe("values outside", () => {
  const MARKS = "Blue is too low, pink is too high";

  it("are marked in slices, and the panel says what the colors mean, open or closed", () => {
    const { state, apply } = openPanel(CELLS);
    expect(screen.queryByRole("switch", { name: "Mark values outside" })).toBeNull();
    click("button", "More contrast");
    const one = screen.getByRole("switch", { name: "Mark values outside" });
    expect(screen.queryByText("pink is too high")).toBeNull();
    fireEvent.click(one);
    expect(state().hasMarks).toBe(true);
    expect(one).toHaveAccessibleDescription(MARKS);
    click("button", /^More contrast/);
    expect(screen.getByText("pink is too high")).toBeInTheDocument();
    apply(chooseView("volume"));
    expect(screen.queryByText("pink is too high")).toBeNull();
    click("button", /^More contrast/);
    expect(screen.queryByRole("switch", { name: "Mark values outside" })).toBeNull();
  });

  it("are not marked where the window has no width, because nearly all are outside", () => {
    const { apply } = openPanel(CELLS, { hasMarks: true });
    expect(screen.getByText("pink is too high")).toBeInTheDocument();
    apply(setWindow(0, { low: 50, high: 50 }));
    expect(screen.queryByText("pink is too high")).toBeNull();
  });

  it("are marked in color pictures, too, which have nothing else there", () => {
    const { state } = openPanel(COLOR_STACK);
    click("switch", "Mark values outside");
    expect(state().hasMarks).toBe(true);
    expect(screen.queryByRole("button", { name: /^More contrast/ })).toBeNull();
  });
});

describe("More contrast", () => {
  const openMore = (like: FileLike) => {
    const panel = openPanel(like);
    click("button", "More contrast");
    return panel;
  };
  const colors = () => screen.getByRole("combobox", { name: "Colors" });

  it("is closed at first", () => {
    openPanel(SCAN);
    expect(namesOf("slider")).not.toContain("Gamma");
    expect(screen.queryByRole("switch", { name: "Negative" })).toBeNull();
  });

  it("has gamma and the negative, for the channel that is chosen", () => {
    const { state } = openMore(CELLS);
    choose("Channel", "GFP");
    press("Gamma", "ArrowRight", 6);
    expect(at("Gamma")).toBe("2");
    click("switch", "Negative");
    expect(state().channels[1]).toMatchObject({ gamma: 2, invert: true });
    expect(state().channels[0]).toMatchObject({ gamma: 1, invert: false });
    // Of several channels each has its colour in its line.
    expect(screen.queryByRole("combobox", { name: "Colors" })).toBeNull();
  });

  it("has the colours of a single channel, and one of them is a colour for each number", () => {
    const { state, controller } = openMore(SCAN);
    const setMeaning = vi.spyOn(controller, "setMeaning").mockImplementation(() => {});
    expect(colors()).toHaveTextContent("Gray");
    choose("Colors", "Viridis");
    expect(state().channels[0].color).toEqual({ map: "viridis" });
    choose("Colors", "Labels");
    expect(setMeaning.mock.calls).toEqual([["labels"]]);
  });

  it("has no labels where the numbers are fractions", () => {
    openMore(FLOATS);
    open("Colors");
    expect(namesOf("option")).toContain("Viridis");
    expect(namesOf("option")).not.toContain("Labels");
  });

  it("starts with the colour that a single channel has in the file", () => {
    const { state } = openMore({ ...SCAN, channels: [{ color: "#738cb2" }] });
    expect(colors()).toHaveTextContent("As in the file");
    choose("Colors", "Gray");
    choose("Colors", "As in the file");
    expect(state().channels[0].color).toEqual({ solid: "#738cb2" });
  });
});

describe("the colours of labels", () => {
  const openLabels = () => {
    const panel = openPanel(ORGANS);
    const { controller } = panel;
    const setMeaning = vi
      .spyOn(controller, "setMeaning")
      .mockImplementation(() => controller.status.set({ kind: "opening" }));
    return { ...panel, setMeaning };
  };

  it("lead back to plain numbers, in the colours that were chosen", () => {
    const { controller, setMeaning } = openLabels();
    expect(screen.getByRole("combobox", { name: "Colors" })).toHaveTextContent("Labels");
    choose("Colors", "Magma");
    expect(setMeaning.mock.calls).toEqual([["intensity"]]);
    const { session } = sessionFor({ ...ORGANS, semantics: "intensity" });
    controller.status.set({ kind: "open", key: "file", session, picture: "" });
    expect(session.state.get().channels[0].color).toEqual({ map: "magma" });
  });

  it("are found again once the numbers are back", () => {
    const { session: labels, controller, unmount } = openLabels();
    unmount();
    const { session: numbers } = sessionFor({ ...ORGANS, semantics: "intensity" });
    const file = { name: "", picture: "", hasOthers: false };
    const panelOf = (session: LensSession) => (
      <LensProvider value={{ ...file, session, controller, portal: null, say: () => {} }}>
        <Panel isWaiting={false} />
      </LensProvider>
    );
    const fold = () => screen.getByRole("button", { name: "More contrast" });
    const { rerender } = render(panelOf(labels));
    // Another file, which nobody has asked for its colours.
    rerender(panelOf(numbers));
    expect(fold()).toHaveAttribute("aria-expanded", "false");
    rerender(panelOf(labels));
    choose("Colors", "Magma");
    rerender(panelOf(numbers));
    expect(fold()).toHaveAttribute("aria-expanded", "true");
    expect(screen.getByRole("combobox", { name: "Colors" })).toBeVisible();
  });

  it("are forgotten when another file is opened in the meantime", () => {
    const { controller } = openLabels();
    choose("Colors", "Magma");
    controller.status.set({ kind: "opening" });
    const { session } = sessionFor(SCAN);
    controller.status.set({ kind: "open", key: "file", session, picture: "" });
    expect(session.state.get().channels[0].color).toEqual({ map: "gray" });
  });
});
