import { act, fireEvent, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { showErrorToast } from "@/lib/toast";
import type { Otsu } from "../../engine/protocol";
import { leaveMask, openSaved } from "../../model/mask";
import type { SavedMask } from "../../model/savedMasks";
import { chooseActive, chooseView, setTime, toggleChannel } from "../../model/state";
import type { MaskStore } from "../../session/masks";
import {
  CELLS,
  COLOR_STACK,
  ORGANS,
  savedMask,
  SCAN,
  SHA,
  type FileLike,
} from "../../testing";
import { at, click, enter, field, marked, namesOf, openPanel, press } from "./testing";

vi.mock("@/lib/toast", () => ({ showErrorToast: vi.fn() }));

const OTSU: Otsu = { code: 310, samples: 1000, planes: [0, 20, 39], isExact: false, isUsual: true };

const open = async (
  like: FileLike,
  store: Partial<MaskStore> | null = {},
  entries: SavedMask[] = [],
) => {
  const masks: MaskStore | undefined = store
    ? {
        source: { sha256: SHA, image: undefined },
        maySave: true,
        save: async () => {},
        load: async () => [],
        ...store,
      }
    : undefined;
  const panel = openPanel(like, undefined, { masks });
  panel.see(0, 1000);
  await act(async () => {
    for (const { answer } of panel.engine.contrasts) {
      const whole = { low: 0, high: 1000 };
      answer({ window: whole, range: whole, isFinal: true, middle: null, outside: null });
    }
  });
  if (entries.length > 0) panel.apply(openSaved(entries));
  return panel;
};
/** A panel with a mask at Otsu's threshold. */
const openMask = async (like: FileLike, store?: Partial<MaskStore> | null) => {
  const panel = await open(like, store);
  click("radio", "Mask");
  await act(async () => panel.engine.otsus[0].answer(OTSU));
  return panel;
};
const isOtsu = () =>
  screen.getByRole("button", { name: "Otsu" }).getAttribute("aria-pressed") === "true";
/** What can be done about the threshold in the file. */
const buttons = () =>
  namesOf("button", "Contrast").filter((name) => name !== "More contrast" && name !== "Otsu");
/** Until another press is no longer a part of the one before. */
const PAUSE_MS = 500;

describe("Mask", () => {
  it("is a look of a single channel of numbers, last in the row", async () => {
    const { unmount } = await open(SCAN);
    expect(namesOf("radio", "Contrast").slice(0, 2)).toEqual(["Auto", "Full"]);
    expect(namesOf("radio", "Contrast").pop()).toBe("Mask");
    unmount();
    const { unmount: closeColors } = await open(COLOR_STACK);
    expect(namesOf("radio", "Contrast")).not.toContain("Mask");
    closeColors();
    await open(ORGANS);
    expect(screen.queryByRole("radio", { name: "Mask" })).toBeNull();
  });

  it("is marked at once and shows Otsu's threshold when that is found", async () => {
    const { engine, state } = await open(SCAN);
    click("radio", "Mask");
    expect(marked("Window")).toEqual(["Mask"]);
    expect(field("Darkest")).toBeInTheDocument();
    await act(async () => engine.otsus[0].answer(OTSU));
    expect(state().channels[0]).toMatchObject({ isMask: true, threshold: 310 });
    // One handle and one field stand where two were.
    expect(namesOf("slider", "Contrast")).toEqual(["Threshold"]);
    expect([at("Threshold"), field("Threshold").value]).toEqual(["310", "310"]);
    expect(isOtsu()).toBe(true);
  });

  it("is given up if it is pressed again before it is there", async () => {
    const { engine, state } = await open(SCAN);
    click("radio", "Mask");
    click("radio", "Mask");
    expect(marked("Window")).not.toContain("Mask");
    await act(async () => engine.otsus[0].answer(OTSU));
    expect(state().channels[0].isMask).toBe(false);
  });

  it("is set with the handle, the field, and Otsu", async () => {
    const { state } = await openMask(SCAN);
    press("Threshold", "ArrowRight");
    const { threshold } = state().channels[0];
    expect(threshold).toBeGreaterThan(310);
    expect(isOtsu()).toBe(false);
    enter("Threshold", "120.9");
    expect([state().channels[0].threshold, field("Threshold").value]).toEqual([120, "120"]);
    click("button", "Otsu");
    expect([state().channels[0].threshold, isOtsu()]).toEqual([310, true]);
  });

  it("shows all values as before when it is pressed again or a window is chosen", async () => {
    const { state } = await openMask(SCAN);
    const { window } = state().channels[0];
    click("radio", "Mask");
    expect(state().channels[0]).toMatchObject({ isMask: false, window });
    click("radio", "Mask");
    expect(state().channels[0]).toMatchObject({ isMask: true, threshold: 310 });
    click("radio", "Full");
    expect(state().channels[0].isMask).toBe(false);
    expect(namesOf("slider", "Contrast")).toEqual(["Darkest", "Brightest"]);
  });

  it("takes away what has no use for it", async () => {
    const { apply } = await openMask(SCAN);
    click("button", "More contrast");
    expect(namesOf("slider", "Contrast")).toEqual(["Threshold"]);
    expect(screen.queryByRole("switch", { name: "Negative" })).toBeNull();
    expect(screen.getByRole("combobox", { name: "Colors" })).toBeInTheDocument();
    apply(chooseView("volume"));
    expect(screen.queryByRole("combobox", { name: "Projection" })).toBeNull();
    expect(namesOf("slider", "Volume")).toEqual(["Light"]);
  });

  it("of one channel leaves the volume to all of them", async () => {
    const { apply } = await openMask(CELLS);
    apply(chooseView("volume"));
    expect(screen.getByRole("combobox", { name: "Projection" })).toBeInTheDocument();
    // Of its own look only the colour is left, and that is in the list of channels.
    expect(screen.queryByRole("button", { name: "More contrast" })).toBeNull();
    for (const channel of [1, 2]) apply(toggleChannel(channel));
    expect(screen.queryByRole("combobox", { name: "Projection" })).toBeNull();
  });
});

describe("the threshold in the file", () => {
  beforeEach(() => {
    vi.useFakeTimers({ toFake: ["performance"] });
    vi.mocked(showErrorToast).mockClear();
  });
  afterEach(() => void vi.useRealTimers());

  it("can be saved, and then it says so and can be taken away again", async () => {
    const save = vi.fn(async () => {});
    const { said } = await openMask(SCAN, { save });
    expect(buttons()).toEqual(["Save with the file"]);
    click("button", "Save with the file");
    await waitFor(() => expect(screen.getByText("Saved with the file")).toBeInTheDocument());
    expect(said).toEqual(["Saved with the file"]);
    expect(buttons()).toEqual(["Remove the saved threshold"]);
    vi.advanceTimersByTime(PAUSE_MS);
    click("button", "Remove the saved threshold");
    await waitFor(() => expect(buttons()).toEqual(["Save with the file"]));
    expect(save).toHaveBeenCalledTimes(2);
  });

  it("is saved once by a double click or a key that is held, and not removed again", async () => {
    let finish = () => {};
    const save = vi.fn(() => new Promise<void>((resolve) => (finish = resolve)));
    await openMask(SCAN, { save });
    await act(async () => click("button", "Save with the file"));
    vi.advanceTimersByTime(3000);
    await act(async () => finish());
    for (const ms of [30, PAUSE_MS - 1, PAUSE_MS - 1]) {
      vi.advanceTimersByTime(ms);
      await act(async () => click("button", "Remove the saved threshold"));
    }
    expect(save).toHaveBeenCalledTimes(1);
    vi.advanceTimersByTime(PAUSE_MS);
    await act(async () => click("button", "Remove the saved threshold"));
    expect(save).toHaveBeenCalledTimes(2);
  });

  it("that is another one can be used or replaced", async () => {
    const { state } = await open(SCAN, {}, [savedMask(900)]);
    expect(at("Threshold")).toBe("900");
    enter("Threshold", "500");
    expect(screen.getByText("Saved: 900")).toBeInTheDocument();
    expect(buttons()).toEqual(["Use it", "Replace it"]);
    click("button", "Use it");
    expect(state().channels[0].threshold).toBe("saved");
    expect(field("Threshold").value).toBe("900");
  });

  it.each([
    ["who may change the file", true],
    ["who may not", false],
  ])("leaves the focus with those %s when it is used", async (_, maySave) => {
    await open(SCAN, { maySave }, [savedMask(900)]);
    enter("Threshold", "500");
    const use = screen.getByRole("button", { name: "Use it" });
    act(() => use.focus());
    fireEvent.click(use);
    expect(use).not.toBeInTheDocument();
    expect(document.activeElement).toHaveTextContent(/^Saved with the file$/);
  });

  it("is only used by those who may not change the file", async () => {
    await open(SCAN, { maySave: false }, [savedMask(900)]);
    expect(screen.getByText("Saved with the file")).toBeInTheDocument();
    expect(buttons()).toEqual([]);
    enter("Threshold", "500");
    expect(buttons()).toEqual(["Use it"]);
  });

  it("is nothing to speak of where nothing is saved and nobody may", async () => {
    await openMask(SCAN, null);
    expect(buttons()).toEqual([]);
    expect(screen.queryByText(/Saved/)).toBeNull();
  });

  it("cannot be saved where Otsu's cannot be found, and that is not offered then", async () => {
    const { engine } = await open(SCAN);
    click("radio", "Mask");
    await act(async () => engine.otsus[0].answer(null));
    expect(at("Threshold")).toBe("500");
    expect(buttons()).toEqual([]);
    expect(screen.queryByRole("button", { name: "Otsu" })).toBeNull();
  });

  it("is said not to be saved if something went wrong", async () => {
    const save = async () => {
      throw Object.assign(new Error("conflict"), { status: 409 });
    };
    await openMask(SCAN, { save, load: async () => [savedMask(250)] });
    click("button", "Save with the file");
    const words = "Somebody else has changed it meanwhile";
    await waitFor(() => expect(screen.getByRole("status")).toHaveTextContent(words));
    expect(screen.getByText("Saved: 250")).toBeInTheDocument();
    expect(field("Threshold").value).toBe("310");
    expect(buttons()).toEqual(["Use it", "Replace it"]);
    expect(showErrorToast).not.toHaveBeenCalled();
  });

  it("is said not to be saved where there is none of Otsu's either", async () => {
    // At this time point all samples are the same.
    const { engine, apply } = await openMask(CELLS);
    apply(setTime(3));
    await act(async () => click("button", "Save with the file"));
    await act(async () => engine.otsus[1].answer(null));
    expect(screen.getByRole("status")).toHaveTextContent("The threshold couldn’t be saved");
    expect(buttons()).toEqual([]);
  });

  const LOST = "Couldn’t save the threshold of cells.tif. Try again.";
  it("is said not to be saved to somebody who has left the file by then", async () => {
    const { session, apply } = await openMask(CELLS);
    apply(setTime(3));
    await act(async () => click("button", "Save with the file"));
    expect(buttons()).toEqual(["Saving…"]);
    await act(async () => session.close());
    expect(showErrorToast).toHaveBeenCalledExactlyOnceWith(LOST);
  });

  it.each<[string, (panel: Awaited<ReturnType<typeof openMask>>) => void]>([
    ["another channel", ({ apply }) => apply(chooseActive(1))],
    ["all values", ({ apply }) => apply(leaveMask(0))],
    ["the metadata", ({ apply }) => apply(chooseView("metadata"))],
    ["the picture alone", ({ unmount }) => unmount()],
  ])("is said not to be saved to somebody who looks at %s by then", async (_, turnTo) => {
    let refuse: (error: Error) => void = () => {};
    const save = () => new Promise<void>((_, reject) => (refuse = reject));
    const panel = await openMask(CELLS, { save });
    await act(async () => click("button", "Save with the file"));
    turnTo(panel);
    await act(async () => refuse(new Error("no")));
    expect(showErrorToast).toHaveBeenCalledExactlyOnceWith(LOST);
  });
});
