import { act, fireEvent, screen } from "@testing-library/react";
import { Profiler, type ReactNode } from "react";
import { describe, expect, it, vi } from "vitest";
import { setEnd, setSlice, type LensState, type LensView } from "../../model/state";
import {
  CELLS,
  COLOR_STACK,
  ORGANS,
  renderInLens,
  reportOn,
  SCAN,
  sessionFor,
  STAINS,
  type FileLike,
} from "../../testing";
import { LensProvider, useLens } from "../context";
import { Panel } from "./Panel";
import { choose, click, groups, namesOf, open, openPanel } from "./testing";

/** Two pictures in one store. */
const SLIDES: FileLike = {
  size: [400, 300, 8],
  images: [
    { path: "0", name: "Overview" },
    { path: "1", name: null },
  ],
};

describe("the groups", () => {
  it.each<[string, FileLike, LensView, string[]]>([
    ["a scan in 2D", SCAN, "2d", ["Position", "Contrast", "More", "Measure"]],
    ["a scan in Slices", SCAN, "slices", ["Position", "Contrast", "More", "Measure"]],
    ["a scan as a volume", SCAN, "volume", ["Volume", "Cutaway", "Contrast", "More"]],
    ["cells in 2D", CELLS, "2d", ["Position", "Channels", "Contrast", "More", "Measure"]],
    [
      "cells as a volume",
      CELLS,
      "volume",
      ["Position", "Volume", "Cutaway", "Channels", "Contrast", "More"],
    ],
    ["a flat section", STAINS, "2d", ["Channels", "Contrast", "More", "Measure"]],
    ["organs of a patient", ORGANS, "2d", ["Position", "Colors", "More", "Measure"]],
    ["counted cells", { ...ORGANS, isPatient: false }, "2d", ["Position", "Colors", "Measure"]],
    ["organs as a volume", ORGANS, "volume", ["Volume", "Cutaway", "Colors", "More"]],
    ["colour pictures of slices", COLOR_STACK, "2d", ["Position", "Contrast", "More", "Measure"]],
    [
      "colour pictures as a volume",
      COLOR_STACK,
      "volume",
      ["Volume", "Cutaway", "Contrast", "More"],
    ],
    ["a store of pictures", SLIDES, "2d", ["Picture", "Position", "Contrast", "More", "Measure"]],
  ])("of %s are those that have something to act on, in one order", (_, like, view, names) => {
    openPanel(like, { view });
    expect(groups()).toEqual(names);
  });

  it("cannot be used while the next file is opened", () => {
    renderInLens(<Panel isWaiting />, sessionFor(SCAN).session);
    expect(screen.getByLabelText("Controls")).toHaveAttribute("inert");
  });
});

describe("a report", () => {
  it("does not render the panel, however many there are", () => {
    const { session } = sessionFor(CELLS, { view: "slices" });
    const onRender = vi.fn();
    renderInLens(
      <Profiler id="panel" onRender={onRender}>
        <Panel isWaiting={false} />
      </Profiler>,
      session,
    );
    act(() => session.onReport(reportOn(session)));
    onRender.mockClear();
    const report = reportOn(session);
    const [tile, ...others] = report.viewports;
    for (let loading = 60; loading > 0; loading -= 1) {
      const zoomed = { ...tile, zoom: loading / 60, fitted: false };
      act(() => session.onReport({ ...report, viewports: [zoomed, ...others], loading }));
    }
    expect(onRender).not.toHaveBeenCalled();
    // A new slice does.
    act(() => session.apply(setSlice(2, 3)));
    expect(onRender).toHaveBeenCalled();
  });
});

describe("whatever opens", () => {
  /** The part of the page that has the whole screen. */
  function OnScreen({ screenful, children }: { screenful: HTMLElement; children: ReactNode }) {
    return <LensProvider value={{ ...useLens(), portal: screenful }}>{children}</LensProvider>;
  }
  const show = (like: FileLike, change?: Partial<LensState>) => {
    const screenful = document.body.appendChild(document.createElement("section"));
    const { session } = sessionFor(like, change);
    renderInLens(
      <OnScreen screenful={screenful}>
        <Panel isWaiting={false} />
      </OnScreen>,
      session,
    );
    return screenful;
  };

  it.each<[string, FileLike, LensView, string[]]>([
    ["of a slice", SCAN, "2d", ["Picture", "Colors", "Left and right"]],
    ["of a volume", SCAN, "volume", ["Picture", "Projection", "Colors"]],
    ["of channels", CELLS, "2d", ["Picture", "Channel"]],
  ])("is seen in full screen: the lists %s", (_, like, view, lists) => {
    const screenful = show({ ...like, images: SLIDES.images }, { view });
    click("button", "More contrast");
    click("button", "More");
    expect(namesOf("combobox")).toEqual(lists);
    for (const list of lists) {
      open(list);
      const lines = screen.getByRole("listbox");
      expect(screenful, list).toContainElement(lines);
      fireEvent.keyDown(lines, { key: "Escape" });
    }
  });

  it("is seen in full screen: the channels and their colours", () => {
    const screenful = show(STAINS);
    for (const name of ["Choose channels 3 of 44", "Color of CD3"]) {
      click("button", name);
      const [opened] = screen.getAllByRole("dialog");
      expect(screenful, name).toContainElement(opened);
      fireEvent.keyDown(opened, { key: "Escape" });
    }
  });

  it("is seen in full screen: the tips", () => {
    const screenful = show(CELLS);
    click("button", "Color of DAPI");
    const names = ["Color of GFP", "Slice, previous", "Slice, next", "Time, next", "Magenta"];
    for (const name of names) {
      const button = screen.getByLabelText(name, { selector: "button" });
      fireEvent.focus(button);
      expect(screenful, name).toContainElement(screen.getByRole("tooltip", { hidden: true }));
      fireEvent.blur(button);
    }
  });
});

describe("Picture", () => {
  it("opens another one of the store", () => {
    const { controller } = openPanel(SLIDES, {}, { picture: "0" });
    const openPicture = vi.spyOn(controller, "openPicture").mockImplementation(() => {});
    expect(screen.getByRole("combobox", { name: "Picture" })).toHaveTextContent("Overview");
    // One without a name goes by its place in the store.
    choose("Picture", "1");
    expect(openPicture.mock.calls).toEqual([["1"]]);
  });
});

describe("Measure", () => {
  it("is one switch, and switching it off takes the line away", () => {
    const { state, apply } = openPanel(SCAN);
    click("switch", "Measure");
    expect(state().isMeasuring).toBe(true);
    apply(setEnd({ place: [1, 1, 20], across: 2, time: 0 }));
    apply(setEnd({ place: [9, 9, 20], across: 2, time: 0 }));
    expect(state().line).toMatchObject({ isDone: true });
    click("switch", "Measure");
    expect(state()).toMatchObject({ isMeasuring: false, line: null });
  });
});
