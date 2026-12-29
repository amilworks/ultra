import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { StrictMode, type ComponentProps, type ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Sheet, SheetContent, SheetTitle } from "@/components/ui/sheet";
import type { ApiClient } from "@/lib/api";
import { LensRefusedError } from "./engine/client";
import type { Surface } from "./model/layout";
import { LensViewer } from "./LensViewer";
import type { MaskMessage } from "./model/savedMasks";
import { createMemory } from "./session/memory";
import { StandInEngine, StandInServer } from "./session/standIns";
import {
  CELLS,
  contrastLike,
  openedLike,
  PHOTO,
  reportOn,
  savedMask,
  SCAN,
  sessionFor,
  STAINS,
  SHA,
  SURFACE,
  type FileLike,
} from "./testing";

vi.mock("./engine/client", async (original) => ({
  ...(await original<object>()),
  LensEngine: (await import("./session/standIns")).StandInEngine,
}));
/** What the stage measures. */
let measured = (): Surface => SURFACE;
vi.mock("./session/surface", () => ({
  followSurface: (_element: HTMLElement, tell: (surface: Surface) => void) => {
    const measure = () => tell(measured());
    measure();
    return { measure, stop: () => {} };
  },
}));

// The whole viewer is on the page in each of them.
vi.setConfig({ testTimeout: 15_000 });

// A list that opens brings the chosen line into sight. Without a layout there is nothing to do.
Element.prototype.scrollIntoView = () => {};

const apiClient = {
  lensDocument: (fileId: string) => ({ url: `/files/${fileId}`, headers: {} }),
  resourceDownloadUrl: (fileId: string) => `/files/${fileId}/download`,
} as ApiClient;

type Props = ComponentProps<typeof LensViewer>;
let server: StandInServer;
let isPhone = false;

const settled = () => act(() => vi.advanceTimersByTimeAsync(0));
const engine = (): StandInEngine => StandInEngine.all[StandInEngine.all.length - 1];

const mount = (given: Partial<Props> = {}, around = (viewer: ReactNode) => viewer) => {
  const props: Props = {
    fileId: "scan",
    row: ["scan"],
    name: "scan.nii",
    isFolder: false,
    context: "Volume · 512 × 512 × 40 vox",
    apiClient,
    memory: createMemory(),
    onOpened: vi.fn(),
    onRefused: vi.fn(),
    onNoGpu: vi.fn(),
    onUsePrevious: vi.fn(),
    onMasksSaved: vi.fn(),
    ...given,
  };
  const { rerender } = render(around(<LensViewer {...props} />));
  const change = (next: Partial<Props>) =>
    rerender(around(<LensViewer {...Object.assign(props, next)} />));
  return { props, change };
};

/** The server and the engine have answered. */
const answer = async (like: FileLike, facts?: object) => {
  server.last.answer(200, facts);
  await settled();
  await act(async () => engine().show(openedLike(like)));
};
const mountOpen = async (like = SCAN, ...given: Parameters<typeof mount>) => {
  const mounted = mount(...given);
  await answer(like);
  return mounted;
};

/** Everything is on the stage, or some of it could not be loaded. */
const report = (like: FileLike, failed = 0) => {
  const complete = reportOn(sessionFor(like).session);
  const viewports = complete.viewports.map((viewport) => ({
    ...viewport,
    state: failed ? ("incomplete" as const) : viewport.state,
    channels: viewport.channels.map((channel) => ({ ...channel, failed })),
  }));
  act(() => engine().events.onReport({ ...complete, viewports }));
};

const press = (key: string, more: KeyboardEventInit = {}) =>
  fireEvent.keyDown(document.activeElement ?? document.body, { key, ...more });
const focusOn = (element: HTMLElement) => act(() => element.focus());
const byPointer = () => (document.documentElement.dataset.focusSource = "pointer");
const byKeyboard = () => (document.documentElement.dataset.focusSource = "keyboard");
/** Chooses a view as a click does, which also moves the focus. */
const choose = (view: string) => {
  const tab = screen.getByRole("tab", { name: view });
  focusOn(tab);
  fireEvent.mouseDown(tab);
  fireEvent.click(tab);
};
const views = () => screen.getAllByRole("tab").map((tab) => tab.textContent);
const panel = () => screen.queryByRole("complementary", { name: "Controls" });
const measuring = () => screen.getByRole("switch", { name: "Measure" });

beforeEach(() => {
  vi.useFakeTimers();
  measured = () => SURFACE;
  isPhone = false;
  server = new StandInServer();
  vi.stubGlobal("fetch", server.fetch);
  vi.stubGlobal("matchMedia", (query: string) => ({
    matches: isPhone && query.includes("max-width"),
    addEventListener: () => {},
    removeEventListener: () => {},
  }));
  vi.spyOn(console, "warn").mockImplementation(() => {});
});
afterEach(() => {
  cleanup();
  // The parked engine must not get into the next test.
  vi.runAllTimers();
  StandInEngine.all.length = 0;
  delete document.documentElement.dataset.focusSource;
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("a file", () => {
  it("is not opened again because there are others beside it now", async () => {
    const { change } = await mountOpen(CELLS);
    expect(screen.queryByRole("switch", { name: "Same for all files" })).toBeNull();
    change({ row: ["scan", "other"] });
    await settled();
    expect(server.requests).toHaveLength(1);
    expect(screen.getByRole("switch", { name: "Same for all files" })).toBeInTheDocument();
  });

  it("opens, and the workspace learns how many samples it has", async () => {
    const { props } = await mountOpen();
    expect(props.onOpened).toHaveBeenCalledExactlyOnceWith("scan", [512, 512, 40], null);
    expect(views()).toEqual(["2D", "Slices", "Volume", "Metadata"]);
  });

  it("that is called like labels is looked at before anything of it is seen", async () => {
    await mountOpen({ size: [512, 512, 1] }, { name: "cells_masks.tif" });
    expect(engine().looks).toHaveLength(1);
    expect(panel()).toBeNull();
    await act(async () =>
      engine().looks[0].answer(contrastLike({ low: 0, high: 200 }, { looksLikeLabels: true })),
    );
    expect(server.last.url).toBe("/files/scan?semantics=labels");
    expect(panel()).toBeNull();
  });

  it("without depth has two views, and one that is a flat colour picture no panel", async () => {
    const { props } = await mountOpen(PHOTO);
    expect(props.onOpened).toHaveBeenCalledWith("scan", [1600, 900], null);
    expect(views()).toEqual(["2D", "Metadata"]);
    expect(panel()).not.toBeInTheDocument();
  });

  it("with more in it than pictures has a view for that, which stays as it was left", async () => {
    await mountOpen(SCAN, { data: <input aria-label="Filter" /> });
    expect(views()).toEqual(["2D", "Slices", "Volume", "Data", "Metadata"]);
    const data = (hidden = false) => screen.queryByRole("group", { name: "Data", hidden });
    // It may be slow to load, so it waits until somebody wants to see it.
    expect(data(true)).not.toBeInTheDocument();
    choose("Data");
    expect(data()).not.toHaveAttribute("inert");
    const filter = screen.getByRole("textbox", { name: "Filter" });
    fireEvent.change(filter, { target: { value: "grains" } });
    choose("Slices");
    expect(data(true)).toHaveAttribute("inert");
    choose("Data");
    expect(data()).not.toHaveAttribute("inert");
    expect(screen.getByRole("textbox", { name: "Filter" })).toBe(filter);
    expect(filter).toHaveValue("grains");
  });

  it("starts one engine, also when React runs effects twice", async () => {
    await mountOpen(SCAN, {}, (viewer) => <StrictMode>{viewer}</StrictMode>);
    expect(panel()).toBeInTheDocument();
    expect(StandInEngine.all).toHaveLength(1);
  });

  it("that is chosen last is the one that opens, however quickly others were chosen", async () => {
    const { props, change } = mount();
    change({ fileId: "cells" });
    change({ fileId: "photo" });
    const [scan, cells] = server.requests;
    await answer(PHOTO);
    scan.answer(200);
    cells.answer(200);
    await settled();
    expect(engine().documents).toHaveLength(1);
    expect(props.onOpened).toHaveBeenCalledExactlyOnceWith("photo", [1600, 900], null);
  });

  it("that this viewer cannot show goes to the other one", async () => {
    const { props } = mount();
    server.last.answer(200);
    await settled();
    await act(async () => engine().refuse(new LensRefusedError("too many dimensions")));
    expect(props.onRefused).toHaveBeenCalledExactlyOnceWith("scan", false);
    expect(props.onNoGpu).not.toHaveBeenCalled();
  });

  it("that is damaged goes there as a damaged one", async () => {
    const { props } = mount();
    await act(async () => server.last.answer(422, { reason: "damaged" }));
    await settled();
    expect(props.onRefused).toHaveBeenCalledExactlyOnceWith("scan", true);
  });

  it("with several pictures stays, and says which one could not be opened", async () => {
    const store = { ...SCAN, images: ["0", "1"].map((path) => ({ path, name: null })) };
    const { props } = mount();
    await answer(store, { image: "0" });
    byKeyboard();
    const pictures = () => screen.getByRole("combobox", { name: "Picture" });
    focusOn(pictures());
    press("Enter");
    focusOn(screen.getByRole("option", { name: "1" }));
    press("Enter");
    expect(server.last.url).toBe("/files/scan?image=1");
    await act(async () => server.last.answer(422, { reason: "metadata" }));
    await settled();
    await answer(store, { image: "0" });
    report(store);
    expect(props.onRefused).not.toHaveBeenCalled();
    expect(pictures()).toHaveTextContent("0");
    expect(pictures()).toHaveFocus();
    // One line on the stage, and the same for a screen reader.
    const words = "Picture “1” couldn’t be opened. Its metadata is missing or not valid";
    expect(screen.getAllByText(words)).toHaveLength(2);
  });

  it("that is a plate says which well is open, and N and P go to the ones beside it", async () => {
    const facts = (well: string) => {
      const fields = [{ path: `${well}/0` }, { path: `${well}/1` }];
      const plate = { rows: ["A"], columns: ["1", "2", "3"], wells: ["A/1", "A/3"], fields };
      return { image: `${well}/0`, ultra: { plate } };
    };
    const { props } = mount();
    await answer(STAINS, facts("A/1"));
    report(STAINS);
    expect(props.onOpened).toHaveBeenLastCalledWith("scan", [2000, 1500], "A1, field 1");
    const requests = () => server.requests.map(({ url }) => url);
    press("p");
    expect(requests()).toHaveLength(1);
    press("n");
    expect(server.last.url).toBe("/files/scan?image=A%2F3%2F0");
    // The controls stay as they are until the next picture is there, but the way on is open.
    const rest = panel()?.querySelector(".lens-panel-rest");
    expect(rest).toHaveAttribute("inert");
    expect(panel()).not.toHaveAttribute("inert");
    await answer(STAINS, facts("A/3"));
    report(STAINS);
    expect(rest).not.toHaveAttribute("inert");
    expect(props.onOpened).toHaveBeenLastCalledWith("scan", [2000, 1500], "A3, field 1");
    // What it says about itself covers the picture.
    choose("Metadata");
    press("p");
    expect(requests()).toHaveLength(2);
    choose("2D");
    press("N", { shiftKey: true });
    expect(server.last.url).toBe("/files/scan?image=A%2F3%2F1");
  });

  it("that is a plate leaves the keys on its map after a press there", async () => {
    const plate = { rows: ["A"], columns: ["1", "2"], wells: ["A/1", "A/2"] };
    const facts = (well: string) => {
      const image = `${well}/0`;
      return { image, ultra: { plate: { ...plate, fields: [{ path: image }] } } };
    };
    mount();
    await answer(STAINS, facts("A/1"));
    report(STAINS);
    byPointer();
    const next = screen.getByRole("gridcell", { name: "A2" });
    focusOn(next);
    fireEvent.click(next);
    await answer(STAINS, facts("A/2"));
    report(STAINS);
    expect(next).toHaveFocus();
    press("ArrowLeft");
    expect(server.last.url).toBe("/files/scan?image=A%2F1%2F0");
    expect(screen.getByRole("gridcell", { name: "A1" })).toHaveFocus();
  });

  it("that is a plate hears N also after the browser has taken the focus away", async () => {
    const plate = { rows: ["A"], columns: ["1", "2", "3"], wells: ["A/1", "A/2", "A/3"] };
    const facts = (well: string) => {
      const image = `${well}/0`;
      return { image, ultra: { plate: { ...plate, fields: [{ path: image }] } } };
    };
    render(<button>Resources</button>);
    mount();
    await answer(STAINS, facts("A/1"));
    report(STAINS);
    press("n");
    // It does so with what is hidden or switched off while the next well is on its way.
    act(() => screen.getByRole("application").blur());
    expect(document.body).toHaveFocus();
    press("n");
    // This one is not meant for the viewer.
    focusOn(screen.getByRole("button", { name: "Resources" }));
    press("p");
    await answer(STAINS, facts("A/2"));
    report(STAINS);
    expect(server.last.url).toBe("/files/scan?image=A%2F3%2F0");
  });

  it("goes to the other one without a GPU, and so does every other file", () => {
    const { props } = mount();
    act(() => engine().giveUp("no-gpu"));
    expect(props.onNoGpu).toHaveBeenCalledOnce();
    expect(props.onRefused).not.toHaveBeenCalled();
  });

  it("that cannot be loaded says so in place of the picture, without the controls", async () => {
    const { change } = await mountOpen();
    change({ fileId: "cells" });
    server.last.answer(404);
    await settled();
    expect(screen.getByRole("alert")).toHaveTextContent("This file is not here, or not shared");
    expect(screen.queryByRole("tab")).not.toBeInTheDocument();
    expect(screen.queryByRole("button")).not.toBeInTheDocument();
    expect(panel()).not.toBeInTheDocument();
  });

  it("that cannot be loaded in full screen leaves a way out of it", async () => {
    const { change } = await mountOpen();
    press("f");
    change({ fileId: "cells" });
    server.last.answer(404);
    await settled();
    fireEvent.click(screen.getByRole("button", { name: "Exit full screen" }));
    expect(screen.queryByRole("button")).not.toBeInTheDocument();
  });

  it("can be tried again, and the keys go on from the picture", async () => {
    mount();
    server.last.answer(400);
    await settled();
    const again = screen.getByRole("button", { name: "Try again" });
    focusOn(again);
    fireEvent.click(again);
    expect(again).not.toBeInTheDocument();
    expect(document.body).not.toHaveFocus();
    await answer(SCAN);
    expect(screen.getByRole("application")).toHaveFocus();
  });
});

describe("the picture", () => {
  const stage = () => document.querySelector(".lens-stage");
  const panes = () => screen.getByRole("tabpanel");

  it("is hidden until the engine has reported about its file", async () => {
    const { change } = await mountOpen();
    // The canvas may still be empty, or show the file before.
    expect(stage()).toHaveAttribute("data-has-picture", "false");
    report(SCAN);
    expect(stage()).toHaveAttribute("data-has-picture", "true");
    change({ fileId: "cells" });
    expect(stage()).toHaveAttribute("data-has-picture", "false");
    await answer(CELLS);
    expect(stage()).toHaveAttribute("data-has-picture", "false");
    report(CELLS);
    expect(stage()).toHaveAttribute("data-has-picture", "true");
  });

  it("is hidden while a busy engine still keeps the one before under the next name", async () => {
    await mountOpen();
    const complete = reportOn(sessionFor(SCAN).session);
    act(() => engine().events.onReport({ ...complete, keepsPicture: true }));
    expect(stage()).toHaveAttribute("data-has-picture", "false");
    report(SCAN);
    expect(stage()).toHaveAttribute("data-has-picture", "true");
  });

  it("has the size from the start that the panel leaves, unless its file has none", async () => {
    const { change } = mount();
    expect(panes()).toHaveAttribute("data-viewer-panel", "true");
    await answer(SCAN);
    expect(panes()).toHaveAttribute("data-viewer-panel", "true");
    change({ fileId: "photo" });
    await answer(PHOTO);
    expect(panes()).not.toHaveAttribute("data-viewer-panel");
    // The stage of the last file stays as it was.
    change({ fileId: "scan" });
    expect(panes()).not.toHaveAttribute("data-viewer-panel");
  });

  it("with a panel is never drawn for the stage without one, nor the other way round", async () => {
    const beside: Surface = { ...SURFACE, width: 300, device: [600, SURFACE.device[1]] };
    measured = () => (document.querySelector("[data-viewer-panel=true]") ? beside : SURFACE);
    const sizes = () => engine().told.flatMap(({ stage }) => (stage ? [stage.size] : []));
    const { change } = await mountOpen(PHOTO, { fileId: "photo" });
    expect(sizes()).toEqual([SURFACE.device]);
    change({ fileId: "scan" });
    await answer(SCAN);
    expect(sizes()).toEqual([beside.device]);
    change({ fileId: "photo" });
    await answer(PHOTO);
    expect(sizes()).toEqual([SURFACE.device]);
  });
});

describe("a button on the picture", () => {
  it("leaves the keys where they act when it goes", async () => {
    await mountOpen();
    report(SCAN, 2);
    const again = screen.getByRole("button", { name: "Try again" });
    focusOn(again);
    fireEvent.click(again);
    report(SCAN);
    expect(again).not.toBeInTheDocument();
    expect(screen.getByRole("application")).toHaveFocus();
    expect(screen.getByText("Loaded")).toBeInTheDocument();
    press("m");
    expect(measuring()).toBeChecked();
  });
});

describe("between two files", () => {
  it("nobody is told that what the one before lacked has been loaded", async () => {
    const { change } = await mountOpen();
    report(SCAN, 2);
    change({ fileId: "cells" });
    await answer(CELLS);
    report(CELLS);
    expect(screen.queryByText("Loaded")).not.toBeInTheDocument();
  });

  it("the controls stay in their places, but cannot be used", async () => {
    const { change } = await mountOpen();
    const views = screen.getByRole("tablist", { name: "View" });
    expect(views).not.toHaveAttribute("inert");
    change({ fileId: "cells" });
    expect(views).toHaveAttribute("inert");
    expect(panel()).toHaveAttribute("inert");
    expect(screen.getByRole("tabpanel")).toHaveAttribute("aria-busy", "true");
    await answer(CELLS);
    expect(screen.getByRole("tablist", { name: "View" })).not.toHaveAttribute("inert");
    expect(panel()).not.toHaveAttribute("inert");
    expect(screen.getByRole("tabpanel")).toHaveAttribute("aria-busy", "false");
  });

  it("nothing says what the one before says about itself", async () => {
    const { change } = await mountOpen();
    choose("Metadata");
    expect(screen.getByRole("group", { name: "Metadata" })).toHaveTextContent("512 × 512 × 40");
    change({ fileId: "cells", name: "cells.ome.zarr" });
    expect(screen.queryByRole("group", { name: "Metadata" })).not.toBeInTheDocument();
  });

  it("nothing shows the data of the one before, and then its own is shown if it has any", async () => {
    const data = () => screen.queryByRole("group", { name: "Data", hidden: true });
    const { change } = await mountOpen(SCAN, { data: "Tables of the first" });
    choose("Data");
    expect(data()).toHaveTextContent("Tables of the first");
    change({ fileId: "second", data: "Tables of the second" });
    expect(data()).not.toBeInTheDocument();
    await answer(SCAN);
    expect(data()).toHaveTextContent("Tables of the second");
    change({ fileId: "third", data: null });
    await answer(SCAN);
    expect(data()).not.toBeInTheDocument();
    expect(screen.getByRole("tab", { name: "2D" })).toHaveAttribute("aria-selected", "true");
  });

  it("none is open while nobody knows which one is next", async () => {
    const { props, change } = await mountOpen();
    change({ fileId: null });
    expect(screen.getByRole("tabpanel")).toHaveAttribute("aria-busy", "true");
    expect(server.requests).toHaveLength(1);
    change({ fileId: "cells" });
    await answer(CELLS);
    expect(props.onOpened).toHaveBeenLastCalledWith("cells", [1024, 1024, 96], null);
  });

  it("the focus comes back to the control that had it", async () => {
    const { change } = await mountOpen();
    byKeyboard();
    const slices = screen.getByRole("tab", { name: "Slices" });
    focusOn(slices);
    expect(slices).toHaveAttribute("aria-selected", "true");
    change({ fileId: "cells" });
    // The browser takes it from a control that is switched off.
    act(() => slices.blur());
    await answer(CELLS);
    // This file opens as every other one, and a tab that got the focus would be chosen.
    expect(screen.getByRole("tab", { name: "2D" })).toHaveFocus();
    expect(screen.getByRole("tab", { name: "2D" })).toHaveAttribute("aria-selected", "true");
  });

  it("the focus comes back to a control of the panel", async () => {
    const { change } = await mountOpen();
    byKeyboard();
    focusOn(measuring());
    change({ fileId: "cells" });
    act(() => measuring().blur());
    await answer(CELLS);
    expect(measuring()).toHaveFocus();
  });

  it("the list of keys is gone with a file that fails, and stays so", async () => {
    const { change } = await mountOpen();
    press("?");
    expect(screen.getByRole("dialog", { name: "Keys" })).toBeInTheDocument();
    change({ fileId: "broken" });
    server.last.answer(500);
    await settled();
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    change({ fileId: "cells" });
    await answer(CELLS);
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });

  it("the focus comes back to the list that was used, wherever that stands now", async () => {
    await mountOpen();
    byKeyboard();
    fireEvent.click(screen.getByRole("button", { name: "More contrast" }));
    const colors = () => screen.getByRole("combobox", { name: "Colors" });
    focusOn(colors());
    press("Enter");
    focusOn(screen.getByRole("option", { name: "Labels" }));
    press("Enter");
    await answer({ ...SCAN, semantics: "labels" });
    expect(colors()).toHaveTextContent("Labels");
    expect(colors()).toHaveFocus();
  });

  it("the focus comes back there, too, if the choice of a speed leaves meanwhile", async () => {
    await mountOpen();
    byKeyboard();
    report(SCAN);
    press(" ");
    const speed = screen.getByRole("combobox", { name: "Speed" });
    fireEvent.click(screen.getByRole("button", { name: "More contrast" }));
    const colors = () => screen.getByRole("combobox", { name: "Colors" });
    focusOn(colors());
    press("Enter");
    focusOn(screen.getByRole("option", { name: "Labels" }));
    press("Enter");
    expect(speed).not.toBeInTheDocument();
    // The list has closed, and its button is switched off. The picture must not take the focus now.
    expect(document.body).toHaveFocus();
    await answer({ ...SCAN, semantics: "labels" });
    expect(colors()).toHaveFocus();
  });

  it("the focus stays where somebody goes while the next one opens", async () => {
    render(<button>Resources</button>);
    const { change } = await mountOpen();
    byKeyboard();
    focusOn(screen.getByRole("tab", { name: "Slices" }));
    change({ fileId: "cells" });
    focusOn(screen.getByRole("button", { name: "Resources" }));
    await answer(CELLS);
    expect(screen.getByRole("button", { name: "Resources" })).toHaveFocus();
  });
});

describe("the focus", () => {
  it("is on the picture when the viewer opens", async () => {
    await mountOpen();
    expect(screen.getByRole("application")).toHaveFocus();
  });

  it("stays where somebody types, and with a button that was reached by keyboard", async () => {
    render(
      <>
        <input aria-label="Search" />
        <button>Files</button>
      </>,
    );
    byPointer();
    focusOn(screen.getByRole("textbox", { name: "Search" }));
    const { change } = await mountOpen();
    expect(screen.getByRole("textbox", { name: "Search" })).toHaveFocus();
    byKeyboard();
    focusOn(screen.getByRole("button", { name: "Files" }));
    change({ fileId: "cells" });
    await answer(CELLS);
    expect(screen.getByRole("button", { name: "Files" })).toHaveFocus();
  });

  it("goes to the picture after a view was chosen with the pointer", async () => {
    await mountOpen(SCAN, { data: "Tables" });
    byPointer();
    choose("Slices");
    expect(screen.getAllByRole("application")[0]).toHaveFocus();
    for (const cover of ["Data", "Metadata"]) {
      choose(cover);
      expect(screen.getByRole("group", { name: cover })).toHaveFocus();
    }
    choose("Slices");
    expect(screen.getAllByRole("application")[0]).toHaveFocus();
  });

  it("comes back to the picture after a click beside the controls", async () => {
    await mountOpen();
    press("f");
    byPointer();
    // Nothing there takes the focus, so the browser has given it to the page.
    act(() => screen.getByRole("application").blur());
    fireEvent.click(screen.getByText("scan.nii"));
    expect(screen.getByRole("application")).toHaveFocus();
  });

  it("goes to the picture when the choice of a speed leaves, also out of its list", async () => {
    await mountOpen();
    report(SCAN);
    const picture = screen.getByRole("application");
    const speed = () => screen.queryByRole("combobox", { name: "Speed" });
    for (const isOpen of [false, true]) {
      press(" ");
      focusOn(speed() as HTMLElement);
      if (isOpen) press("ArrowDown");
      expect(screen.queryAllByRole("listbox")).toHaveLength(isOpen ? 1 : 0);
      fireEvent.wheel(picture, { clientX: 100, clientY: 100, deltaY: 120 });
      await settled();
      expect(speed()).not.toBeInTheDocument();
      expect(picture).toHaveFocus();
    }
  });

  it("stays on a control that was clicked", async () => {
    await mountOpen();
    byPointer();
    focusOn(measuring());
    fireEvent.click(measuring());
    expect(measuring()).toHaveFocus();
  });

  it("stays on the views while they are chosen by keyboard", async () => {
    await mountOpen();
    byKeyboard();
    choose("Slices");
    expect(screen.getByRole("tab", { name: "Slices" })).toHaveFocus();
  });
});

describe("a key", () => {
  it("acts wherever in the viewer the focus is", async () => {
    await mountOpen();
    focusOn(screen.getByRole("tab", { name: "2D" }));
    press("m");
    expect(measuring()).toBeChecked();
    press("f");
    expect(screen.getByRole("button", { name: "Exit full screen" })).toBeInTheDocument();
  });

  it("belongs to the field in which somebody types, Esc included", async () => {
    await mountOpen();
    press("m");
    press("f");
    const field = within(panel() as HTMLElement).getAllByRole("textbox")[0];
    focusOn(field);
    fireEvent.change(field, { target: { value: "7" } });
    press("m");
    press("f");
    press("?");
    press("Escape");
    expect(measuring()).toBeChecked();
    expect(screen.getByRole("button", { name: "Exit full screen" })).toBeInTheDocument();
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });

  it("belongs to a list of choices, too", async () => {
    await mountOpen(CELLS);
    focusOn(screen.getByRole("combobox", { name: "Channel" }));
    press("m");
    expect(measuring()).not.toBeChecked();
  });

  it("that a button uses is its own", async () => {
    await mountOpen();
    report(SCAN);
    focusOn(screen.getByRole("button", { name: "Full screen" }));
    expect(press("Enter")).toBe(true);
    focusOn(screen.getByRole("application"));
    expect(press("Enter")).toBe(false);
  });

  it("Space plays and pauses, but presses a button that has the focus", async () => {
    await mountOpen(CELLS);
    report(CELLS);
    expect(press(" ")).toBe(false);
    expect(screen.getByRole("button", { name: "Time, pause" })).toBeInTheDocument();
    expect(screen.getByText("Playing")).toBeInTheDocument();
    expect(press(" ")).toBe(false);
    expect(screen.getByText("Paused. Time 1 of 12")).toBeInTheDocument();
    focusOn(screen.getByRole("button", { name: "Full screen" }));
    expect(press(" ")).toBe(true);
    expect(screen.getByRole("button", { name: "Time, play" })).toBeInTheDocument();
  });

  it("Space does nothing more while it is held, where it has played something", async () => {
    await mountOpen(CELLS);
    report(CELLS);
    /** Whether the page may scroll: with the press, and while the key is held. */
    const hold = (element: HTMLElement) => {
      focusOn(element);
      return [press(" "), press(" ", { repeat: true })];
    };
    expect(hold(screen.getByRole("slider", { name: "Slice" }))).toEqual([false, false]);
    expect(screen.getByRole("button", { name: "Time, pause" })).toBeInTheDocument();
    expect(hold(screen.getByRole("button", { name: "Full screen" }))).toEqual([true, true]);
    choose("Metadata");
    expect(hold(screen.getByRole("tabpanel"))).toEqual([true, true]);
  });

  it("with ⌘ or Ctrl belongs to the browser", async () => {
    await mountOpen();
    expect(press("f", { metaKey: true })).toBe(true);
    expect(press("f", { ctrlKey: true })).toBe(true);
    expect(screen.getByRole("button", { name: "Full screen" })).toBeInTheDocument();
  });

  it("says the new place to somebody who does not see it, and while it is held only the last", async () => {
    await mountOpen(CELLS);
    report(CELLS);
    const rest = () => act(() => vi.advanceTimersByTimeAsync(500));
    const hold = (name: string) => {
      const button = screen.getByRole("button", { name });
      for (let n = 0; n < 3; n += 1) fireEvent.click(button);
    };
    for (let n = 0; n < 5; n += 1) press("ArrowUp");
    expect(screen.getByText("Slice 50 of 96")).toBeInTheDocument();
    await rest();
    expect(screen.getByText("Slice 54 of 96")).toBeInTheDocument();
    await rest();
    hold("Slice, next");
    expect(screen.getByText("Slice 55 of 96")).toBeInTheDocument();
    await rest();
    expect(screen.getByText("Slice 57 of 96")).toBeInTheDocument();
    hold("Time, next");
    expect(screen.getByText("Time 2 of 12")).toBeInTheDocument();
    // Each of them is a change of its own.
    press("1");
    expect(screen.getByText("DAPI off")).toBeInTheDocument();
    press("2");
    expect(screen.getByText("GFP off")).toBeInTheDocument();
    await rest();
    expect(screen.getByText("Time 4 of 12")).toBeInTheDocument();
  });

  it("says that full screen begins and ends", async () => {
    await mountOpen();
    press("f");
    expect(screen.getByText("Full screen")).toBeInTheDocument();
    press("f");
    expect(screen.getByText("Full screen is off")).toBeInTheDocument();
  });

  it.each(["Data", "Metadata"])("for the pictures rests under %s, the others do not", async (cover) => {
    await mountOpen(SCAN, { data: "Tables" });
    choose(cover);
    press("m");
    press("ArrowUp");
    expect(screen.queryByText("Slice 22 of 40")).not.toBeInTheDocument();
    press("?");
    expect(screen.getByRole("dialog", { name: "Keys" })).toBeInTheDocument();
    fireEvent.keyDown(screen.getByRole("dialog"), { key: "Escape" });
    choose("2D");
    expect(measuring()).not.toBeChecked();
  });

  it("does nothing between two files, except for full screen", async () => {
    const { change } = await mountOpen();
    const focused = screen.getByRole("application");
    change({ fileId: "cells" });
    // The browser takes it from a tile that is hidden.
    act(() => focused.blur());
    press("m");
    expect(measuring()).not.toBeChecked();
    press("f");
    expect(screen.getByRole("button", { name: "Exit full screen" })).toBeInTheDocument();
  });
});

describe("Esc", () => {
  const mountInSheet = async () => {
    const onOpenChange = vi.fn();
    await mountOpen(SCAN, {}, (viewer) => (
      <Sheet open onOpenChange={onOpenChange}>
        <SheetContent
          aria-describedby={undefined}
          onOpenAutoFocus={(event) => event.preventDefault()}
        >
          <SheetTitle>scan.nii</SheetTitle>
          {viewer}
        </SheetContent>
      </Sheet>
    ));
    return onOpenChange;
  };

  it("ends one thing at a time, and the sheet around the viewer last", async () => {
    byPointer();
    const onOpenChange = await mountInSheet();
    report(SCAN);
    expect(screen.getByRole("application")).toHaveFocus();
    press("f");
    press("Enter");
    press("m");
    // The value at the point, which is being read.
    const value = screen.getByText("…");
    expect(measuring()).toBeChecked();

    press("Escape");
    expect(measuring()).not.toBeChecked();
    expect(screen.getByText("Measuring is off").parentElement).toHaveClass("sr-only");
    expect(value).toBeInTheDocument();
    press("Escape");
    expect(value).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Exit full screen" })).toBeInTheDocument();
    press("Escape");
    expect(screen.getByRole("button", { name: "Full screen" })).toBeInTheDocument();
    expect(onOpenChange).not.toHaveBeenCalled();
    press("Escape");
    expect(onOpenChange).toHaveBeenCalledExactlyOnceWith(false);
  });

  it("in a field takes back what was typed, then leads out of it, and closes nothing", async () => {
    const onOpenChange = await mountInSheet();
    const field = screen.getByRole("textbox", { name: /Slice/ });
    focusOn(field);
    const before = (field as HTMLInputElement).value;
    fireEvent.change(field, { target: { value: "7" } });
    press("Escape");
    expect(field).toHaveValue(before);
    expect(field).toHaveFocus();
    press("Escape");
    expect(screen.getByRole("application")).toHaveFocus();
    expect(onOpenChange).not.toHaveBeenCalled();
  });

  it("is heard while the focus is on the sheet itself, as after a click on its free ground", async () => {
    const onOpenChange = await mountInSheet();
    press("f");
    press("m");
    focusOn(screen.getByRole("dialog"));
    press("Escape");
    expect(measuring()).not.toBeChecked();
    press("Escape");
    expect(screen.getByRole("button", { name: "Full screen" })).toBeInTheDocument();
    expect(onOpenChange).not.toHaveBeenCalled();
    press("Escape");
    expect(onOpenChange).toHaveBeenCalledExactlyOnceWith(false);
  });

  it("elsewhere on the page is not meant for the viewer", async () => {
    render(<button>Resources</button>);
    await mountOpen();
    press("m");
    focusOn(screen.getByRole("button", { name: "Resources" }));
    expect(press("Escape")).toBe(true);
    expect(measuring()).toBeChecked();
  });

  it("closes a list of choices and nothing under it", async () => {
    await mountOpen(CELLS);
    press("m");
    focusOn(screen.getByRole("combobox", { name: "Channel" }));
    press("Enter");
    const list = screen.getByRole("listbox");
    fireEvent.keyDown(list, { key: "Escape" });
    expect(list).not.toBeInTheDocument();
    expect(measuring()).toBeChecked();
  });

  it("in the search field of a list closes the list and leads back to its button", async () => {
    await mountOpen(STAINS);
    const onStage = vi.fn();
    screen.getByRole("application").addEventListener("focus", onStage);
    const button = screen.getByRole("button", { name: /^Choose channels/ });
    focusOn(button);
    fireEvent.click(button);
    expect(screen.getByRole("dialog")).toContainElement(document.activeElement as HTMLElement);
    press("Escape");
    await settled();
    expect(button).toHaveFocus();
    expect(onStage).not.toHaveBeenCalled();
  });

  it("closes the list of keys and nothing under it", async () => {
    await mountOpen();
    press("m");
    press("?");
    const list = screen.getByRole("dialog", { name: "Keys" });
    fireEvent.keyDown(within(list).getByRole("button", { name: "Close" }), { key: "Escape" });
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(measuring()).toBeChecked();
  });

  it("that nobody needs is left to the page", async () => {
    await mountOpen();
    expect(press("Escape")).toBe(true);
  });
});

describe("the menu", () => {
  const openMenu = () => fireEvent.contextMenu(screen.getByRole("application"));

  it("offers the original of a file, and a store, which is a folder, as a ZIP file", async () => {
    const { change } = await mountOpen();
    openMenu();
    expect(screen.getByRole("menuitem", { name: "Download original" })).toBeInTheDocument();
    change({ isFolder: true });
    expect(screen.getByRole("menuitem", { name: "Download as zip" })).toBeInTheDocument();
    expect(screen.queryByRole("menuitem", { name: "Download original" })).not.toBeInTheDocument();
  });

  it("gives the focus back to the picture", async () => {
    await mountOpen();
    openMenu();
    const fit = screen.getByRole("menuitem", { name: "Fit image to view" });
    focusOn(fit);
    fireEvent.click(fit);
    await settled();
    expect(screen.getByRole("application")).toHaveFocus();
  });

  it("opens the list of keys, which has the focus until it closes", async () => {
    await mountOpen();
    openMenu();
    fireEvent.click(screen.getByRole("menuitem", { name: "Keys" }));
    await settled();
    const list = screen.getByRole("dialog", { name: "Keys" });
    expect(list).toContainElement(document.activeElement as HTMLElement);
    fireEvent.click(within(list).getByRole("button", { name: "Close" }));
    await settled();
    expect(screen.getByRole("application")).toHaveFocus();
  });
});

describe("a video", () => {
  const openMenu = () => fireEvent.contextMenu(screen.getByRole("application"));
  const canMake = (supported: boolean) =>
    vi.stubGlobal("VideoEncoder", { isConfigSupported: () => Promise.resolve({ supported }) });

  it("is offered only by a browser that can make one", async () => {
    canMake(false);
    await mountOpen(CELLS);
    openMenu();
    expect(screen.queryByRole("menuitem", { name: "Save video" })).not.toBeInTheDocument();
  });

  it("begins with what is playing, which then stands, and has the numbers in the picture", async () => {
    canMake(true);
    await mountOpen(CELLS);
    report(CELLS);
    fireEvent.click(screen.getByRole("button", { name: "Slice, play" }));
    expect(screen.queryByText("XY 49/96")).not.toBeInTheDocument();
    openMenu();
    fireEvent.click(screen.getByRole("menuitem", { name: "Save video" }));
    await settled();
    const dialog = screen.getByRole("dialog", { name: "Save video" });
    expect(within(dialog).getByRole("radio", { name: "Slice" })).toBeChecked();
    expect(screen.getByRole("button", { name: "Slice, play", hidden: true })).toBeInTheDocument();
    expect(screen.getByText("XY 49/96")).toBeInTheDocument();
    fireEvent.click(within(dialog).getByRole("button", { name: "Cancel" }));
    await settled();
    expect(screen.queryByText("XY 49/96")).not.toBeInTheDocument();
    expect(screen.getByRole("application")).toHaveFocus();
  });
});

describe("the button for the menu", () => {
  const button = () => screen.getByRole("button", { name: "More actions" });
  const offers = () =>
    [...screen.getByRole("menu").querySelectorAll('[role^="menuitem"]')].map(
      ({ textContent }) => textContent,
    );
  const close = async () => {
    press("Escape");
    await settled();
    expect(screen.queryByRole("menu")).not.toBeInTheDocument();
  };

  it("opens what a right click opens, but is about no place in the data", async () => {
    await mountOpen();
    report(SCAN);
    fireEvent.contextMenu(screen.getByRole("application"), { clientX: 300, clientY: 300 });
    const all = offers();
    expect(all).toContain("Copy position and value");
    await close();
    fireEvent.pointerDown(button(), { button: 0 });
    expect(offers()).toEqual(all.filter((offer) => offer !== "Copy position and value"));
  });

  it("gives the keys to the picture after a click, and to the button after a key", async () => {
    await mountOpen();
    fireEvent.pointerDown(button(), { button: 0 });
    byPointer();
    fireEvent.click(screen.getByRole("menuitem", { name: "Fit image to view" }));
    await settled();
    expect(screen.getByRole("application")).toHaveFocus();
    focusOn(button());
    byKeyboard();
    press("Enter");
    expect(offers()).not.toEqual([]);
    await close();
    expect(button()).toHaveFocus();
  });

  it("opens the list of keys, and then gives the focus back", async () => {
    await mountOpen();
    focusOn(button());
    byKeyboard();
    press("Enter");
    fireEvent.click(screen.getByRole("menuitem", { name: "Keys" }));
    await settled();
    const list = screen.getByRole("dialog", { name: "Keys" });
    expect(list).toContainElement(document.activeElement as HTMLElement);
    fireEvent.click(within(list).getByRole("button", { name: "Close" }));
    await settled();
    expect(button()).toHaveFocus();
  });

  it("is there with a file whose picture can be seen", async () => {
    const { change } = mount();
    expect(screen.queryByRole("button", { name: "More actions" })).not.toBeInTheDocument();
    await answer(SCAN);
    choose("Metadata");
    expect(screen.queryByRole("button", { name: "More actions" })).not.toBeInTheDocument();
    choose("2D");
    expect(button().closest("[inert]")).toBeNull();
    change({ fileId: "next" });
    expect(button().closest("[inert]")).not.toBeNull();
  });
});

describe("full screen", () => {
  it("has the name of the file, and gives the room of the panel to the picture", async () => {
    await mountOpen();
    expect(screen.queryByRole("button", { name: "Hide panel" })).not.toBeInTheDocument();
    press("f");
    const viewer = screen.getByRole("region", { name: "Image viewer" });
    expect(viewer).toHaveTextContent("scan.nii");
    expect(viewer).toHaveTextContent("Volume · 512 × 512 × 40 vox");
    fireEvent.click(screen.getByRole("button", { name: "Hide panel" }));
    expect(panel()).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Show panel" }));
    expect(panel()).toBeInTheDocument();
  });

  it.each(["Data", "Metadata"])("offers no way to hide a panel that %s covers", async (cover) => {
    await mountOpen(SCAN, { data: "Tables" });
    press("f");
    choose(cover);
    expect(screen.queryByRole("button", { name: "Hide panel" })).not.toBeInTheDocument();
    choose("2D");
    expect(screen.getByRole("button", { name: "Hide panel" })).toBeInTheDocument();
  });

  it("brings the panel back when it ends", async () => {
    await mountOpen();
    press("f");
    fireEvent.click(screen.getByRole("button", { name: "Hide panel" }));
    press("f");
    expect(panel()).toBeInTheDocument();
  });

  it("shows the picture alone with the views on a phone", async () => {
    isPhone = true;
    await mountOpen();
    expect(panel()).toBeInTheDocument();
    press("f");
    expect(panel()).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Hide panel" })).not.toBeInTheDocument();
    expect(screen.queryByText("scan.nii")).not.toBeInTheDocument();
    expect(screen.getAllByRole("tab")).toHaveLength(4);
  });

  it("gives the focus to the picture if a button took it away with it", async () => {
    await mountOpen();
    press("f");
    const hide = screen.getByRole("button", { name: "Hide panel" });
    focusOn(hide);
    press("f");
    expect(hide).not.toBeInTheDocument();
    expect(screen.getByRole("application")).toHaveFocus();
  });
});

describe("a threshold", () => {
  it("is saved with the file, and the workspace learns it for the previous viewer", async () => {
    const patchResourceMetadata = vi.fn(async (_: string, metadata: Record<string, unknown>) => {
      const { selections, ...message } = metadata.ultra_viewer_calibration_v1 as MaskMessage;
      const { expected_revision, ...entry } = selections["c0:t0"];
      const next = { ...entry, revision: expected_revision + 1 };
      const kept = { ...message, selections: { "c0:t0": next } };
      return { resource: { metadata: { ultra_viewer_calibration_v1: kept } } };
    });
    const client = { ...apiClient, patchResourceMetadata } as unknown as ApiClient;
    const { props } = mount({ apiClient: client });
    const channels = [{ window: { low: 0, high: 2000 } }];
    const saved = [savedMask(1310, { revision: 4 })];
    const masks = { source_sha256: SHA, may_save: true, saved };
    await answer({ ...SCAN, channels }, { ultra: { masks } });
    report({ ...SCAN, channels });
    const field = screen.getByRole("textbox", { name: "Threshold" });
    fireEvent.change(field, { target: { value: "900" } });
    fireEvent.keyDown(field, { key: "Enter" });
    await act(async () => screen.getByRole("button", { name: "Replace it" }).click());
    expect(screen.getByRole("button", { name: "Remove the saved threshold" })).toBeInTheDocument();
    expect(patchResourceMetadata).toHaveBeenCalledTimes(1);
    const replaced = { render_mode: "mask", threshold_value: 900, revision: 5 };
    expect(props.onMasksSaved).toHaveBeenCalledExactlyOnceWith("scan", {
      version: 1,
      source_sha256: SHA,
      selections: { "c0:t0": expect.objectContaining(replaced) },
    });
  });
});
