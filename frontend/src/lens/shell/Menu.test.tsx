import { act, fireEvent, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { downloadBlob, downloadFromUrl } from "@/components/viewer/captureView";
import { showActionToast, showErrorToast } from "@/lib/toast";
import type { PlaneReport } from "../engine/protocol";
import type { LensState } from "../model/state";
import {
  CELLS,
  DEEP_PHOTO,
  FILM,
  ORGANS,
  PHOTO,
  renderInLens,
  reportOn,
  SCAN,
  sessionFor,
  type FileLike,
} from "../testing";
import { Menu, type MenuProps } from "./Menu";
import { MenuButton } from "./MenuButton";
import { pictureOf, type StagePicture } from "./picture";
import { pixelOf } from "./stage/listeners";

vi.mock("./picture", () => ({ pictureOf: vi.fn() }));
vi.mock("@/lib/toast", () => ({ showActionToast: vi.fn(), showErrorToast: vi.fn() }));
vi.mock("@/components/viewer/captureView", async (original) => ({
  ...(await original<object>()),
  downloadBlob: vi.fn(),
  downloadFromUrl: vi.fn(),
}));

const PNG = new Blob(["png"], { type: "image/png" });

class ClipboardItem {
  constructor(readonly parts: Record<string, Promise<Blob>>) {
    // A real one waits for all of them, whether it is written or not.
    for (const part of Object.values(parts)) part.catch(() => {});
  }
}
const write = vi.fn<(items: ClipboardItem[]) => Promise<void>>();
let isTouch = false;
const page = document.documentElement;

beforeEach(() => {
  isTouch = false;
  page.dataset.focusSource = "pointer";
  write.mockReset().mockResolvedValue();
  const picture = { blob: PNG, name: "axial-21", isUnfinished: false };
  vi.mocked(pictureOf).mockReset().mockResolvedValue(picture);
  Object.defineProperty(navigator, "clipboard", { configurable: true, value: { write } });
  vi.stubGlobal("ClipboardItem", ClipboardItem);
  vi.stubGlobal("matchMedia", (query: string) => ({
    matches: isTouch && query.includes("coarse"),
  }));
});
afterEach(() => {
  vi.useRealTimers();
  delete page.dataset.focusSource;
  Reflect.deleteProperty(navigator, "clipboard");
  vi.unstubAllGlobals();
  vi.clearAllMocks();
});

/** The menu around a stage with one tile and a button on it. */
const show = (like: FileLike, given: Partial<MenuProps> = {}, change: Partial<LensState> = {}) => {
  const { session, engine } = sessionFor(like, change);
  session.onReport(reportOn(session));
  const props: MenuProps = {
    session,
    name: "scan.nii.gz",
    downloadUrl: "/files/scan/download",
    isFolder: false,
    fullscreen: { isOn: false, toggle: vi.fn(), leave: vi.fn() },
    onVideo: vi.fn(),
    onKeys: vi.fn(),
    onUsePrevious: vi.fn(),
    onClosed: vi.fn(),
    children: (
      <div>
        <div data-tile="2" tabIndex={0} role="application" aria-label="Axial" />
        <button>Zoom in</button>
      </div>
    ),
    ...given,
  };
  const rendered = renderInLens(<Menu {...props} />, session, { picture: "1" });
  return { ...rendered, props, session, engine };
};

const tile = () => screen.getByRole("application");
/** A right click. This place is in the data of every file here. */
const open = (place = { clientX: 300, clientY: 300 }) => fireEvent.contextMenu(tile(), place);
const offers = () =>
  [...screen.getByRole("menu").querySelectorAll('[role^="menuitem"]')].map(
    ({ textContent }) => textContent,
  );
const choose = (name: string) => fireEvent.click(screen.getByRole("menuitem", { name }));

describe("the menu", () => {
  it("offers what can be done with the picture, in this order", () => {
    show(SCAN);
    open();
    expect(offers()).toEqual([
      "Fit image to view",
      "Measure",
      "Copy position and value",
      "Copy picture",
      "Save picture",
      "Save video",
      "Download original",
      "Full screen",
      "Keys",
      "Use the previous viewer",
    ]);
  });

  it("offers nothing that cannot be done", () => {
    isTouch = true;
    show(SCAN, { downloadUrl: null, onVideo: null, onUsePrevious: null }, { view: "volume" });
    open();
    expect(offers()).toEqual([
      "Fit image to view",
      "Copy picture",
      "Save picture",
      "Full screen",
    ]);
  });

  it("offers a video only where something can move", () => {
    const { unmount } = show(SCAN, {}, { view: "volume" });
    open();
    expect(offers()).toContain("Save video");
    unmount();
    show(PHOTO);
    open();
    expect(offers()).not.toContain("Save video");
  });

  it("copies no position where there is no data", () => {
    show(SCAN);
    open({ clientX: 300, clientY: 2 });
    expect(offers()).not.toContain("Copy position and value");
  });

  it("copies no picture where the browser cannot", () => {
    vi.stubGlobal("ClipboardItem", undefined);
    show(SCAN);
    open();
    expect(offers()).not.toContain("Copy picture");
    expect(offers()).toContain("Copy position and value");
  });

  it.each([
    ["a colour picture as channels", PHOTO, "Show as channels", "intensity"],
    [
      "three channels of 8 bits as a colour picture",
      { ...PHOTO, semantics: "intensity" },
      "Show as a color picture",
      "rgb",
    ],
    [
      "a stack of them, too",
      { ...PHOTO, size: [64, 64, 9], semantics: "intensity" },
      "Show as a color picture",
      "rgb",
    ],
    [
      "three flat channels of 16 bits as a colour picture",
      { ...DEEP_PHOTO, semantics: "intensity" },
      "Show as a color picture",
      "rgb",
    ],
  ] satisfies [string, FileLike, string, string][])("shows %s", (_what, like, name, meaning) => {
    const { controller } = show(like);
    const setMeaning = vi.spyOn(controller, "setMeaning").mockImplementation(() => {});
    open();
    expect(offers().filter((offer) => offer?.startsWith("Show as"))).toEqual([name]);
    choose(name);
    expect(setMeaning).toHaveBeenCalledExactlyOnceWith(meaning);
  });

  it.each([
    ["a scan", SCAN],
    ["labels", { ...ORGANS, channels: [{}, {}, {}] }],
    ["four channels", CELLS],
    ["a stack with three stains", { ...CELLS, channels: [{}, {}, {}] }],
  ] as const)("does not offer that for %s", (_what, like) => {
    show(like);
    open();
    expect(offers().join()).not.toContain("Show as");
  });

  it("shows whether somebody is measuring, and switches it", () => {
    const { session } = show(SCAN);
    open();
    const measure = screen.getByRole("menuitemcheckbox", { name: "Measure" });
    expect(measure).not.toBeChecked();
    fireEvent.click(measure);
    expect(session.state.get().isMeasuring).toBe(true);
    open();
    expect(screen.getByRole("menuitemcheckbox", { name: "Measure" })).toBeChecked();
  });

  it("ends full screen as well", () => {
    const fullscreen = { isOn: true, toggle: vi.fn(), leave: vi.fn() };
    show(SCAN, { fullscreen });
    open();
    choose("Exit full screen");
    expect(fullscreen.toggle).toHaveBeenCalledOnce();
  });
});

describe("it opens", () => {
  it("by keyboard in the middle of the slice, where the reading is", () => {
    page.dataset.focusSource = "keyboard";
    const { engine, session } = show(SCAN);
    // Mirrored, as a patient is seen from the feet: half a pixel to the right of the middle
    // begins another sample.
    const report = reportOn(session);
    const { frame } = report.viewports[0].plane as PlaneReport;
    frame.origin[0] = 511 - frame.origin[0];
    frame.du[0] *= -1;
    session.onReport(report);
    session.setFocus(2, true);
    vi.spyOn(tile(), "getBoundingClientRect").mockReturnValue(new DOMRect(0, 0, 772, 796));
    fireEvent.keyDown(tile(), { key: "F10", shiftKey: true });
    const [read, copied] = engine.probes;
    expect(copied).toMatchObject({ index: read.index, channels: [0] });
  });

  it("for the sample that the reading shows under the pointer", () => {
    const { engine, session } = show(SCAN);
    const place = { clientX: 300, clientY: 300 };
    session.setPointer(pixelOf({ currentTarget: tile(), ...place }));
    open(place);
    const [read, copied] = engine.probes;
    expect(copied.index).toEqual(read.index);
  });

  it("where it was pressed, also if the browser rounds that place", () => {
    const { engine } = show(SCAN);
    fireEvent.pointerDown(tile(), { clientX: 300.9, clientY: 300.9, button: 2 });
    open({ clientX: 300, clientY: 300 });
    choose("Copy position and value");
    expect(engine.probes[0].index).toEqual([199, 191, 20]);
  });

  it("neither for a button on the picture nor without a file", () => {
    const { unmount } = show(SCAN);
    fireEvent.contextMenu(screen.getByRole("button", { name: "Zoom in" }));
    expect(screen.queryByRole("menu")).not.toBeInTheDocument();
    unmount();
    show(SCAN, { session: null });
    const isLeftToTheBrowser = open();
    expect(isLeftToTheBrowser).toBe(true);
    expect(screen.queryByRole("menu")).not.toBeInTheDocument();
  });

  it("for one file, and is gone with it", () => {
    const { props, rerender } = show(SCAN);
    open();
    rerender(<Menu {...props} session={sessionFor(CELLS).session} />);
    expect(screen.queryByRole("menu")).not.toBeInTheDocument();
  });
});

describe("what opens something else", () => {
  it.each([
    ["Save video", "onVideo"],
    ["Keys", "onKeys"],
    ["Use the previous viewer", "onUsePrevious"],
  ] as const)("waits until the menu has given the focus back: %s", async (name, action) => {
    const { props } = show(SCAN);
    open();
    choose(name);
    const done = vi.mocked(props[action] as () => void);
    await waitFor(() => expect(done).toHaveBeenCalledOnce());
    const [closed] = vi.mocked(props.onClosed).mock.invocationCallOrder;
    expect(closed).toBeLessThan(done.mock.invocationCallOrder[0]);
  });
});

it("calls the other viewer by its name, if it has one", () => {
  show(FILM, { previousName: "the player" });
  open();
  expect(screen.getByRole("menuitem", { name: "Use the player" })).toBeInTheDocument();
});

describe("copying", () => {
  it("begins within the click, and writes the place with the value that is there", async () => {
    const { engine } = show(SCAN);
    open();
    choose("Copy position and value");
    expect(write).toHaveBeenCalledOnce();
    const [ahead, copied] = engine.probes;
    expect(copied.index).toEqual(ahead.index);
    await act(async () => copied.answer([{ code: "37", physical: 37 }]));
    const [[item]] = write.mock.calls[0];
    const text = await (await item.parts["text/plain"]).text();
    expect(text).toBe("x 199, y 191, z 20 (from 0) · R 99.5  A 95.5  S 100.0 mm · 37 HU");
    expect(showActionToast).toHaveBeenCalledExactlyOnceWith("Position copied");
  });

  it("says which value could not be read, and keeps the others", async () => {
    const { engine } = show(CELLS);
    open();
    choose("Copy position and value");
    const [dapi, gfp, third] = engine.probes.slice(3);
    await act(async () => {
      dapi.fail(new Error("damaged"));
      gfp.answer([{ code: "412", physical: 412 }]);
      third.answer([{ code: "7", physical: 7 }]);
    });
    const [[item]] = write.mock.calls[0];
    const text = await (await item.parts["text/plain"]).text();
    expect(text).toMatch(/ · DAPI \(c 0\) not loaded · GFP \(c 1\) 412 · Channel 3 \(c 2\) 7$/);
  });

  it("does not wait for ever for a value that nobody can be asked for", async () => {
    vi.useFakeTimers();
    write.mockImplementation(async ([item]) => void (await item.parts["text/plain"]));
    const { engine } = show(SCAN);
    const areEnded = () => engine.probes.map(({ signal }) => signal?.aborted);
    open();
    expect(areEnded()).toEqual([false]);
    choose("Copy position and value");
    expect(areEnded()).toEqual([true, false]);
    await act(() => vi.advanceTimersByTimeAsync(9999));
    expect(showErrorToast).not.toHaveBeenCalled();
    await act(() => vi.advanceTimersByTimeAsync(1));
    expect(showErrorToast).toHaveBeenCalledOnce();
    expect(areEnded()).toEqual([true, true]);
  });

  it("reads nothing ahead any longer than the menu is open", () => {
    const { engine } = show(SCAN);
    open();
    fireEvent.keyDown(screen.getByRole("menu"), { key: "Escape" });
    expect(screen.queryByRole("menu")).not.toBeInTheDocument();
    expect(engine.probes.map(({ signal }) => signal?.aborted)).toEqual([true]);
  });

  it("writes no position if another file was opened before its value was there", async () => {
    write.mockImplementation(async ([item]) => void (await item.parts["text/plain"]));
    const { session } = show(SCAN);
    open();
    choose("Copy position and value");
    await act(async () => session.close());
    expect(showActionToast).not.toHaveBeenCalled();
    expect(showErrorToast).not.toHaveBeenCalled();
  });

  it("begins within the click with a picture that still has to become exact", async () => {
    vi.mocked(pictureOf).mockReturnValue(new Promise(() => {}));
    const { session } = show(SCAN);
    open();
    choose("Copy picture");
    expect(write).toHaveBeenCalledOnce();
    expect(pictureOf).toHaveBeenCalledExactlyOnceWith(session, tile().parentElement, "1");
  });

  it.each([
    ["Copy position and value", "Couldn’t copy the position. Try again."],
    ["Copy picture", "Couldn’t copy the picture. Try again."],
  ])("says so when it has not worked: %s", async (name, words) => {
    write.mockRejectedValue(new DOMException("no", "NotAllowedError"));
    show(SCAN);
    open();
    choose(name);
    await waitFor(() => expect(showErrorToast).toHaveBeenCalledExactlyOnceWith(words));
    expect(showActionToast).not.toHaveBeenCalled();
  });
});

it.each(["Copy picture", "Save picture"])(
  "says nothing if another file was opened before the picture was complete: %s",
  async (name) => {
    let refuse: (error: Error) => void = () => {};
    const picture = new Promise<StagePicture>((_resolve, reject) => (refuse = reject));
    vi.mocked(pictureOf).mockReturnValue(picture);
    write.mockImplementation(async ([item]) => void (await item.parts["image/png"]));
    const { session } = show(SCAN);
    open();
    choose(name);
    session.close();
    await act(async () => refuse(new Error("the file is closed")));
    expect(showErrorToast).not.toHaveBeenCalled();
  },
);

it("says that a picture was copied, because nobody sees a clipboard", async () => {
  show(SCAN);
  open();
  choose("Copy picture");
  await waitFor(() =>
    expect(showActionToast).toHaveBeenCalledExactlyOnceWith("Picture copied"),
  );
});

describe("a picture that did not get complete in time", () => {
  const isSaid = (words: string) =>
    waitFor(() => expect(showActionToast).toHaveBeenCalledExactlyOnceWith(words));

  it("is saved, and that is said", async () => {
    vi.mocked(pictureOf).mockResolvedValue({ blob: PNG, name: "axial-21", isUnfinished: true });
    show(SCAN);
    open();
    choose("Save picture");
    await isSaid("Saved before the picture was complete. Parts of it may be blurred.");
    expect(downloadBlob).toHaveBeenCalledOnce();
  });

  it("is copied, and that is said", async () => {
    vi.mocked(pictureOf).mockResolvedValue({ blob: PNG, name: "axial-21", isUnfinished: true });
    show(SCAN);
    open();
    choose("Copy picture");
    await isSaid("Copied before the picture was complete. Parts of it may be blurred.");
    await expect(write.mock.calls[0][0][0].parts["image/png"]).resolves.toBe(PNG);
  });

  it("needs no words if it could not be copied at all", async () => {
    vi.mocked(pictureOf).mockResolvedValue({ blob: PNG, name: "axial-21", isUnfinished: true });
    write.mockRejectedValue(new DOMException("no", "NotAllowedError"));
    show(SCAN);
    open();
    choose("Copy picture");
    await waitFor(() => expect(showErrorToast).toHaveBeenCalledOnce());
    expect(showActionToast).not.toHaveBeenCalled();
  });
});

describe("saving", () => {
  it("gives the picture the name of the file, and what it shows of it", async () => {
    const { session } = show(SCAN);
    open();
    choose("Save picture");
    expect(pictureOf).toHaveBeenCalledExactlyOnceWith(session, tile().parentElement, "1");
    await waitFor(() =>
      expect(downloadBlob).toHaveBeenCalledExactlyOnceWith(PNG, "scan-axial-21.png"),
    );
    expect(showActionToast).not.toHaveBeenCalled();
  });

  it("says so when it has not worked", async () => {
    vi.mocked(pictureOf).mockRejectedValue(new Error("no canvas"));
    show(SCAN);
    open();
    choose("Save picture");
    const words = "Couldn’t save the picture. Try again.";
    await waitFor(() => expect(showErrorToast).toHaveBeenCalledExactlyOnceWith(words));
    expect(downloadBlob).not.toHaveBeenCalled();
  });

  it("takes the original under its own name", () => {
    show(SCAN);
    open();
    choose("Download original");
    expect(downloadFromUrl).toHaveBeenCalledExactlyOnceWith("/files/scan/download", "scan.nii.gz");
  });
});

it("from the button in the toolbar takes the picture of the stage, too", () => {
  const { session } = sessionFor(SCAN);
  const offered = {
    name: "scan.nii.gz",
    downloadUrl: null,
    isFolder: false,
    fullscreen: { isOn: false, toggle: vi.fn(), leave: vi.fn() },
    onVideo: null,
    onKeys: vi.fn(),
    onUsePrevious: null,
    onClosed: vi.fn(),
  };
  const screenOf = (
    <>
      <MenuButton {...offered} />
      <div className="lens-stage" data-testid="stage" />
    </>
  );
  renderInLens(screenOf, session, { picture: "1" });
  fireEvent.pointerDown(screen.getByRole("button", { name: "More actions" }), { button: 0 });
  choose("Save picture");
  expect(pictureOf).toHaveBeenCalledExactlyOnceWith(session, screen.getByTestId("stage"), "1");
});
