import { act, fireEvent, render, screen } from "@testing-library/react";
import { useState } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { CHROME_IDLE_THRESHOLD_MS } from "@/components/viewer/chromeVisibility";
import { useFading, useFullscreen, useIsPhone } from "./fullscreen";

/** An app with a viewer in it. */
function App() {
  const [viewer, setViewer] = useState<HTMLElement | null>(null);
  const [panes, setPanes] = useState<HTMLElement | null>(null);
  const fullscreen = useFullscreen(viewer);
  useFading(viewer, panes, fullscreen.isOn);
  return (
    <div>
      <nav>
        <button>Chats</button>
      </nav>
      <div aria-live="polite">
        <button>Undo</button>
      </div>
      <main>
        <button>Next file</button>
        <section ref={setViewer} aria-label="Image viewer">
          <button onClick={fullscreen.toggle}>
            {fullscreen.isOn ? "Exit full screen" : "Full screen"}
          </button>
          <span>{useIsPhone() ? "On a phone" : "With room"}</span>
          <div ref={setPanes} role="tabpanel" />
        </section>
      </main>
    </div>
  );
}

const page = document.documentElement;
/** The size of the window, and whether a mouse is there. */
let present = { width: 1440, height: 900, hover: true };
const listeners = new Set<() => void>();
const matches = (query: string): boolean =>
  query.split(",").some((part) => {
    const [, side, limit] = /\(max-(width|height): (\d+)px\)/.exec(part) ?? [];
    if (!side) return part.includes("hover: hover") && present.hover;
    return present[side as "width" | "height"] <= Number(limit);
  });
const changeTo = (change: Partial<typeof present>) => {
  present = { ...present, ...change };
  act(() => listeners.forEach((listener) => listener()));
};

const button = (name: string) => screen.getByRole("button", { name });
const enter = () => fireEvent.click(button("Full screen"));
const leave = () => fireEvent.click(button("Exit full screen"));
const isOn = () => screen.queryByRole("button", { name: "Exit full screen" }) !== null;
/** Whether the Tab key gets to something: neither it nor what it is in is switched off. */
const isReachable = (part: HTMLElement | null): boolean =>
  part === null || (!part.inert && isReachable(part.parentElement));

const NAMES = {
  ask: "requestFullscreen",
  end: "exitFullscreen",
  has: "fullscreenElement",
  change: "fullscreenchange",
};
const OLD_NAMES = {
  ask: "webkitRequestFullscreen",
  end: "webkitExitFullscreen",
  has: "webkitFullscreenElement",
  change: "webkitfullscreenchange",
};

/** The screen of a browser that gives it away. */
const giveScreen = (names = NAMES) => {
  let owner: Element | null = null;
  const set = (next: Element | null) => {
    owner = next;
    document.dispatchEvent(new Event(names.change));
  };
  const ask = vi.fn(async () => set(page));
  const end = vi.fn(async () => set(null));
  Object.defineProperty(page, names.ask, { configurable: true, value: ask });
  Object.defineProperty(document, names.end, { configurable: true, value: end });
  Object.defineProperty(document, names.has, { configurable: true, get: () => owner });
  return { ask, end, set, isTaken: () => owner !== null };
};
const settled = () => act(async () => {});

beforeEach(() => {
  present = { width: 1440, height: 900, hover: true };
  vi.stubGlobal("matchMedia", (query: string) => ({
    matches: matches(query),
    addEventListener: (_type: string, listener: () => void) => listeners.add(listener),
    removeEventListener: (_type: string, listener: () => void) => listeners.delete(listener),
  }));
});
afterEach(() => {
  for (const name of [...Object.values(NAMES), ...Object.values(OLD_NAMES)]) {
    Reflect.deleteProperty(document, name);
    Reflect.deleteProperty(page, name);
  }
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe("in full screen the viewer covers the app", () => {
  it("and the Tab key does not lead behind it, except to the messages, which are heard", () => {
    render(<App />);
    enter();
    expect(isReachable(button("Chats"))).toBe(false);
    expect(isReachable(button("Next file"))).toBe(false);
    expect(isReachable(button("Undo"))).toBe(true);
    expect(isReachable(button("Exit full screen"))).toBe(true);
    expect(page.style.overflow).toBe("hidden");
  });

  it("and leaves it as it was", () => {
    page.style.overflow = "clip";
    render(<App />);
    button("Next file").inert = true;
    enter();
    leave();
    expect(isReachable(button("Chats"))).toBe(true);
    expect(isReachable(button("Next file"))).toBe(false);
    expect(page.style.overflow).toBe("clip");
    page.style.overflow = "";
  });

  it("also if the viewer goes away meanwhile", () => {
    const container = document.body.appendChild(document.createElement("main"));
    const { unmount } = render(<App />, { container });
    const before = document.body.appendChild(document.createElement("aside"));
    enter();
    unmount();
    expect(before.inert).toBeFalsy();
    expect(page.style.overflow).toBe("");
    document.body.replaceChildren();
  });
});

describe("the browser gives the whole screen", () => {
  it("if it can, and gets it back", async () => {
    const browser = giveScreen();
    render(<App />);
    enter();
    expect(browser.ask).toHaveBeenCalledOnce();
    await settled();
    leave();
    await settled();
    expect(browser.isTaken()).toBe(false);
    expect(isOn()).toBe(false);
  });

  it("or refuses: then the viewer only covers the page", async () => {
    const browser = giveScreen();
    browser.ask.mockRejectedValue(new TypeError("no"));
    render(<App />);
    enter();
    await settled();
    expect(isOn()).toBe(true);
    leave();
    expect(isOn()).toBe(false);
    expect(browser.end).not.toHaveBeenCalled();
  });

  it("until it ends that by itself, as with Esc", async () => {
    const browser = giveScreen();
    render(<App />);
    enter();
    await settled();
    expect(isOn()).toBe(true);
    act(() => browser.set(null));
    expect(isOn()).toBe(false);
  });

  it("and gets back one that comes too late", async () => {
    const browser = giveScreen();
    let give = () => {};
    browser.ask.mockReturnValue(
      new Promise<void>((resolve) => {
        give = () => {
          browser.set(page);
          resolve();
        };
      }),
    );
    render(<App />);
    enter();
    leave();
    await act(async () => give());
    expect(browser.isTaken()).toBe(false);
    expect(isOn()).toBe(false);
  });

  it("under other names in older Safaris", async () => {
    const browser = giveScreen(OLD_NAMES);
    render(<App />);
    enter();
    await settled();
    expect(browser.isTaken()).toBe(true);
    leave();
    await settled();
    expect(browser.isTaken()).toBe(false);
  });
});

it("has no room for more than the picture on a phone, however it is held", () => {
  render(<App />);
  expect(screen.getByText("With room")).toBeInTheDocument();
  changeTo({ width: 390, height: 844 });
  expect(screen.getByText("On a phone")).toBeInTheDocument();
  changeTo({ width: 844, height: 390 });
  expect(screen.getByText("On a phone")).toBeInTheDocument();
  changeTo({ width: 1024, height: 768 });
  expect(screen.getByText("With room")).toBeInTheDocument();
});

describe("what lies on the picture", () => {
  const isFaded = () => screen.getByRole("tabpanel").dataset.chromeFaded === "true";
  const rest = () => vi.advanceTimersByTime(CHROME_IDLE_THRESHOLD_MS);
  const move = (pointerType: string) =>
    fireEvent.pointerMove(screen.getByRole("region", { name: "Image viewer" }), { pointerType });

  beforeEach(() => void vi.useFakeTimers());

  it("fades in full screen while the mouse rests, until it moves or a key is pressed", () => {
    render(<App />);
    move("mouse");
    rest();
    expect(isFaded()).toBe(false);
    enter();
    rest();
    expect(isFaded()).toBe(true);
    move("mouse");
    expect(isFaded()).toBe(false);
    rest();
    expect(isFaded()).toBe(true);
    fireEvent.keyDown(button("Exit full screen"), { key: "ArrowUp" });
    expect(isFaded()).toBe(false);
    rest();
    leave();
    expect(isFaded()).toBe(false);
  });

  it("stays under a finger, which would have nothing to bring it back", () => {
    present.hover = false;
    render(<App />);
    enter();
    rest();
    expect(isFaded()).toBe(false);
    move("touch");
    rest();
    expect(isFaded()).toBe(false);
    fireEvent.keyDown(button("Exit full screen"), { key: "ArrowUp" });
    rest();
    expect(isFaded()).toBe(false);
  });
});
