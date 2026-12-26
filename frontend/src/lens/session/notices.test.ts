import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { Report, ViewportState } from "../engine/protocol";
import { setSlice } from "../model/state";
import { refusedPicture } from "../model/words";
import { CELLS, reportOn, sessionFor } from "../testing";
import type { LensSession } from "./session";

let session: LensSession;
const said = () => session.notices.notice.get()?.text ?? null;
const report = (state: ViewportState, change: Partial<Report> = {}) => {
  const whole = reportOn(session, change);
  session.onReport({
    ...whole,
    viewports: whole.viewports.map((viewport) => ({ ...viewport, state })),
  });
};
const page = { isHidden: false, hasNetwork: true };
const hide = (isHidden: boolean) => {
  page.isHidden = isHidden;
  document.dispatchEvent(new Event("visibilitychange"));
};

beforeEach(() => {
  vi.useFakeTimers();
  Object.assign(page, { isHidden: false, hasNetwork: true });
  vi.spyOn(document, "hidden", "get").mockImplementation(() => page.isHidden);
  vi.spyOn(navigator, "onLine", "get").mockImplementation(() => page.hasNetwork);
  ({ session } = sessionFor(CELLS));
});
afterEach(() => {
  session.close();
  vi.useRealTimers();
  vi.restoreAllMocks();
});

it("while something is played nobody is told that details are loading", () => {
  report("preview");
  session.player.play("time");
  vi.advanceTimersByTime(5000);
  expect(said()).toBeNull();
  session.player.pause();
  vi.advanceTimersByTime(2000);
  expect(said()).toBe("Loading detail");
});

describe("a file that the server still unpacks", () => {
  const part = (failed: number) => {
    const whole = reportOn(session);
    const [first, ...rest] = whole.viewports;
    const channels = first.channels.map((channel) => ({ ...channel, failed }));
    session.onReport({ ...whole, viewports: [{ ...first, channels }, ...rest] });
  };

  it("says at once how far it is, and nothing when it is done", () => {
    report("complete");
    session.notices.setPreparing({ progress: 0.42 });
    expect(session.notices.notice.get()).toEqual({
      text: "Preparing this file · 42%",
      spoken: "Preparing this file",
      action: null,
      isWaiting: true,
    });
    session.notices.setPreparing({ progress: null });
    expect(said()).toBe("Preparing this file");
    session.notices.setPreparing(null);
    expect(said()).toBeNull();
  });

  it("explains why something has not arrived, but not what nobody else can repair", () => {
    session.notices.setPreparing({ progress: 0.5 });
    report("loading");
    vi.advanceTimersByTime(5000);
    expect(said()).toBe("Preparing this file · 50%");
    part(3);
    expect(said()).toBe("Preparing this file · 50%");
    report("complete", { problem: "signed-out" });
    expect(said()).toBe("Your session has ended");
    part(3);
    session.notices.setPreparing(null);
    expect(said()).toBe("Some parts couldn’t be loaded");
  });
});

describe("the stage waits without words", () => {
  it("for two seconds, also if the engine says nothing at all", () => {
    vi.advanceTimersByTime(1999);
    expect(said()).toBeNull();
    vi.advanceTimersByTime(1);
    expect(said()).toBe("Loading");
    report("complete");
    expect(said()).toBeNull();
  });

  it("for two seconds in a row, whatever is reported meanwhile", () => {
    for (let ms = 0; ms < 2000; ms += 100) {
      expect(said()).toBeNull();
      report("loading", { loading: ms });
      session.apply(setSlice(2, ms / 100));
      vi.advanceTimersByTime(100);
    }
    expect(said()).toBe("Loading");
  });

  it("anew each time", () => {
    report("loading");
    vi.advanceTimersByTime(1500);
    report("preview");
    vi.advanceTimersByTime(1500);
    report("loading");
    vi.advanceTimersByTime(1500);
    expect(said()).toBeNull();
    vi.advanceTimersByTime(500);
    expect(said()).toBe("Loading");
  });

  it("for detail as well", () => {
    report("preview");
    vi.advanceTimersByTime(1999);
    expect(said()).toBeNull();
    vi.advanceTimersByTime(1);
    expect(said()).toBe("Loading detail");
  });

  it("while the page is hidden, when nothing is drawn, and two seconds after", () => {
    report("loading");
    vi.advanceTimersByTime(1000);
    hide(true);
    vi.advanceTimersByTime(60_000);
    expect(said()).toBeNull();
    hide(false);
    expect(said()).toBeNull();
    vi.advanceTimersByTime(1999);
    expect(said()).toBeNull();
    vi.advanceTimersByTime(1);
    expect(said()).toBe("Loading");
  });
});

describe("what has happened", () => {
  const WORDS = "Picture “1” couldn’t be opened";
  const tell = () => session.notices.tell(refusedPicture("1", null));

  it("is said for eight seconds, whatever is set meanwhile, and only then what is missing", () => {
    tell();
    report("incomplete", { problem: "signed-out" });
    session.apply(setSlice(2, 3));
    vi.advanceTimersByTime(7999);
    expect(said()).toBe(WORDS);
    vi.advanceTimersByTime(1);
    expect(said()).toBe("Your session has ended");
  });

  it("waits until somebody looks at the page", () => {
    report("complete");
    hide(true);
    tell();
    vi.advanceTimersByTime(60_000);
    hide(false);
    vi.advanceTimersByTime(7999);
    expect(said()).toBe(WORDS);
    vi.advanceTimersByTime(1);
    expect(said()).toBeNull();
  });
});

it("says at once what went wrong", () => {
  report("incomplete", { problem: "signed-out" });
  expect(said()).toBe("Your session has ended");
  report("complete");
  expect(said()).toBeNull();
});

it("tells a missing connection from a server that does not answer, whenever that changes", () => {
  report("incomplete", { problem: "offline" });
  expect(said()).toMatch(/^The server doesn’t answer/);
  page.hasNetwork = false;
  window.dispatchEvent(new Event("offline"));
  expect(said()).toMatch(/^You’re offline/);
  page.hasNetwork = true;
  window.dispatchEvent(new Event("online"));
  expect(said()).toMatch(/^The server doesn’t answer/);
});

it("tells nobody about what is the same", () => {
  const changes = vi.fn();
  report("incomplete", { problem: "offline" });
  session.notices.notice.subscribe(changes);
  report("incomplete", { problem: "offline", loading: 3 });
  expect(changes).not.toHaveBeenCalled();
});

it("is silent once the file was left", () => {
  session.notices.tell(refusedPicture("1", null));
  report("loading", { problem: "signed-out" });
  expect(said()).not.toBeNull();
  session.close();
  expect(said()).toBeNull();
  vi.advanceTimersByTime(5000);
  hide(true);
  hide(false);
  vi.advanceTimersByTime(5000);
  expect(said()).toBeNull();
  expect(vi.getTimerCount()).toBe(0);
});
