import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { LensDataError } from "../engine/client";
import type { Otsu } from "../engine/protocol";
import { leaveMask, openSaved, savedValue, setThreshold, thresholdOf } from "../model/mask";
import type { MaskMessage, SavedMask } from "../model/savedMasks";
import { findWindow, followWindow, setLook, setWindow } from "../model/state";
import { savedMask, SCAN, sessionFor, SHA, type FileLike } from "../testing";
import type { MaskStore } from "./masks";
import type { LensSession } from "./session";

const STACK: FileLike = { ...SCAN, times: 4 };
const found = (code: number, change: Partial<Otsu> = {}): Otsu => ({
  code,
  samples: 1000,
  planes: [0, 20, 39],
  isExact: false,
  isUsual: true,
  ...change,
});

const settled = () => vi.advanceTimersByTimeAsync(0);
const lookOf = (session: LensSession) => session.state.get().channels[0];
const threshold = (session: LensSession) => thresholdOf(session.file, session.state.get(), 0);
const saved = (session: LensSession) => savedValue(session.file, session.state.get(), 0);

/** A server that keeps what it is sent. */
const storeWith = (change: Partial<MaskStore> = {}) => {
  const sent: MaskMessage[] = [];
  const store: MaskStore = {
    source: { sha256: SHA, image: undefined },
    maySave: true,
    save: async (message) => void sent.push(message),
    load: async () => [],
    ...change,
  };
  return { store, sent };
};
const open = (change: Partial<MaskStore> = {}, entries: SavedMask[] = []) => {
  const { store, sent } = storeWith(change);
  const all = sessionFor(STACK, {}, undefined, { masks: store });
  all.session.apply(setWindow(0, { low: 0, high: 1000 }));
  all.session.apply(openSaved(entries));
  return { ...all, sent };
};

beforeEach(() => {
  vi.useFakeTimers();
});
afterEach(() => {
  vi.useRealTimers();
});

describe("a mask", () => {
  it("begins with Otsu's threshold of the time point. Until then the picture stays", async () => {
    const { session, engine } = open();
    session.apply((state) => ({ ...state, time: 2 }));
    void session.masks.show(0);
    expect(engine.otsus).toMatchObject([{ time: 2, channel: 0 }]);
    expect([session.masks.search.get()?.channel, lookOf(session).isMask]).toEqual([0, false]);
    engine.otsus[0].answer(found(310));
    await settled();
    expect(lookOf(session)).toMatchObject({ isMask: true, threshold: 310 });
    expect(session.masks.search.get()).toBeNull();
  });

  it("comes back with the threshold that it had, without another question", async () => {
    const { session, engine } = open();
    session.apply(setThreshold(0, 500));
    session.apply(leaveMask(0));
    await session.masks.show(0);
    expect([lookOf(session).isMask, threshold(session), engine.otsus]).toEqual([true, 500, []]);
  });

  it("begins with the saved threshold where the look of another file had none", async () => {
    const { session, engine } = open({}, [savedMask(1310)]);
    session.apply(setLook(0, { isMask: false, threshold: null }));
    await session.masks.show(0);
    expect(lookOf(session)).toMatchObject({ isMask: true, threshold: "saved" });
    expect(engine.otsus).toEqual([]);
  });

  it("does not come after somebody has chosen something else", async () => {
    const { session, engine } = open();
    void session.masks.show(0);
    session.apply(setWindow(0, { low: 5, high: 6 }));
    expect(session.masks.search.get()).toBeNull();
    engine.otsus[0].answer(found(310));
    await settled();
    expect(lookOf(session)).toMatchObject({ isMask: false, threshold: null });
  });

  it("comes also if the viewer finds or widens the window of the channel meanwhile", async () => {
    const { session, engine } = sessionFor(STACK);
    void session.masks.show(0);
    session.apply(findWindow(0, { low: 0, high: 900 }, true));
    session.apply(findWindow(0, { low: 0, high: 1000 }));
    session.apply(followWindow(0, { low: 0, high: 2000 }));
    expect(session.masks.search.get()?.channel).toBe(0);
    engine.otsus[0].answer(found(310));
    await settled();
    expect(lookOf(session)).toMatchObject({ isMask: true, threshold: 310 });
  });

  it("does not come after somebody has replaced a window that was there for now", async () => {
    const { session } = sessionFor(STACK);
    session.apply(findWindow(0, { low: 0, high: 900 }, true));
    void session.masks.show(0);
    session.apply(setWindow(0, { low: 5, high: 6 }));
    expect(session.masks.search.get()).toBeNull();
  });

  it("begins in the middle of the window where Otsu's threshold cannot be found", async () => {
    const none = open();
    void none.session.masks.show(0);
    none.engine.otsus[0].answer(null);
    await settled();
    expect([threshold(none.session), none.session.masks.otsuOf(0, 0)]).toEqual([500, null]);
    const broken = open();
    void broken.session.masks.show(0);
    broken.engine.otsus[0].fail(new LensDataError("damaged", ""));
    await settled();
    // It may be found another time.
    expect(threshold(broken.session)).toBe(500);
    expect(broken.session.masks.otsuOf(0, 0)).toBeUndefined();
  });

  it("says that it takes long after two seconds", async () => {
    const { session, engine } = open();
    void session.masks.show(0);
    await vi.advanceTimersByTimeAsync(1999);
    expect(session.masks.search.get()?.isLong).toBe(false);
    await vi.advanceTimersByTimeAsync(1);
    expect(session.masks.search.get()?.isLong).toBe(true);
    engine.otsus[0].answer(found(310));
    await settled();
    expect(threshold(session)).toBe(310);
  });
});

describe("a threshold is saved", () => {
  it("with how Otsu's was found, and is the one of the file from then on", async () => {
    const { session, engine, sent } = open();
    void session.masks.show(0);
    engine.otsus[0].answer(found(310, { isUsual: false }));
    await settled();
    session.apply(setThreshold(0, 400));
    expect(await session.masks.save(0)).toBe(true);
    expect(sent).toMatchObject([
      {
        version: 1,
        source_sha256: SHA,
        selections: {
          "c0:t0": {
            render_mode: "mask",
            threshold_method: "manual",
            threshold_value: 400,
            expected_revision: 0,
            threshold_provenance: { value: 310, sampling_algorithm: "lens-otsu-256-v1" },
          },
        },
      },
    ]);
    expect(saved(session)).toEqual({ value: 400, isInUse: true });
    expect(lookOf(session).threshold).toBe("saved");
  });

  it("asks for Otsu's threshold first if nobody has at this time point", async () => {
    const { session, engine, sent } = open();
    session.apply(setThreshold(0, 400));
    const done = session.masks.save(0);
    await settled();
    expect(session.masks.saving.get()).toEqual({ channel: 0, kind: "saving" });
    engine.otsus[0].answer(found(310));
    expect(await done).toBe(true);
    expect(sent).toHaveLength(1);
  });

  it("and what somebody has set meanwhile stays, unsaved", async () => {
    let finish = () => {};
    const save = () => new Promise<void>((resolve) => (finish = resolve));
    const { session } = open({ save }, [savedMask(200)]);
    session.apply(setThreshold(0, 400));
    const done = session.masks.save(0);
    await settled();
    session.apply(setThreshold(0, 450));
    finish();
    await done;
    expect([threshold(session), saved(session)]).toEqual([450, { value: 400, isInUse: false }]);
  });

  it("only once at a time, and only by whoever may", async () => {
    const save = vi.fn(() => new Promise<void>(() => {}));
    const { session } = open({ save }, [savedMask(200)]);
    void session.masks.save(0);
    await settled();
    expect(await session.masks.save(0)).toBe(false);
    expect(await session.masks.remove(0)).toBe(false);
    expect(save).toHaveBeenCalledTimes(1);
    const reader = open({ save, maySave: false }, [savedMask(200)]);
    expect(await reader.session.masks.save(0)).toBe(false);
    expect(save).toHaveBeenCalledTimes(1);
  });
});

describe("a saved threshold", () => {
  it("is taken away at all time points, and the mask stays as it is", async () => {
    const { session, sent } = open({}, [savedMask(200), savedMask(300, { t: 3, revision: 5 })]);
    expect(threshold(session)).toBe(200);
    expect(await session.masks.remove(0)).toBe(true);
    const entries = Object.entries(sent[0].selections);
    expect(entries.map(([key, one]) => [key, one.render_mode, one.expected_revision])).toEqual([
      ["c0:t0", "auto", 1],
      ["c0:t3", "auto", 5],
    ]);
    expect(saved(session)).toBeNull();
    expect(lookOf(session)).toMatchObject({ isMask: true, threshold: 200 });
    // And saved again it counts on.
    expect(await session.masks.save(0)).toBe(true);
    expect(sent[1].selections["c0:t0"].expected_revision).toBe(2);
  });

  it("that somebody else has saved meanwhile is not lost, and neither is one's own", async () => {
    const conflict = Object.assign(new Error("conflict"), { status: 409 });
    const save = vi.fn().mockRejectedValueOnce(conflict).mockResolvedValueOnce(undefined);
    const load = async () => [savedMask(250, { revision: 2 })];
    const { session } = open({ save, load }, [savedMask(200)]);
    session.apply(setThreshold(0, 400));
    expect(await session.masks.save(0)).toBe(false);
    expect(session.masks.saving.get()).toEqual({ channel: 0, kind: "overtaken" });
    expect([threshold(session), saved(session)]).toEqual([400, { value: 250, isInUse: false }]);
    // Pressed once more, it replaces the other one.
    expect(await session.masks.save(0)).toBe(true);
    expect(save.mock.calls[1][0].selections["c0:t0"].expected_revision).toBe(2);
    expect(session.masks.saving.get()).toBeNull();
    expect(saved(session)).toEqual({ value: 400, isInUse: true });
  });

  it("is saved even if the answer got lost on its way", async () => {
    const save = vi.fn().mockRejectedValue(new TypeError("Failed to fetch"));
    const load = async () => [savedMask(400, { revision: 2 })];
    const { session } = open({ save, load }, [savedMask(200)]);
    session.apply(setThreshold(0, 400));
    expect(await session.masks.save(0)).toBe(true);
    expect(session.masks.saving.get()).toBeNull();
    expect(saved(session)).toEqual({ value: 400, isInUse: true });
  });

  it("stays unsaved if the server cannot be reached, until somebody tries again", async () => {
    const save = vi.fn().mockRejectedValue(Object.assign(new Error("no"), { status: 503 }));
    const load = vi.fn().mockRejectedValue(new LensDataError("server", ""));
    const { session } = open({ save, load }, [savedMask(200)]);
    session.apply(setThreshold(0, 400));
    expect(await session.masks.save(0)).toBe(false);
    expect(session.masks.saving.get()).toEqual({ channel: 0, kind: "failed" });
    expect([threshold(session), saved(session)]).toEqual([400, { value: 200, isInUse: false }]);
    // The words go when something else is set.
    session.apply(setLook(0, { gamma: 2 }));
    expect(session.masks.saving.get()?.kind).toBe("failed");
    session.apply(setThreshold(0, 410));
    expect(session.masks.saving.get()).toBeNull();
  });
});
