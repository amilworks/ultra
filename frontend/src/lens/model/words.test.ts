import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import type { ChannelReport, Report, Vec2, Vec3, ViewportReport } from "../engine/protocol";
import {
  CELLS,
  COLOR_STACK,
  fileLike,
  ORGANS,
  PHOTO,
  reportOn,
  SCAN,
  sessionFor,
  type FileLike,
} from "../testing";
import { firstState } from "./first";
import type { LensState, Threshold } from "./state";
import {
  ACTIONS,
  isMissing,
  noteText,
  noticeAbout,
  preparingText,
  refusedPicture,
} from "./words";

/** What is different from a picture that is complete and exact. */
interface Difference extends Partial<Report> {
  state?: ViewportReport["state"];
  detail?: Partial<ViewportReport["detail"]>;
  channel?: Partial<ChannelReport>;
  /** For so long there has been nothing to show, or only something coarser. */
  waited?: number;
  hasNetwork?: boolean;
  /** What is different in the first tile only, which is a slice, and there in the last channel. */
  first?: Pick<Difference, "state" | "channel" | "detail">;
  /** The same for the last tile. */
  last?: Difference["first"];
  /** What has been set since then. */
  next?: Partial<LensState>;
}

const isLast = (index: number, count: number) => index === count - 1;

/** The words, and those of the button behind them. */
const saidOf = (like: FileLike, set: Partial<LensState>, different: Difference): string | null => {
  const { state, detail, channel, first, last, waited = 0, hasNetwork = true, next, ...change } =
    different;
  const { session, file } = sessionFor(like, set);
  session.close();
  const report = reportOn(session, change);
  report.viewports.forEach((viewport, tile, { length }) => {
    const own = (tile === 0 && first) || (isLast(tile, length) && last) || {};
    Object.assign(viewport.detail, detail, own.detail);
    viewport.state = own.state ?? state ?? viewport.state;
    viewport.channels.forEach((part, line, { length: count }) =>
      Object.assign(part, channel, isLast(line, count) && own.channel),
    );
  });
  const times = { emptyMs: waited, coarseMs: waited, hasNetwork, preparing: null };
  const notice = noticeAbout(file, { ...session.state.get(), ...next }, report, times);
  return notice && [notice.text, ...(notice.action ? [ACTIONS[notice.action]] : [])].join(" · ");
};
const said = (different: Difference) => saidOf(CELLS, {}, different);
/** One tile with one channel. */
const saidOfOne = (different: Difference) => saidOf(SCAN, {}, different);

/** A picture of averages. */
const COARSE: Difference = { detail: { level: 1, factor: [2, 2, 2], reduction: "mean" } };

describe("what is missing is said in these words", () => {
  it.each<[string, Difference]>([
    ["This view is out of date · Open again", { problem: "changed" }],
    ["Your session has ended · Sign in again", { problem: "signed-out" }],
    ["You no longer have access to this file", { problem: "not-allowed" }],
    [
      "You’re offline. Parts that were loaded stay visible",
      { problem: "offline", hasNetwork: false },
    ],
    ["The server doesn’t answer. Parts that were loaded stay visible", { problem: "offline" }],
    ["Some parts couldn’t be loaded · Try again", { problem: "server", channel: { failed: 1 } }],
    ["Some parts of this file are damaged", { problem: "damaged", channel: { failed: 1 } }],
    ["Loading", { state: "loading", waited: 2000 }],
    ["Loading detail", { state: "preview", waited: 2000 }],
    ["Only the middle is shown. The rest doesn’t fit into memory", { channel: { leftOut: 3 } }],
    ["Shown at 1/4 detail", { detail: { level: 2, limited: true, factor: [4, 4, 1] } }],
    ["Shown at less than full detail", { detail: { limited: true } }],
    [
      "Shown at 1/4 detail while it plays",
      { detail: { level: 2, limited: true, keepsPace: true, factor: [4, 4, 4] } },
    ],
    ["The file has no data here", { channel: { absent: 4, range: null } }],
    ["The file has no data at this detail", { ...COARSE, channel: { absent: 4, range: null } }],
    ["Flat gray areas have no data", { channel: { gaps: true } }],
    ["Flat gray areas have no data at this detail", { ...COARSE, channel: { gaps: true } }],
    ["Every sample here is 0", { channel: { range: [0, 0] } }],
    ["Everything at this detail is 0", { ...COARSE, channel: { range: [0, 0] } }],
  ])("%s", (words, different) => {
    expect(said(different)).toBe(words);
  });

  it("and nothing is said about a picture that is complete", () => {
    expect(said({})).toBeNull();
  });

  it("also if it is one part only", () => {
    expect(saidOfOne({ channel: { failed: 1 } })).toBe("Some parts couldn’t be loaded · Try again");
    expect(saidOfOne({ channel: { leftOut: 1 } })).toMatch(/^Only the middle is shown/);
    expect(saidOfOne({ channel: { wanted: 1, absent: 1, range: null } })).toBe(
      "The file has no data here",
    );
    expect(saidOfOne({ channel: { range: [-3, -3] } })).toBe("Every sample here is -3");
  });

  it("of samples without a value only in slices, where no channel has one", () => {
    const gaps = { channel: { gaps: true } };
    const words = "Flat gray areas have no data";
    expect(saidOf(CELLS, { view: "slices" }, gaps)).toBe(words);
    expect(saidOf(CELLS, { view: "volume" }, gaps)).toBeNull();
    expect(said({ ...gaps, last: { channel: { gaps: false } } })).toBeNull();
    expect(said({ ...gaps, state: "preview" })).toBeNull();
  });

  it("not of the only value beside samples without one", () => {
    const one: Difference["channel"] = { gaps: true, range: [0, 0] };
    expect(saidOfOne({ channel: one })).toBe("Flat gray areas have no data");
    expect(saidOf(CELLS, { view: "volume" }, { channel: one })).toBeNull();
    expect(said({ channel: one, last: { channel: { gaps: false } } })).toBeNull();
  });

  it("of a file without data where no sample in sight has a value", () => {
    const none = { channel: { gaps: true, range: null } };
    expect(saidOfOne(none)).toBe("The file has no data here");
    expect(saidOf(CELLS, { view: "volume" }, none)).toBe("The file has no data here");
  });

  it("also if it is one tile only", () => {
    const slices = (state: ViewportReport["state"]) =>
      saidOf(CELLS, { view: "slices" }, { last: { state }, waited: 2000 });
    expect([slices("loading"), slices("preview")]).toEqual(["Loading", "Loading detail"]);
  });

  it("with the detail as a round part of the whole", () => {
    const limited = (...factor: [number, number, number]) =>
      said({ detail: { level: 1, limited: true, factor } });
    expect(limited(2, 2, 1)).toBe("Shown at 1/2 detail");
    // 1000 samples in 251 make 3.984.
    expect(limited(3.984, 3.984, 1)).toBe("Shown at 1/4 detail");
  });
});

describe("if something is missing of a part of the channels only, they are named", () => {
  const saidWith = (failed: number[], problem: Report["problem"] = "server", like = CELLS) => {
    const { session, file } = sessionFor(like);
    session.close();
    const report = reportOn(session, { problem });
    for (const part of report.viewports[0].channels) {
      part.failed = Number(failed.includes(part.channel));
    }
    const times = { emptyMs: 0, coarseMs: 0, hasNetwork: true, preparing: null };
    return noticeAbout(file, session.state.get(), report, times)?.text;
  };

  it("one, two of them, or how many", () => {
    expect(saidWith([1])).toBe("Some parts of GFP couldn’t be loaded");
    expect(saidWith([0, 2])).toBe("Some parts of DAPI and Channel 3 couldn’t be loaded");
    expect(saidWith([1], "damaged")).toBe("Some parts of GFP are damaged");
    const five = { ...CELLS, channels: Array.from({ length: 5 }, () => ({ active: true })) };
    const four = saidWith([0, 1, 2, 3], "server", five);
    expect(four).toBe("Some parts of 4 channels couldn’t be loaded");
  });

  it("but not the parts of a color", () => {
    expect(saidWith([1], "damaged", PHOTO)).toBe("Some parts of this file are damaged");
  });
});

describe("a channel is missing", () => {
  const lost = (
    problem: Report["problem"],
    failed: number,
    ranges: (Vec2 | null)[] = [],
    channels = [0, 1, 3],
  ) => {
    const { session } = sessionFor(CELLS, { view: "slices" });
    session.close();
    const report = reportOn(session, { problem, channels });
    report.viewports.forEach((viewport, tile) => {
      Object.assign(viewport.channels[1], { failed, range: ranges[tile] ?? null });
    });
    return [0, 1, 3].filter((channel) => isMissing(report, channel));
  };

  it("if all of it has been given up or waits for a connection, in every tile", () => {
    expect(lost("server", 1)).toEqual([1]);
    expect(lost("damaged", 1)).toEqual([1]);
    expect(lost("offline", 0)).toEqual([1]);
    expect(lost("offline", 0, [[0, 9]])).toEqual([]);
  });

  it("also if too little has arrived before the connection was lost", () => {
    expect(lost("offline", 0, [[0, 9]], [0, 3])).toEqual([1]);
    expect(lost("server", 1, [[0, 9]], [0, 3])).toEqual([]);
  });

  it("but not as long as it is on its way, although the server fails now and then", () => {
    expect(lost(null, 0)).toEqual([]);
    expect(lost("server", 0)).toEqual([]);
    expect(isMissing(null, 1)).toBe(false);
  });
});

describe("one line at a time", () => {
  it("is the first that applies", () => {
    const all: Difference = {
      problem: "changed",
      channel: { failed: 1, leftOut: 1, absent: 4, range: [0, 0] },
      state: "loading",
      waited: 5000,
      detail: { level: 2, limited: true, factor: [4, 4, 4], reduction: "mean" },
    };
    const volume = (different: Difference) => saidOf(CELLS, { view: "volume" }, different);
    const lines: (string | null)[] = [volume(all)];
    const next = (change: Difference) => {
      Object.assign(all, change);
      lines.push(volume(all));
    };
    next({ problem: null });
    next({ channel: { ...all.channel, failed: 0 } });
    next({ state: "preview" });
    next({ state: "complete" });
    next({ channel: { ...all.channel, leftOut: 0 } });
    next({ detail: { ...all.detail, limited: false } });
    next({ detail: { level: 0 } });
    next({ channel: { ...all.channel, absent: 0 } });
    next({ channel: { ...all.channel, range: [0, 5] } });
    expect(lines).toEqual([
      "This view is out of date · Open again",
      "Some parts couldn’t be loaded · Try again",
      "Loading",
      "Loading detail",
      "Only the middle is shown. The rest doesn’t fit into memory",
      "Shown at 1/4 detail",
      "Small spots may be missing · Full detail",
      "The file has no data here",
      "Every sample here is 0",
      null,
    ]);
  });
});

describe("of the small volume beside three slices", () => {
  const beside = (last: Difference["last"], channel?: Difference["channel"]) =>
    saidOf(CELLS, { view: "slices" }, { last, channel });

  it("nothing is said when it is coarser than they are", () => {
    expect(beside({ detail: { level: 2, limited: true, factor: [4, 4, 4] } })).toBeNull();
  });

  it("it is said when parts of it are missing, and what is meant", () => {
    const missing = { leftOut: 3, absent: 0, range: null };
    const cut = { state: "incomplete", channel: missing } as const;
    expect(beside(cut)).toBe(
      "Only the middle of the volume is shown. The rest doesn’t fit into memory",
    );
    // The slices come first.
    expect(beside(cut, { range: [0, 0] })).toBe("Every sample here is 0");
    expect(beside(cut, { absent: 4, range: null })).toBe("The file has no data here");
  });
});

describe("of slices that a phone shows coarser to load less", () => {
  const inSlices = (different: Difference) => saidOf(CELLS, { view: "slices" }, different);
  const half = { level: 1, factor: [2, 2, 1] as Vec3, saving: "on" as const };
  const quarter = { ...half, level: 2, factor: [4, 4, 2] as Vec3 };
  const short = { saving: "off" as const, limited: true };

  it("it is said how coarse they are at most, with a way to all of it", () => {
    const words = "Shown at 1/2 detail to save data · Full detail";
    expect(inSlices({ first: { detail: half } })).toBe(words);
    expect(inSlices({ detail: quarter, first: { detail: half } })).toBe(
      "Shown at 1/4 detail to save data · Full detail",
    );
    // What memory has no room for comes later: nobody can do anything about it.
    expect(inSlices({ detail: { ...quarter, ...short }, first: { detail: half } })).toBe(words);
  });

  it("nothing is said once they are shown in full detail, unless memory is short then", () => {
    expect(inSlices({ detail: { saving: "off" } })).toBeNull();
    const first = { detail: { ...half, ...short } };
    expect(inSlices({ detail: { ...quarter, ...short }, first })).toBe("Shown at 1/4 detail");
  });
});

describe("the stage waits without words", () => {
  it("for two seconds", () => {
    expect(said({ state: "loading", waited: 1999 })).toBeNull();
    expect(said({ state: "preview", waited: 1999 })).toBeNull();
  });

  it("while the engine tries again to load something", () => {
    expect(said({ problem: "server", state: "preview" })).toBeNull();
  });

  it("before the engine has said anything", () => {
    const { session, file } = sessionFor(CELLS);
    session.close();
    const after = (emptyMs: number) =>
      noticeAbout(file, session.state.get(), null, {
        emptyMs, coarseMs: 0, hasNetwork: true, preparing: null,
      });
    expect([after(1999), after(2000)?.text]).toEqual([null, "Loading"]);
  });
});

describe("small spots may be missing", () => {
  const SPOTS = "Small spots may be missing";

  it("where the brightest of averages are shown. In a volume more detail helps", () => {
    expect(saidOf(CELLS, { view: "volume" }, COARSE)).toBe(`${SPOTS} · Full detail`);
    expect(saidOf(CELLS, { thickness: 5 }, COARSE)).toBe(SPOTS);
    expect(saidOf(CELLS, { view: "slices", thickness: 5 }, COARSE)).toBe(SPOTS);
  });

  it("where they are shown in full detail already, as far as there is any", () => {
    const volume = { ...firstState(fileLike(CELLS)).volume, isFullDetail: true };
    expect(saidOf(CELLS, { view: "volume", volume }, COARSE)).toBe(SPOTS);
  });

  it("but not in the small volume beside three slices that miss nothing", () => {
    expect(saidOf(CELLS, { view: "slices" }, COARSE)).toBeNull();
    // Nor in the moment before the volume has the stage to itself.
    expect(saidOf(CELLS, { view: "slices" }, { ...COARSE, next: { view: "volume" } })).toBeNull();
  });

  it("but not where the file has kept the brightest itself, unless the darkest are shown", () => {
    const kept: Difference = { detail: { ...COARSE.detail, reduction: "maximum" } };
    expect(saidOf(CELLS, { view: "volume" }, kept)).toBeNull();
    expect(saidOf(CELLS, { thickness: 5 }, kept)).toBeNull();
    expect(saidOf(CELLS, { thickness: 5, projection: "minimum" }, kept)).toBe(SPOTS);
  });

  it("nor in a single slice, an average, or the finest level", () => {
    expect(said(COARSE)).toBeNull();
    for (const reduction of ["mean", "sample"] as const) {
      const average = { thickness: 5, projection: "mean" } as const;
      expect(saidOf(CELLS, average, { detail: { ...COARSE.detail, reduction } })).toBeNull();
    }
    expect(saidOf(CELLS, { view: "volume" }, {})).toBeNull();
    // Solid, as a patient is shown first.
    expect(saidOf(SCAN, { view: "volume" }, COARSE)).toBeNull();
  });

  it("nor of labels and colour pictures, which have no brightest", () => {
    expect(saidOf(ORGANS, { thickness: 20 }, COARSE)).toBeNull();
    expect(saidOf({ ...PHOTO, size: [64, 64, 64] }, { thickness: 9 }, COARSE)).toBeNull();
  });
});

describe("of a mask it is said", () => {
  /** The first channels as masks. */
  const masked = (like: FileLike, ...thresholds: number[]) => {
    const { channels } = firstState(fileLike(like));
    const looks = channels.map((look, channel) => {
      const threshold = thresholds[channel];
      return threshold === undefined ? look : { ...look, isMask: true, threshold };
    });
    return { channels: looks };
  };
  const IN_VOLUME = { view: "volume" } as const;

  it("that small spots may be missing wherever averages are compared, also in one slice", () => {
    const mask = masked(SCAN, 100);
    expect(saidOf(SCAN, mask, COARSE)).toBe("Small spots may be missing");
    expect(saidOf(SCAN, { ...mask, thickness: 20, projection: "mean" }, COARSE)).toBe(
      "Small spots may be missing",
    );
    expect(saidOf(SCAN, { ...mask, ...IN_VOLUME }, COARSE)).toBe(
      "Small spots may be missing · Full detail",
    );
    expect(saidOf(SCAN, mask, {})).toBeNull();
    // Where the file has kept the largest sample, a spot above the threshold is there.
    const kept: Difference = { detail: { ...COARSE.detail, reduction: "maximum" } };
    expect(saidOf(SCAN, mask, kept)).toBeNull();
  });

  it("that a volume is empty because nothing is above the threshold", () => {
    const seen = (most: number): Difference => ({ channel: { range: [0, most] } });
    const mask = { ...masked(SCAN, 4012), ...IN_VOLUME };
    expect(saidOf(SCAN, mask, seen(3900))).toBe("Nothing here is above 3900. Lower “Threshold”");
    expect(saidOf(SCAN, mask, seen(4012))).toBe("Nothing here is above 4012. Lower “Threshold”");
    expect(saidOf(SCAN, mask, seen(4013))).toBeNull();
    // There is no one number for several of them.
    const three = { ...masked(CELLS, 500, 600, 700), ...IN_VOLUME };
    expect(saidOf(CELLS, three, seen(400))).toBe(
      "Nothing here is above its threshold. Lower “Threshold”",
    );
    expect(saidOf(CELLS, three, seen(501))).toBeNull();
  });
});

describe("nothing in a volume reaches its threshold", () => {
  const WHOLE = { low: 0, high: 65_535 };
  /** Samples that use a small part of what 16 bits hold. */
  const DIM: FileLike = { size: [64, 64, 64], channels: [{ window: WHOLE }] };
  const seen = (range: Vec2): Difference => ({ channel: { range } });
  const saidOfVolume = (
    like: FileLike,
    volume: Partial<LensState["volume"]>,
    different: Difference,
    set: Partial<LensState> = {},
  ) => {
    const { volume: first } = firstState(fileLike(like));
    return saidOf(like, { ...set, view: "volume", volume: { ...first, ...volume } }, different);
  };
  const surface = { mode: "surface" } as const;
  const LOWER = "Nothing here is above 4012. Lower “Surface at”";

  it("so it is empty, and what would help is said", () => {
    expect(saidOfVolume(DIM, surface, seen([0, 4012]))).toBe(LOWER);
    expect(saidOfVolume(DIM, surface, seen([0, 40_120]))).toBeNull();
  });

  it("up to the difference at which the engine draws a surface", () => {
    const at = (value: number) =>
      saidOfVolume(DIM, { ...surface, surface: { channel: 0, value } }, seen([0, 4012]));
    // 0.0019 of the window are 124.5.
    expect([at(4012), at(4136)]).toEqual([null, null]);
    expect(at(4137)).toBe(LOWER);
  });

  it("in parts of the brightness where several channels are shown, and in a negative", () => {
    // 90 of 1900, 140 of 850, and 190 of 400, which is 47.5%.
    const several = "Nothing here is brighter than 48%. Lower “Surface at”";
    expect(saidOfVolume(CELLS, surface, seen([0, 190]))).toBe(several);
    const [look] = firstState(fileLike(DIM)).channels;
    const channels = [{ ...look, window: { low: 0, high: 1000 }, invert: true }];
    // To a computer 0.28 times 100 is a little more than 28.
    const negative = saidOfVolume(DIM, surface, seen([720, 990]), { channels });
    expect(negative).toBe("Nothing here is brighter than 28%. Lower “Surface at”");
    expect(saidOfVolume(DIM, surface, seen([10, 990]), { channels })).toBeNull();
  });

  it("which more detail might, where averages are shown", () => {
    const coarse: Difference = { ...seen([0, 1500]), detail: { level: 2, reduction: "mean" } };
    expect(saidOfVolume(DIM, surface, coarse)).toBe(
      "Nothing at this detail is above 1500. Lower “Surface at”",
    );
  });

  it("also if it is what is hidden of something solid, unless a cut shows a slice", () => {
    const channels = Array(3).fill({ window: { low: 0, high: 255 } });
    const dark: FileLike = { ...COLOR_STACK, channels };
    const hidden = { floor: { channel: 0, value: 60 } };
    const words = "Nothing here is above 30. Lower “Hide below”";
    expect(saidOfVolume(dark, hidden, seen([0, 30]))).toBe(words);
    expect(saidOfVolume(dark, {}, seen([0, 30]))).toBeNull();
    // It begins above the threshold, and not at it.
    const above = (value: number, most: number) =>
      saidOfVolume(dark, { floor: { channel: 0, value } }, seen([0, most]));
    expect([above(29, 30), above(30, 30)]).toEqual([null, words]);
    // But what is as bright as the end of the contrast is never hidden.
    expect([above(255, 255), above(300, 900)]).toEqual([null, null]);
    expect(above(255, 254)).toBe("Nothing here is above 254. Lower “Hide below”");
    const [x, y] = firstState(fileLike(dark)).volume.cut;
    const cut = [x, y, [0, 20]] as LensState["volume"]["cut"];
    expect(saidOfVolume(dark, { ...hidden, cut }, seen([0, 30]))).toBeNull();
    // A surface has no such slice.
    expect(saidOfVolume(DIM, { ...surface, cut: [x, y, [0, 20]] }, seen([0, 4012]))).toBe(LOWER);
  });

  it("because the contrast begins above all of it. Then a lower threshold would not help", () => {
    const channels = [{ window: { low: 5000, high: 9000 } }];
    const words = "Nothing here is above 4012. Change the contrast";
    expect(saidOfVolume({ ...DIM, channels }, surface, seen([0, 4012]))).toBe(words);
    // Wherever the threshold is, and also if nothing is to be hidden.
    const thresholds: Threshold[] = [
      { part: 0.1 },
      { part: 0 },
      { channel: 0, value: 5000 },
      { channel: 0, value: 300 },
    ];
    for (const at of thresholds) {
      for (const mode of ["composite", "surface"] as const) {
        const volume = { mode, floor: at, surface: at };
        expect(saidOfVolume({ ...DIM, channels }, volume, seen([0, 4012]))).toBe(words);
      }
    }
  });

  it("is said before the detail, and after what is missing", () => {
    const limited = { level: 2, limited: true, factor: [4, 4, 4] as [number, number, number] };
    const words = (different: Difference) =>
      saidOfVolume(DIM, surface, { ...seen([0, 4012]), ...different });
    expect(words({ detail: limited })).toMatch(/^Nothing at this detail/);
    for (const state of ["preview", "incomplete"] as const) expect(words({ state })).toBeNull();
    expect(words({ channel: { range: [0, 4012], leftOut: 1 } })).toMatch(/^Only the middle/);
    expect(words({ channel: { range: null } })).toBe("The file has no data here");
    expect(words({ channel: { range: [0, 0] } })).toBe("Every sample here is 0");
  });

  it("is not said where nothing is hidden, or not known", () => {
    for (const mode of ["maximum", "mean"] as const) {
      expect(saidOfVolume(DIM, { mode }, seen([0, 4012]))).toBeNull();
    }
    expect(saidOfVolume(ORGANS, surface, seen([0, 9]))).toBeNull();
    expect(saidOfVolume({ ...DIM, channels: [{}] }, surface, seen([0, 4012]))).toBeNull();
  });

  it("nor of the small volume beside three slices", () => {
    const { volume } = firstState(fileLike(DIM));
    const slices = { view: "slices", volume: { ...volume, ...surface } } as const;
    expect(saidOf(DIM, slices, seen([0, 4012]))).toBeNull();
  });
});

describe("there is no data here", () => {
  it("only if nothing else is in sight either", () => {
    // Each part lacks some of its samples, and the others have different values.
    expect(said({ channel: { absent: 4, range: [0, 900] } })).toBeNull();
    expect(said({ channel: { absent: 3, range: [0, 900] } })).toBeNull();
    expect(said({ channel: { wanted: 0, absent: 0, range: null } })).toBeNull();
    const nothing = { absent: 4, range: null };
    expect(said({ channel: nothing, last: { channel: { absent: 0, range: [0, 9] } } })).toBeNull();
  });

  it("nor about a stage without pictures", () => {
    expect(said({ viewports: [] })).toBeNull();
  });

  it("only once everything has arrived", () => {
    for (const state of ["preview", "incomplete"] as const) {
      expect(said({ state, channel: { absent: 4, range: null } })).toBeNull();
      expect(said({ state, channel: { range: [0, 0] } })).toBeNull();
      const one: Difference = { channel: { range: [0, 0] }, first: { state } };
      expect(saidOf(CELLS, { view: "slices" }, one)).toBeNull();
    }
  });
});

describe("every sample here is the same", () => {
  const ONE = { range: [0, 0] as [number, number] };

  it("only if no channel has another one", () => {
    for (const range of [[1, 1], [0, 1], [-1, 0], null] as (ChannelReport["range"])[]) {
      expect(said({ channel: ONE, last: { channel: { range } } })).toBeNull();
    }
  });

  const saidOfAll = (dataType: string, value: number, scale = { slope: 1, intercept: 0 }) => {
    const file: FileLike = { size: [64, 64, 1], dataType, channels: [{ scale }] };
    return saidOf(file, {}, { channel: { range: [value, value] } });
  };

  it("with all digits, because it is said of every one of them", () => {
    expect(saidOfAll("float32", Math.fround(0.1234567))).toBe("Every sample here is 0.1234567");
    expect(saidOfAll("uint16", 27315 * 0.01 - 273.15, { slope: 0.01, intercept: -273.15 })).toBe(
      "Every sample here is 0",
    );
  });

  it("or nearly, where 32 bits cannot tell apart what the file holds in 64", () => {
    expect(saidOfAll("float64", 100_000.5)).toBe("Every sample here is about 100000.5");
    expect(saidOfAll("uint32", 2 ** 24)).toBe("Every sample here is about 16777216");
    expect(saidOfAll("uint32", 0)).toBe("Every sample here is 0");
  });

  it("but not if the engine may have the label under another number", () => {
    const saidOfLabel = (dataType: string, value: number) =>
      saidOf({ ...ORGANS, dataType }, {}, { channel: { range: [value, value] } });
    expect(saidOfLabel("int32", 7)).toBe("Every sample here is 7");
    // This is −1.
    expect(saidOfLabel("int32", 2 ** 32 - 1)).toBeNull();
    // This may be 7 or 2³² + 6.
    expect(saidOfLabel("int64", 7)).toBeNull();
    expect(saidOfLabel("int64", 0)).toBe("Every sample here is 0");
  });
});

describe("of a coarser level it is only said what it shows itself", () => {
  const ZERO: Difference = { ...COARSE, channel: { range: [0, 0] } };
  const WORDS = "Everything at this detail is 0";

  it("because small things are lost in averages, and among the most frequent labels", () => {
    expect(saidOf(PHOTO, {}, ZERO)).toBe(WORDS);
    expect(saidOf(CELLS, { thickness: 5, projection: "mean" }, ZERO)).toBe(WORDS);
    const labels: Difference = { ...ZERO, detail: { ...COARSE.detail, reduction: "mode" } };
    expect(saidOf(ORGANS, {}, labels)).toBe(WORDS);
  });

  it("because a store need not hold the parts of it that are empty", () => {
    const lacking: Difference = { ...COARSE, channel: { absent: 4, range: [0, 0] } };
    expect(said(lacking)).toBe("The file has no data at this detail");
  });

  it("if one of the slices comes from there, but not if only the small volume does", () => {
    const { channel } = ZERO;
    expect(saidOf(CELLS, { view: "slices" }, { channel, first: COARSE })).toBe(WORDS);
    expect(saidOf(CELLS, { view: "slices" }, { channel, last: COARSE })).toBe(
      "Every sample here is 0",
    );
  });

  it("and in a volume more detail is offered, unless all that there is has been asked for", () => {
    const { volume } = firstState(fileLike(SCAN));
    for (const mode of ["composite", "surface"] as const) {
      const solid = (isFullDetail: boolean, different: Difference) =>
        saidOf(SCAN, { view: "volume", volume: { ...volume, mode, isFullDetail } }, different);
      expect(solid(false, ZERO)).toBe(`${WORDS} · Full detail`);
      expect(solid(true, ZERO)).toBe(WORDS);
      expect(solid(false, { ...COARSE, channel: { range: null } })).toBe(
        "The file has no data at this detail · Full detail",
      );
      expect(solid(false, { channel: ZERO.channel })).toBe("Every sample here is 0");
    }
  });
});

describe("of a picture that cannot be opened", () => {
  const FIRST = "Picture “1” couldn’t be opened";
  const wordsFor = (reason: string | null) => refusedPicture("1", reason).text;

  it("it is said why, if that is known", () => {
    expect(wordsFor("damaged")).toBe(`${FIRST}. It is damaged`);
    expect(wordsFor(null)).toBe(FIRST);
    expect(wordsFor("something_new")).toBe(FIRST);
  });

  it("every reason that the server may have for one of several is known", () => {
    const [, table] = readFileSync("../engine/docs/wire.md", "utf8").split("| Reason with `415` |");
    const rows = table.split("**Limits.**")[0].matchAll(/^\| `(\w+)` \|/gm);
    const codes = [...rows].map(([, code]) => code);
    expect(codes).toContain("data_type");
    // These are about the server, or about files that hold only one.
    expect(codes.filter((code) => wordsFor(code) === FIRST)).toEqual([
      "disabled",
      "header",
      "truncated",
      "preparing",
    ]);
  });
});

it("says how far the server is with unpacking a file, if that is known", () => {
  expect(preparingText(null)).toBe("Preparing this file");
  expect(preparingText(0.42)).toBe("Preparing this file · 42%");
  // As a number of the browser 0.29 · 100 is less than 29.
  expect(preparingText(0.29)).toBe("Preparing this file · 29%");
  expect(preparingText(0.999)).toBe("Preparing this file · 99%");
  expect([-1, 7].map(preparingText)).toEqual([
    "Preparing this file · 0%",
    "Preparing this file · 100%",
  ]);
});

describe("a note about a file", () => {
  it("is a sentence for every code that the engine may send", () => {
    const [, table] = readFileSync("../engine/docs/wire.md", "utf8").split("## 4. Notes");
    const codes = [...table.split("\n## ")[0].matchAll(/`([a-z]+:[^`]+)`/g)].map(([, code]) =>
      code
        .replace("{type}", "affine")
        .replace("{n}", "3")
        .replace("{count}", "5")
        .replace("{axis}", "z"),
    );
    expect(codes.length).toBeGreaterThan(8);
    for (const code of codes) expect(noteText(code)).toMatch(/^[A-Z][^:]+\.$/);
  });

  it("says that levels beyond the limit are left out, and not that one is wrong", () => {
    expect(noteText("level:ignored:15")).toContain("Level 15 is missing");
    expect(noteText("level:ignored:16")).toBe(
      "The file has more than 16 levels. The first 16 are used.",
    );
  });

  it("names what it is about", () => {
    expect(noteText("transform:ignored:affine")).toContain("affine");
    expect(noteText("level:ignored:3")).toContain("Level 3");
    expect(noteText("scene:2/5")).toBe("The file holds 5 pictures. This is number 2.");
    expect(noteText("space:assumed:z")).toContain("between planes");
    expect(noteText("space:assumed:y")).toContain("between rows");
  });

  it("that is not known is shown as it is", () => {
    expect(noteText("space:guessed")).toBe("space:guessed");
    expect(noteText("level:ignored:last")).toBe("level:ignored:last");
    expect(noteText("space:assumed:t")).toBe("space:assumed:t");
  });
});
