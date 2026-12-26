import { describe, expect, it } from "vitest";
import { normalizeViewerCalibrations } from "@/lib/viewerManifest";
import type { Otsu } from "../engine/protocol";
import {
  entriesToRemove,
  entriesToSave,
  messageWith,
  provenanceOf,
  savedFor,
  withEntries,
  type MaskMessage,
  type SavedMask,
} from "./savedMasks";

const SHA = "3f".repeat(32);
const OTSU: Otsu = {
  code: 1310,
  samples: 1_048_576,
  planes: [0, 1, 2],
  isExact: false,
  isUsual: true,
};
const at = (t: number, otsu: Otsu = OTSU) => provenanceOf(otsu, { channel: 0, t, sha256: SHA });
const source = { sha256: SHA, image: undefined };

/** What the server keeps of a message: the same with revisions that it has counted itself. */
const kept = ({ selections, ...message }: MaskMessage) => ({
  ...message,
  selections: Object.fromEntries(
    Object.entries(selections).map(([key, { expected_revision, ...selection }]) => [
      key,
      { ...selection, revision: expected_revision + 1 },
    ]),
  ),
});
/** What the previous viewer makes of it. */
const inPrevious = (saved: SavedMask[]) => {
  const calibrations = normalizeViewerCalibrations(kept(messageWith(saved, source)), SHA);
  return Object.values(calibrations?.selections ?? {});
};

describe("the previous viewer", () => {
  it.each<[string, Otsu, number, "otsu-256-v1" | "manual"]>([
    ["Otsu's threshold of samples from several slices", OTSU, 1310, "otsu-256-v1"],
    ["one that somebody has set", OTSU, 1311, "manual"],
    ["one of all samples", { ...OTSU, isExact: true, samples: 3840 }, 1310, "otsu-256-v1"],
    ["one of fewer slices than it takes itself", { ...OTSU, isUsual: false }, 1310, "otsu-256-v1"],
    ["one below all numbers of the type", OTSU, -32_769, "manual"],
  ])("understands %s", (_, otsu, code, method) => {
    const entries = entriesToSave([], code, at(0, otsu), undefined);
    expect(inPrevious(entries)).toEqual(entries);
    expect(entries).toMatchObject([
      { render_mode: "mask", threshold_method: method, threshold_value: code, revision: 1 },
    ]);
  });

  it("decides itself after a mask was taken away", () => {
    const saved = entriesToSave([], 900, at(0), undefined);
    const removed = entriesToRemove(saved, 0);
    expect(inPrevious(removed)).toMatchObject([
      { render_mode: "auto", threshold_method: "otsu-256-v1", threshold_value: 1310, revision: 2 },
    ]);
    expect(savedFor(withEntries(saved, removed), 0, 0)).toBeNull();
  });

  it("leaves out only what is saved for further pictures of a file, and for a plate", () => {
    const first = messageWith(entriesToSave([], 900, at(0), undefined), source);
    const other = messageWith(entriesToSave([], 700, at(0), "2"), { ...source, image: "2" });
    const ofPlate = messageWith(entriesToSave([], 700, at(0), undefined, "DAPI"), source);
    const all = [first, other, ofPlate].map(({ selections }) => selections);
    const selections = Object.assign({}, ...all) as MaskMessage["selections"];
    expect(Object.keys(selections)).toEqual(["c0:t0", "c0:t0:2", "c0:t0:DAPI"]);
    const read = normalizeViewerCalibrations(kept({ ...first, selections }), SHA);
    expect(Object.keys(read?.selections ?? {})).toEqual(["c0:t0"]);
  });
});

describe("a threshold", () => {
  it("is saved for the present time point and all that have a mask", () => {
    const early = entriesToSave([], 900, at(0), undefined);
    const late = entriesToSave(early, 1000, at(5), undefined);
    expect(late.map(({ t, threshold_value, revision }) => [t, threshold_value, revision])).toEqual([
      [5, 1000, 1],
      [0, 1000, 2],
    ]);
    // Each goes with its own threshold of Otsu.
    expect(late.map((one) => one.threshold_provenance.t)).toEqual([5, 0]);
  });

  it("goes by the name of its channel in a plate, also once it is taken away", () => {
    const saved = entriesToSave([], 900, at(0), undefined, "DAPI");
    const { selections } = messageWith(entriesToRemove(saved, 0), source);
    expect(Object.keys(selections)).toEqual(["c0:t0:DAPI"]);
    expect(selections["c0:t0:DAPI"]).toMatchObject({ channel_name: "DAPI", render_mode: "auto" });
  });

  it("is saved after the revision that is known, also where that is no mask", () => {
    const saved = entriesToRemove(entriesToSave([], 900, at(0), undefined), 0);
    const { selections } = messageWith(entriesToSave(saved, 800, at(0), undefined), source);
    expect(selections["c0:t0"]).toMatchObject({ expected_revision: 2, threshold_value: 800 });
  });
});
