import { describe, expect, it } from "vitest";
import type { Vec3 } from "../engine/protocol";
import { CELLS, contrastLike, fileLike, ORGANS, SCAN, type FileLike } from "../testing";
import { firstState } from "./first";
import { canBeSeenWhole, isBlackAndWhite, isOpenToLabels, namesLabels } from "./labels";
import { setThreshold } from "./mask";
import { findWindow, setDrawing, setLook, setSlice, setWindow, type Edit } from "./state";

describe("a name says that numbers stand for objects", () => {
  it.each([
    ["Cellpose", "cells_cp_masks.tif"],
    ["StarDist and TrackMate", "LblImg_cells.tif"],
    ["CellProfiler", "imageNucleiObjects.tiff"],
    ["ilastik", "cells_Object Identities.tiff"],
    ["BIDS", "sub-01_desc-aparcaseg_dseg.nii.gz"],
    ["FreeSurfer", "aparc.a2009s.nii.gz"],
    ["FSL", "sub01_all_fast_firstseg.nii.gz"],
    ["ITK-SNAP", "liver-Segmentation.nii.gz"],
    ["3D Slicer", "liver-label.nrrd"],
    ["the Cell Tracking Challenge", "man_seg001.tif"],
    ["the same for its first pictures", "mask000.tif"],
    ["nnU-Net", "liver_multilabel.nii.gz"],
    ["others", "CTSeg.nii"],
    ["others in capitals", "SEG_001.TIF"],
    ["others with a number", "instanceIds.png"],
    ["people", "Nuclei labels, 3rd try.tif"],
  ])("as %s writes it", (_, name) => {
    expect(namesLabels(name)).toBe(true);
  });

  it.each([
    ["a part was left out", "masked_scan.nii.gz"],
    ["the same in one word", "brainmask.mgz"],
    ["cells were stained", "labeled_antibody.tif"],
    ["it lies in the space of an atlas", "scan_atlas.nii.gz"],
    ["it is a study", "SPARC-12.tif"],
    ["it is a cut", "segment.tif"],
    ["it has no words", "0001.tif"],
  ])("but not where %s", (_, name) => {
    expect(namesLabels(name)).toBe(false);
  });
});

describe("what was seen of a file is black and white", () => {
  const isIt = (low: number, high: number, slope = 1) => {
    const file = fileLike({ size: [64, 64, 1], channels: [{ scale: { slope, intercept: 0 } }] });
    return isBlackAndWhite(file, contrastLike({ low, high }));
  };

  it("if these are two numbers, one beside the other, or all that 8 or 16 bits hold", () => {
    expect(isIt(0, 1)).toBe(true);
    expect(isIt(1, 2)).toBe(true);
    expect(isIt(0, 255)).toBe(true);
    expect(isIt(0, 65_535)).toBe(true);
    expect(isIt(0, 510, 2)).toBe(true);
    expect(isIt(-1, 0, -1)).toBe(true);
  });

  it("but not if there may be others between them", () => {
    expect(isIt(0, 2)).toBe(false);
    expect(isIt(0, 200)).toBe(false);
    expect(isIt(0, 255, 5)).toBe(false);
  });
});

describe("a slice of labels can be seen whole", () => {
  const canBe = (size: Vec3, notes = ["levels:averages"]) =>
    canBeSeenWhole(fileLike({ size, notes, semantics: "labels" }));

  it("if labels have coarser levels, or full detail is not too much", () => {
    expect(canBe([20_000, 20_000, 1], [])).toBe(true);
    expect(canBe([4096, 4096, 300])).toBe(true);
  });

  it("but not across any axis of a large file whose coarser levels are averages", () => {
    expect(canBe([4097, 4096, 1])).toBe(false);
    expect(canBe([1, 20_000, 20_000])).toBe(false);
  });
});

describe("a file is open to labels", () => {
  const NUMBERS: FileLike = { size: [64, 64, 20] };
  const isOpen = (like: FileLike, edit: Edit = (state) => state) => {
    const file = fileLike(like);
    return isOpenToLabels(file, edit(firstState(file), file));
  };

  it("if nobody has changed how its only channel looks", () => {
    expect(isOpen(NUMBERS)).toBe(true);
    expect(isOpen({ ...NUMBERS, channels: [{ window: { low: 0, high: 9 } }] })).toBe(true);
  });

  it("also once its window was found, and in another slice", () => {
    expect(isOpen(NUMBERS, findWindow(0, { low: 0, high: 9 }, true))).toBe(true);
    expect(isOpen(NUMBERS, findWindow(0, { low: 0, high: 9 }))).toBe(true);
    expect(isOpen(NUMBERS, setSlice(2, 3))).toBe(true);
  });

  it.each<[string, Edit]>([
    ["a window", setWindow(0, { low: 0, high: 9 })],
    ["a color", setLook(0, { color: { map: "viridis" } })],
    ["another gamma", setLook(0, { gamma: 2 })],
    ["the negative", setLook(0, { invert: true })],
    ["a threshold", setThreshold(0, 5)],
    ["marks", setDrawing({ hasMarks: true })],
  ])("but not to whoever has chosen %s", (_, edit) => {
    expect(isOpen(NUMBERS, edit)).toBe(false);
  });

  it.each([
    ["several channels", CELLS],
    ["labels", ORGANS],
    ["fractions", { ...SCAN, dataType: "float32" }],
  ])("but not with %s", (_, like) => {
    expect(isOpen(like)).toBe(false);
  });
});
