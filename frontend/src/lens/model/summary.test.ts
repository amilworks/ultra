import { describe, expect, it } from "vitest";
import type { Projection } from "../engine/protocol";
import { CELLS, fileLike, GUESSED, ORGANS, PHOTO, SCAN, type FileLike } from "../testing";
import { firstState } from "./first";
import { all, chooseView, setCut, setDrawing, setVolume, toggleChannel, type Edit } from "./state";
import { cutSummary, moreSummary } from "./summary";
import type { Convention } from "./view";

const setUp = (like: FileLike, edits: Edit[]) => {
  const file = fileLike(like);
  return [file, all(...edits)(firstState(file), file)] as const;
};
const cut = (like: FileLike, ...edits: Edit[]) => cutSummary(...setUp(like, edits));
const more = (
  like: FileLike,
  edits: Edit[] = [],
  { convention = "neurological" as Convention, isPerspective = false, savesData = false } = {},
) => moreSummary(...setUp(like, edits), { convention, isPerspective, savesData });

describe("under a closed Cutaway stands what is left of the volume", () => {
  it("in the directions in which it is cut, with slices counted from 1", () => {
    expect(cut(SCAN, setCut(2, [0, 29]))).toBe("Axial 1–30");
    expect(cut(CELLS, setCut(0, [10, 1023]), setCut(2, [4, 4]))).toBe("Z 5–5 · X 11–1024");
  });

  it("and nothing while it is whole", () => {
    expect(cut(SCAN)).toBeNull();
  });
});

describe("under a closed More stands what is not as usual", () => {
  it("and nothing at first", () => {
    expect(more(CELLS)).toBeNull();
    expect(more(CELLS, [chooseView("slices")])).toBeNull();
    expect(more(CELLS, [chooseView("volume")])).toBeNull();
    expect(more({ ...ORGANS, isPatient: false })).toBeNull();
  });

  it("but for a patient always which side is left", () => {
    expect(more(SCAN)).toBe("Patient’s left on the left");
    expect(more(SCAN, [], { convention: "radiological" })).toBe("Patient’s left on the right");
    expect(more(SCAN, [], { convention: "as-stored" })).toBe("As stored");
    expect(more(SCAN, [chooseView("volume")])).toBeNull();
  });

  it("such as how many slices are shown as one, and which of their values", () => {
    const slices: FileLike = { size: [64, 64, 64] };
    expect(more(slices, [setDrawing({ thickness: 10 })])).toBe("10 slices, Maximum");
    const thick = (projection: Projection) => [setDrawing({ thickness: 20, projection })];
    expect(more({ ...SCAN, isPatient: false }, thick("mean"))).toBe("20 mm, Average");
    expect(more({ ...SCAN, isPatient: false }, thick("minimum"))).toBe("20 mm, Minimum");
    // One slice of 5 mm is not thick.
    expect(more({ ...CELLS, spacing: [1, 1, 5] }, [setDrawing({ thickness: 5 })])).toBeNull();
    const apart: FileLike = { ...GUESSED, spacing: [0.65, 0.65, 5] };
    expect(more(apart, [setDrawing({ thickness: 10 })])).toBe("2 slices, Maximum");
    expect(more(slices, [setDrawing({ thickness: 10 }), chooseView("volume")])).toBeNull();
  });

  it("without a choice where there is none: labels are never thick, colours averaged", () => {
    const thick = [setDrawing({ thickness: 20 })];
    expect(more(ORGANS, thick)).toBe("Patient’s left on the left");
    expect(more({ ...PHOTO, size: [64, 64, 64] }, thick)).toBe("20 slices");
  });

  it("each thing in the order of the controls", () => {
    const edits = [
      chooseView("slices"),
      setDrawing({ isSmooth: true, hasCrosshair: false, mixing: "maximum", thickness: 2 }),
    ];
    expect(more(CELLS, edits)).toBe("Smooth · No crosshair · Brightest · 2 µm, Maximum");
    expect(more(SCAN, [setDrawing({ isSmooth: false })])).toBe(
      "Not smooth · Patient’s left on the left",
    );
  });

  it("in a volume what belongs to a volume", () => {
    const edits = [chooseView("volume"), setVolume({ isFullDetail: true })];
    const unusual = [...edits, setDrawing({ mixing: "maximum", isSmooth: true })];
    expect(more(CELLS, unusual, { isPerspective: true })).toBe(
      "Brightest · Perspective · Full detail",
    );
  });

  it("in Slices the full detail only where a phone would load less", () => {
    const isFull = setVolume({ isFullDetail: true });
    const edits = [chooseView("slices"), isFull];
    expect(more(CELLS, edits)).toBeNull();
    const thick = [...edits, setDrawing({ thickness: 20 })];
    expect(more(SCAN, thick, { savesData: true })).toBe(
      "Patient’s left on the left · Full detail · 20 mm, Maximum",
    );
    // The last report may still be about Slices.
    expect(more(CELLS, [chooseView("2d"), isFull], { savesData: true })).toBeNull();
  });

  it("nothing about how channels overlap while there is one", () => {
    const brightest = setDrawing({ mixing: "maximum" });
    expect(more(CELLS, [brightest, toggleChannel(0)])).toBe("Brightest");
    expect(more(CELLS, [brightest, toggleChannel(0), toggleChannel(1)])).toBeNull();
    expect(more(PHOTO, [brightest])).toBeNull();
  });

  it("nothing about a crosshair where there is none", () => {
    expect(more(CELLS, [setDrawing({ hasCrosshair: false })])).toBeNull();
  });
});
