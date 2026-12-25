import { describe, expect, it } from "vitest";

import { describePhaseMetadata, formatSummaryToken, scatterAxisNames } from "./formatters";

describe("formatSummaryToken", () => {
  it("writes a short part in capitals, and more than one ID as IDs", () => {
    expect(formatSummaryToken("phase_ids")).toBe("Phase IDs");
    expect(formatSummaryToken("feature_id")).toBe("Feature ID");
    expect(formatSummaryToken("rgb_volume")).toBe("RGB Volume");
  });
});

describe("scatterAxisNames", () => {
  it("reads both names from the title, because the reader calls the upright one only value", () => {
    const keys = { x_key: "phi1", y_key: "value" };
    expect(scatterAxisNames({ title: "Euler Angles: φ1 vs Φ", ...keys })).toEqual({ x: "φ1", y: "Φ" });
    expect(scatterAxisNames({ title: "Diameter vs Volume", x_key: "Diameter", y_key: "value" })).toEqual({
      x: "Diameter",
      y: "Volume",
    });
    expect(scatterAxisNames({ title: "Orientation", ...keys })).toEqual({ x: "phi1", y: "value" });
  });
});

describe("describePhaseMetadata", () => {
  it("labels DREAM.3D phase names as stored metadata, not detected phases", () => {
    const provenance =
      "Read from stored DREAM.3D PhaseName metadata; no phase-identification algorithm was run.";

    const description = describePhaseMetadata("stored_metadata", provenance);

    expect(description).toEqual({
      label: "Stored phase metadata",
      detail: provenance,
    });
    expect(description.label).not.toMatch(/detect/i);
  });

  it("uses neutral wording for legacy payloads without source metadata", () => {
    const description = describePhaseMetadata(null, null);

    expect(description).toEqual({ label: "Reported phase names", detail: null });
    expect(description.label).not.toMatch(/detect/i);
  });
});
