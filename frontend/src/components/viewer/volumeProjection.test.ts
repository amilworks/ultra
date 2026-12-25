import { describe, expect, it } from "vitest";

import type { UploadViewerInfo } from "@/types";

import { rendersVolumePerChannel, resolveDrawnVolumeProjection } from "./volumeProjection";

const volume = (viewer: Record<string, unknown>, rest: Record<string, unknown> = {}): UploadViewerInfo =>
  ({
    is_volume: true,
    viewer: { available_surfaces: ["2d", "volume"], service_urls: { scalar_volume: "/scalar-volume" }, ...viewer },
    ...rest,
  }) as unknown as UploadViewerInfo;

describe("rendersVolumePerChannel", () => {
  it("keeps a clinical scalar volume on its own path", () => {
    expect(rendersVolumePerChannel(volume({ volume_mode: "atlas" }))).toBe(true);
    expect(rendersVolumePerChannel(volume({ volume_mode: "scalar" }))).toBe(false);
  });

  it("needs a volume surface and the service that sends one channel at a time", () => {
    expect(rendersVolumePerChannel(volume({ available_surfaces: ["2d"] }))).toBe(false);
    expect(rendersVolumePerChannel(volume({ service_urls: {} }))).toBe(false);
    expect(
      rendersVolumePerChannel(volume({ service_urls: {} }, { service_urls: { scalar_volume: "/scalar-volume" } }))
    ).toBe(true);
    expect(rendersVolumePerChannel(null)).toBe(false);
  });
});

describe("resolveDrawnVolumeProjection", () => {
  const ct = { perChannel: false, renderPolicy: "scalar", modality: "medical", fusionMethod: "m" };

  it("starts a scalar volume where its fusion says, and a fluorescence stack as a composite", () => {
    expect(resolveDrawnVolumeProjection(ct)).toBe("mip");
    expect(resolveDrawnVolumeProjection({ ...ct, fusionMethod: "a" })).toBe("composite");
    expect(resolveDrawnVolumeProjection({ ...ct, perChannel: true, modality: "microscopy" })).toBe("composite");
  });

  it("draws what a person has chosen, whatever the default is", () => {
    expect(resolveDrawnVolumeProjection({ ...ct, chosen: "composite" })).toBe("composite");
    expect(resolveDrawnVolumeProjection({ ...ct, perChannel: true, chosen: "mip" })).toBe("mip");
    expect(resolveDrawnVolumeProjection({ ...ct, chosen: null })).toBe("mip");
  });
});
