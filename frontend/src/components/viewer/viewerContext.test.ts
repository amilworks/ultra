import { describe, expect, it, vi } from "vitest";

import { formatBytes } from "@/lib/format";
import type { UploadedFileRecord, UploadViewerInfo } from "@/types";

import { describeViewerFile } from "./viewerContext";

const file = (original_name: string, size_bytes = 2048): UploadedFileRecord => ({
  file_id: "file-1",
  original_name,
  content_type: "application/octet-stream",
  size_bytes,
  sha256: "0",
  created_at: "2026-01-01T00:00:00Z",
});

const info = (overrides: Record<string, unknown>): UploadViewerInfo =>
  ({
    kind: "image",
    file_id: "file-1",
    axis_sizes: { T: 1, C: 1, Z: 1, Y: 512, X: 512 },
    is_volume: false,
    ...overrides,
  }) as unknown as UploadViewerInfo;

describe("describeViewerFile", () => {
  it("says what a picture is and the grid it is measured on", () => {
    expect(describeViewerFile(file("cell.png"), { info: info({}) })).toBe("Image · 512 × 512 px");
    expect(
      describeViewerFile(file("scan.tif"), { info: info({ axis_sizes: { T: 1, C: 1, Z: 12, Y: 4000, X: 6000 } }) })
    ).toBe("Stack · 6,000 × 4,000 × 12 vox");
    expect(
      describeViewerFile(file("head.nii.gz"), {
        info: info({ is_volume: true, axis_sizes: { T: 1, C: 1, Z: 36, Y: 246, X: 246 } }),
      })
    ).toBe("Volume · 246 × 246 × 36 vox");
  });

  it("says what a file is before, or without, the engine", () => {
    expect(describeViewerFile(file("cell.tiff"))).toMatch(/· 2\.0 KB$/);
    expect(describeViewerFile(file("cell.tiff"))).not.toMatch(/×/);
    expect(describeViewerFile(file("stack.lif"), { info: info({ decodable: false }) })).toMatch(/· 2\.0 KB$/);
    expect(describeViewerFile(file("cell.tiff", 0))).not.toMatch(/KB/);
  });

  it("begins with the place on a plate", () => {
    const says = (place: string | null) =>
      describeViewerFile(file("plate.ome.zarr"), { samples: [2160, 2160], place });
    expect(says("A3, field 2")).toBe("A3, field 2 · Image · 2,160 × 2,160 px");
    expect(says(null)).toBe("Image · 2,160 × 2,160 px");
  });

  it("counts the samples that a viewer has found itself, and gives no size before that", () => {
    const unknown = info({ axis_sizes: { T: 1, C: 1, Z: 1, Y: 1, X: 1 } });
    const says = (samples: number[] | null) =>
      describeViewerFile(file("cell.tiff"), { info: unknown, samples });
    expect(says(null)).toBe(describeViewerFile(file("cell.tiff")));
    expect(says([1600, 900])).toBe("Image · 1,600 × 900 px");
    expect(says([512, 512, 40])).toBe("Volume · 512 × 512 × 40 vox");
  });

  it("has a comma between thousands, also in a browser that writes points there", () => {
    const written = Number.prototype.toLocaleString;
    const german = vi.spyOn(Number.prototype, "toLocaleString").mockImplementation(function (
      this: number,
      language?: Intl.LocalesArgument
    ) {
      return written.call(this, language ?? "de-DE");
    });
    const cifti = info({ kind: "cifti", cifti: { cifti_type: "dconn", rows: 91282, cols: 91282 } });
    const says = [
      (2048).toLocaleString(),
      describeViewerFile(file("cell.tiff"), { samples: [2048, 1536] }),
      describeViewerFile(file("rest.dconn.nii"), { info: cifti }),
    ];
    german.mockRestore();
    expect(says).toEqual(["2.048", "Image · 2,048 × 1,536 px", "CIFTI-2 · dconn · 91,282 × 91,282"]);
  });

  it("names the documents and the data files", () => {
    expect(describeViewerFile(file("paper.pdf", 4_250_000), { document: "pdf" })).toBe("Document · PDF · 4.1 MB");
    expect(describeViewerFile(file("fly.mp4"), { document: "video" })).toBe("Video · 2.0 KB");
    expect(describeViewerFile(file("table.csv.gz"), { textKind: "csv" })).toBe("CSV · Gzip · 2.0 KB");
  });

  it("counts a file's bytes as Resources does, so one file has one size", () => {
    for (const bytes of [1_500, 128_000, 4_250_000, 6_900_000_000]) {
      expect(describeViewerFile(file("run.h5", bytes), { info: info({ kind: "hdf5" }) })).toBe(
        `HDF5 · ${formatBytes(bytes)}`
      );
    }
    expect(describeViewerFile(file("run.h5", 6_900_000_000), { info: info({ kind: "hdf5" }) })).toBe("HDF5 · 6.4 GB");
  });

  it("names the scientific containers, and leaves out what is not known", () => {
    expect(describeViewerFile(file("run.dream3d"), { info: info({ kind: "hdf5" }) })).toBe("HDF5 · 2.0 KB");
    expect(
      describeViewerFile(file("rest.pconn.nii"), {
        info: info({ kind: "cifti", cifti: { cifti_type: "pconn", rows: 360, cols: 360 } }),
      })
    ).toBe("CIFTI-2 · pconn · 360 × 360");
    expect(
      describeViewerFile(file("scene.ply"), { info: info({ kind: "scene3d", scene3d: { scene_kind: "splat" } }) })
    ).toBe("3D scene · splat · 2.0 KB");
    expect(
      describeViewerFile(file("scene.ply"), { info: info({ kind: "scene3d", scene3d: { scene_kind: "unknown" } }) })
    ).toBe("3D scene · 2.0 KB");
  });
});
