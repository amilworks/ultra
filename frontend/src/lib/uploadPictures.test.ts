import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";

import { uploadPictures } from "./uploadPictures";

const addresses = {
  resourceThumbnailUrl: (fileId: string) => `/small/${fileId}`,
  uploadPreviewUrl: (fileId: string) => `/preview/${fileId}`,
};
const picturesOf = (name: string, type: string | null = null) =>
  uploadPictures({ file_id: "f", original_name: name, content_type: type }, addresses);

describe("the picture of an uploaded file", () => {
  it.each(["photo.PNG", "photo.jpeg", "drawing.svg", "anim.gif"])("is %s itself, which browsers show", (name) => {
    expect(picturesOf(name)).toEqual(["/preview/f"]);
  });

  it("follows the type where the name says nothing", () => {
    expect(picturesOf("photo", "image/png")).toEqual(["/preview/f"]);
    expect(picturesOf("page", "image/tiff")).toEqual(["/small/f", "/preview/f"]);
    expect(picturesOf("page", "text/plain")).toEqual([]);
  });

  it.each(["stack.tif", "stack.OME.TIFF", "brain.nii", "brain.nii.gz"])(
    "is a small one of %s, and the first slice as long as there is none",
    (name) => {
      expect(picturesOf(name)).toEqual(["/small/f", "/preview/f"]);
    }
  );

  // Of these the server would send the whole file as a preview.
  it.each(["cells.czi", "cells.nd2", "cells.lif", "embryo.ims", "maps.h5", "maps.hdf5", "grains.dream3d", "plate.ome.zarr"])(
    "is only a small one of %s",
    (name) => {
      expect(picturesOf(name)).toEqual(["/small/f"]);
    }
  );

  // The server says it with the names of the files, so nobody would notice one that is missing here.
  it.each([
    ["microscopes", "imageservice_viewer.go", /func hasPyramidMicroscopyExtension[^]*?\n}/, /"\.(\w+)"/g],
    ["HDF5", "lens_hdf5.go", /lensHDF5Name = .*/, /[(|](\w+)(?=[|)])/g],
  ])("is there for every ending that the server knows: %s", (_what, file, place, ending) => {
    const directory = resolve(__dirname, "../../../backend/controlplane/internal/httpapi");
    const [list] = place.exec(readFileSync(resolve(directory, file), "utf8")) ?? [""];
    const endings = [...list.matchAll(ending)].map((match) => match[1]);
    expect(endings.length).toBeGreaterThan(5);
    for (const name of endings.flatMap((end) => [`scan.${end}`, `scan.${end}_15`])) {
      expect(picturesOf(name), name).toEqual(["/small/f"]);
    }
  });

  it.each(["table.csv", "report.pdf", "czi", "notes.czi.txt", "clip.mp4"])("is not there for %s", (name) => {
    expect(picturesOf(name)).toEqual([]);
  });
});
