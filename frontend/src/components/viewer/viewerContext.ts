import { formatBytes } from "@/lib/format";
import {
  fileTypeLabel,
  formatChipLabel,
  isGzipName,
  type TextResourceKind,
} from "@/lib/textFormat";
import type { UploadedFileRecord, UploadViewerInfo } from "@/types";

const joined = (parts: ReadonlyArray<string | null | undefined | false>): string =>
  parts.filter(Boolean).join(" · ");

const size = (file: UploadedFileRecord): string | null =>
  Number.isFinite(file.size_bytes) && file.size_bytes > 0 ? formatBytes(file.size_bytes) : null;

/** `2,048`, whatever the browser writes elsewhere: here a point is for decimals, as in 4.1 MB. */
const grouped = (count: number): string => count.toLocaleString("en-US");

/** "Image · 512 × 512 px": what the engine found, with the grid it is measured on. */
const gridContext = (
  kind: "Image" | "Stack" | "Volume" | "Video",
  samples: readonly number[],
): string => {
  const grid = samples.map(grouped).join(" × ");
  return joined([kind, `${grid} ${samples.length > 2 ? "vox" : "px"}`]);
};

const imageContext = (info: UploadViewerInfo): string => {
  const { X, Y, Z } = info.axis_sizes;
  const deep = info.is_volume || Z > 1;
  const kind = info.is_volume ? "Volume" : deep ? "Stack" : "Image";
  return gridContext(kind, deep ? [X, Y, Z] : [X, Y]);
};

/** The short line beside a file's name: what kind of thing it is, and how big. Never a sentence. */
export const describeViewerFile = (
  file: UploadedFileRecord,
  {
    info = null,
    samples,
    place = null,
    textKind = null,
    document = null,
  }: {
    info?: UploadViewerInfo | null;
    /** From a viewer that reads the file itself: how many samples it has along each axis, or null
     *  until that is known. What the server says about the size does not count then. */
    samples?: readonly number[] | null;
    /** From the same viewer: which picture of a plate it shows. */
    place?: string | null;
    textKind?: TextResourceKind | null;
    document?: "pdf" | "office" | "video" | null;
  } = {}
): string => {
  if (document === "video") {
    return joined([samples ? gridContext("Video", samples) : "Video", size(file)]);
  }
  if (document) {
    return joined(["Document", document === "pdf" ? "PDF" : fileTypeLabel(file.original_name), size(file)]);
  }
  if (textKind) {
    return joined([
      fileTypeLabel(file.original_name) ?? formatChipLabel(textKind, file.original_name),
      isGzipName(file.original_name) && "Gzip",
      size(file),
    ]);
  }
  if (samples) {
    return joined([place, gridContext(samples.length > 2 ? "Volume" : "Image", samples)]);
  }
  if (!info || info.decodable === false || samples === null) {
    return joined([fileTypeLabel(file.original_name), size(file)]);
  }
  if (info.kind === "hdf5") {
    return joined(["HDF5", size(file)]);
  }
  if (info.kind === "cifti") {
    const { cifti_type: type, rows, cols } = info.cifti ?? {};
    return joined([
      "CIFTI-2",
      type ?? "connectivity",
      rows && cols ? `${grouped(rows)} × ${grouped(cols)}` : null,
    ]);
  }
  if (info.kind === "scene3d") {
    const kind = info.scene3d?.scene_kind;
    return joined(["3D scene", kind !== "unknown" && kind, size(file)]);
  }
  return imageContext(info);
};
