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

/** "Image · 512 × 512 px": what the engine found, with the grid it is measured on. */
const imageContext = (info: UploadViewerInfo): string => {
  const { X, Y, Z } = info.axis_sizes;
  const deep = info.is_volume || Z > 1;
  const grid = (deep ? [X, Y, Z] : [X, Y]).map((value) => value.toLocaleString()).join(" × ");
  return joined([info.is_volume ? "Volume" : deep ? "Stack" : "Image", `${grid} ${deep ? "vox" : "px"}`]);
};

/** The short line beside a file's name: what kind of thing it is, and how big. Never a sentence. */
export const describeViewerFile = (
  file: UploadedFileRecord,
  {
    info = null,
    textKind = null,
    document = null,
  }: {
    info?: UploadViewerInfo | null;
    textKind?: TextResourceKind | null;
    document?: "pdf" | "office" | "video" | null;
  } = {}
): string => {
  if (document === "video") {
    return joined(["Video", size(file)]);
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
  if (!info || info.decodable === false) {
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
      Boolean(rows && cols) && `${rows?.toLocaleString()} × ${cols?.toLocaleString()}`,
    ]);
  }
  if (info.kind === "scene3d") {
    const kind = info.scene3d?.scene_kind;
    return joined(["3D scene", kind !== "unknown" && kind, size(file)]);
  }
  return imageContext(info);
};
