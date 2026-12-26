import type { UploadedFileRecord } from "@/types";

import { isDirectoryBundleName } from "./specialFormats";

/** What browsers show themselves. */
const SHOWN = /\.(png|jpe?g|gif|bmp|webp|avif|svg)$/;
/** For these the preview of the server is a PNG as well. */
const CONVERTED = /\.(tiff?|nii|nii\.gz)$/;
/** Of these the server has only small pictures. As a preview it sends the file itself, which may have gigabytes,
 * and which no browser shows. Some programs write the number of a series behind the ending. */
const DRAWN =
  /\.(czi|nd2|lsm|lif|oib|oif|vsi|scn|svs|ndpi|sldy?|ims|zvi|ipl|dv|r3d|mrc|h5|hdf5?|he5|h5ebsd|dream3d|nxs)(_\d+)?$/;

/** Addresses of a picture of an uploaded file for a small place, best first. */
export function uploadPictures(
  file: Pick<UploadedFileRecord, "file_id" | "original_name" | "content_type">,
  addresses: {
    resourceThumbnailUrl: (fileId: string) => string;
    uploadPreviewUrl: (fileId: string) => string;
  }
): string[] {
  const name = file.original_name.trim().toLowerCase();
  const type = String(file.content_type ?? "").trim().toLowerCase();
  const small = addresses.resourceThumbnailUrl(file.file_id);
  const preview = addresses.uploadPreviewUrl(file.file_id);
  if (CONVERTED.test(name) || type === "image/tiff") {
    return [small, preview]; // There may be no small one yet.
  }
  if (DRAWN.test(name) || isDirectoryBundleName(name)) {
    return [small];
  }
  return SHOWN.test(name) || type.startsWith("image/") ? [preview] : [];
}
