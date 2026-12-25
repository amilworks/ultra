import type { UploadViewerInfo } from "@/types";

export type VolumeProjectionId = "composite" | "mip";

export const VOLUME_PROJECTION_LABELS: Record<VolumeProjectionId, string> = {
  composite: "Composite",
  mip: "Maximum intensity",
};

/**
 * Any NON-MEDICAL 3D volume (single- or multi-channel microscopy / scientific
 * scalar) renders through the full-res per-channel quality path — auto-contrast
 * + density-gradient shading + signal-floor opacity — rather than the downsampled
 * server-fused atlas. Medical volumes (volume_mode "scalar") deliberately stay on
 * the clinical scalar path so their Hounsfield/window presets are not discarded
 * by auto-contrast.
 */
export function rendersVolumePerChannel(viewerInfo: UploadViewerInfo | null | undefined): boolean {
  return Boolean(
    viewerInfo?.is_volume &&
      viewerInfo.viewer.volume_mode !== "scalar" &&
      viewerInfo.viewer.available_surfaces?.includes("volume") &&
      (viewerInfo.viewer.service_urls?.scalar_volume ?? viewerInfo.service_urls?.scalar_volume)
  );
}

export function resolveVolumeProjectionMode({
  renderPolicy,
  modality,
  fusionMethod,
}: {
  renderPolicy?: string;
  modality?: string;
  fusionMethod?: string;
}): VolumeProjectionId {
  const normalizedPolicy = String(renderPolicy ?? "").trim().toLowerCase();
  const normalizedModality = String(modality ?? "").trim().toLowerCase();
  const normalizedFusion = String(fusionMethod ?? "").trim().toLowerCase();
  if (normalizedPolicy !== "scalar") {
    return "composite";
  }
  if (normalizedFusion === "m") {
    return "mip";
  }
  if (normalizedFusion === "a") {
    return "composite";
  }
  return normalizedModality === "microscopy" ? "mip" : "composite";
}

/**
 * The 3D ray-projection a volume is drawn with. The canvas, the control and the summary all ask here, so they
 * say one thing. `chosen` is the dedicated control (decoupled from the 2D `fusion_method`); when the user has
 * set it, it wins. Otherwise pick a per-source default: multichannel fluorescence z-stacks are dense and
 * space-filling, so a MIP maxes every ray to its brightest voxel and flattens the whole stack into a uniform
 * cloud — composite (front-to-back, occluding) reads as a coherent 3D volume, so per-channel volumes default
 * to composite. Scalar volumes keep the modality/fusion-derived default.
 */
export function resolveDrawnVolumeProjection({
  chosen,
  perChannel,
  ...source
}: {
  chosen?: string | null;
  perChannel: boolean;
  renderPolicy?: string;
  modality?: string;
  fusionMethod?: string;
}): VolumeProjectionId {
  if (chosen === "mip" || chosen === "composite") {
    return chosen;
  }
  return perChannel ? "composite" : resolveVolumeProjectionMode(source);
}
