/** The thresholds that are saved with a file. Everybody who opens it sees the same masks, also in
 * the previous viewer, whose format this is: `engine/docs/wire.md`, sections 1 and 6. */
import type { UploadViewerInfo } from "@/types";
import type { Otsu } from "../engine/protocol";

type Calibration = NonNullable<UploadViewerInfo["viewer_calibrations"]>;

/** What is saved about one channel at one time point. Its threshold is a stored number. */
export type SavedMask = Calibration["selections"][string] & {
  /** The path of the picture, if it is not the first one of the file. */
  image?: string;
};
type Provenance = SavedMask["threshold_provenance"];

/** Which content of which file a mask is of. */
export interface MaskSource {
  sha256: string;
  /** As in `SavedMask`. */
  image: string | undefined;
}

/** What the server is sent. It counts the revision up itself, if nobody else was faster. */
export interface MaskMessage {
  version: 1;
  source_sha256: string;
  selections: Record<string, Omit<SavedMask, "revision"> & { expected_revision: number }>;
}

const masksOf = (saved: SavedMask[], channel: number): SavedMask[] =>
  saved.filter((one) => one.channel === channel && one.render_mode === "mask");

/** What holds for a channel at a time point: what was saved for it or for the nearest one before,
 * or else the first there is. */
export const savedFor = (saved: SavedMask[], channel: number, time: number): SavedMask | null => {
  const inOrder = masksOf(saved, channel).sort((a, b) => a.t - b.t);
  return inOrder.filter(({ t }) => t <= time).pop() ?? inOrder[0] ?? null;
};

/** What is known about a channel at exactly this time point, also if no mask is saved for it. */
export const entryAt = (saved: SavedMask[], channel: number, time: number): SavedMask | undefined =>
  saved.find((one) => one.channel === channel && one.t === time);

/** How Otsu's threshold was found. It goes along with every threshold, also with one that somebody
 * has set by hand. */
export const provenanceOf = (
  otsu: Otsu,
  { channel, t, sha256 }: { channel: number; t: number; sha256: string },
): Provenance => ({
  method: "otsu-256-v1",
  value: otsu.code,
  domain: "raw",
  foreground: "above",
  channel,
  t,
  sample_scope: otsu.isExact ? "volume" : "stratified_z",
  sample_count: otsu.samples,
  sampling_algorithm: otsu.isUsual ? "scalar-profile-otsu-256-v1" : "lens-otsu-256-v1",
  sampling_strategy: otsu.isExact ? "exact" : "stratified-z-spatial",
  z_samples: otsu.planes,
  source_sha256: sha256,
  bins: 256,
});

/** The entries that save a threshold: for one time point, and for all others that have a mask. The
 * viewer has one threshold for all time points. */
export const entriesToSave = (
  saved: SavedMask[],
  code: number,
  provenance: Provenance,
  image: string | undefined,
): SavedMask[] => {
  const { channel, t } = provenance;
  const others = masksOf(saved, channel).filter((one) => one.t !== t);
  const provenances = [provenance, ...others.map((one) => one.threshold_provenance)];
  return provenances.map((found) => ({
    channel,
    t: found.t,
    render_mode: "mask",
    threshold_method: code === found.value ? "otsu-256-v1" : "manual",
    threshold_value: code,
    threshold_foreground: "above",
    threshold_provenance: found,
    revision: (entryAt(saved, channel, found.t)?.revision ?? 0) + 1,
    ...(image === undefined ? {} : { image }),
  }));
};

/** The entries that take the masks of a channel away. Nothing can be deleted, so they say that the
 * viewer decides, as if nothing had been saved. */
export const entriesToRemove = (saved: SavedMask[], channel: number): SavedMask[] =>
  masksOf(saved, channel).map((one) => ({
    ...one,
    render_mode: "auto",
    threshold_method: "otsu-256-v1",
    threshold_value: one.threshold_provenance.value,
    revision: one.revision + 1,
  }));

/** Whether these entries say what is saved, whoever has saved it. */
export const areSaved = (entries: SavedMask[], saved: SavedMask[]): boolean =>
  entries.length > 0 &&
  entries.every((one) => {
    const now = entryAt(saved, one.channel, one.t);
    return now?.render_mode === one.render_mode && now.threshold_value === one.threshold_value;
  });

/** What is saved once these entries are. */
export const withEntries = (saved: SavedMask[], entries: SavedMask[]): SavedMask[] => [
  ...saved.filter(({ channel, t }) => !entryAt(entries, channel, t)),
  ...entries,
];

export const messageWith = (
  entries: SavedMask[],
  { sha256, image }: MaskSource,
): MaskMessage => ({
  version: 1,
  source_sha256: sha256,
  selections: Object.fromEntries(
    entries.map(({ revision, ...entry }) => [
      `c${entry.channel}:t${entry.t}${image === undefined ? "" : `:${image}`}`,
      { ...entry, expected_revision: revision - 1 },
    ]),
  ),
});
