/** What the file says about itself. A fact that it does not have is not listed. */
import {
  ViewerMetadata,
  ViewerMetadataFacts,
  ViewerMetadataGroup,
} from "@/components/viewer/ViewerMetadata";
import type { Anatomy, SourceChannel, Vec3 } from "../engine/protocol";
import { grouped, plain } from "../model/numbers";
import { placeName } from "../model/plate";
import { fullValue } from "../model/reading";
import { AXES, axesOf, channelName, toWorld, type Axis, type LensFile } from "../model/source";
import { noteText } from "../model/words";
import { useLens } from "./context";

/** Between which ends of a patient an axis runs that has such slices across it. */
const ENDS: Record<Anatomy, { world: Axis; low: string; high: string }> = {
  sagittal: { world: 0, low: "L", high: "R" },
  coronal: { world: 1, low: "P", high: "A" },
  axial: { world: 2, low: "I", high: "S" },
};

/** `x R → L, y A → P, z I → S`. */
const orientationOf = (file: LensFile): string =>
  AXES.flatMap((axis) => {
    const slices = file.opened.anatomy[axis];
    if (!slices) return [];
    const { world, low, high } = ENDS[slices];
    const next: Vec3 = [0, 0, 0];
    next[axis] = 1;
    const isUp = toWorld(file, next)[world] > toWorld(file, [0, 0, 0])[world];
    return `${"xyz"[axis]} ${isUp ? `${low} → ${high}` : `${high} → ${low}`}`;
  }).join(", ");

const scaleText = ({ slope, intercept }: SourceChannel["scale"]): string => {
  const sign = intercept < 0 ? "−" : "+";
  return [
    "stored value",
    slope === 1 ? "" : `× ${plain(slope)}`,
    intercept === 0 ? "" : `${sign} ${plain(Math.abs(intercept))}`,
  ]
    .filter(Boolean)
    .join(" ");
};

export function Metadata({ name }: { name: string }) {
  const { session, picture } = useLens();
  const { file } = session;
  const { plate } = file;
  const { info, units, dataType, images, notes, name: title } = file.opened;
  const { timeAxis, noData, channels, levels } = info;
  const axes = axesOf(file);
  const samples = (size: Vec3) => {
    const lengths = axes.map((axis) => grouped(size[axis]));
    return `${lengths.join(" × ")} ${file.hasDepth ? "vox" : "px"}`;
  };
  const spacing = axes
    .map((axis) => (file.guessed.includes(axis) ? "?" : plain(file.spacing[axis], 6)))
    .join(" × ");
  const kind = (file.isLabels && ", labels") || (file.isRgb && ", a color picture") || "";
  const hasTime = info.times > 1;
  const hasName = Boolean(channels[0].name?.trim());
  const facts = channels.map((channel, number) => ({
    label: channelName(file, number),
    color: channel.color,
    texts: [
      channel.window &&
        [channel.window.low, channel.window.high]
          .map((end) => fullValue(file, number, end))
          .join(" to "),
      (channel.scale.slope !== 1 || channel.scale.intercept !== 0) && scaleText(channel.scale),
      channel.unit,
    ].filter((text) => typeof text === "string"),
  }));
  return (
    <ViewerMetadata
      className="lens-cover lens-metadata"
      role="group"
      aria-label="Metadata"
      tabIndex={0}
    >
      <ViewerMetadataGroup title="File">
        <ViewerMetadataFacts
          rows={[
            { label: "Name", value: name },
            title !== null && title !== name && { label: "Title", value: title },
            { label: "Size", value: samples(file.size) },
            file.isCalibrated && { label: "Spacing", value: `${spacing} ${units.length}` },
            file.isPatient && { label: "Orientation", value: orientationOf(file) },
            hasTime && { label: "Time points", value: grouped(info.times) },
            hasTime &&
              timeAxis !== null && {
                label: "Time step",
                value: `${plain(timeAxis.step, 6)} ${units.time ?? ""}`.trim(),
              },
            { label: "Data type", value: `${dataType}${kind}` },
            noData !== null && { label: "No data", value: plain(noData) },
          ]}
        />
      </ViewerMetadataGroup>
      {notes.length > 0 ? (
        <ViewerMetadataGroup title="Notes">
          <ul className="lens-notes">
            {notes.map((note) => (
              <li key={note}>{noteText(note)}</li>
            ))}
          </ul>
        </ViewerMetadataGroup>
      ) : null}
      {!file.isRgb && (channels.length > 1 || hasName || facts[0].texts.length > 0) ? (
        <ViewerMetadataGroup title="Channels">
          <ViewerMetadataFacts
            rows={facts.map(({ label, color, texts }) => ({
              label,
              value: (
                <>
                  {color ? (
                    <span className="viewer-metadata-swatch" style={{ background: color }} />
                  ) : null}
                  {/* The name stands on the line of these words, and not on that of the colour. */}
                  {texts.length > 0 ? (
                    <span className="self-baseline">{texts.join(" · ")}</span>
                  ) : null}
                </>
              ),
            }))}
          />
        </ViewerMetadataGroup>
      ) : null}
      {levels.length > 1 ? (
        // The file may have none, like a photo. Then the server makes them.
        <ViewerMetadataGroup title="Levels for viewing">
          <ViewerMetadataFacts
            rows={levels.map(({ geometry }, level) => ({
              label: `Level ${level}`,
              value: samples(geometry.size),
            }))}
          />
        </ViewerMetadataGroup>
      ) : null}
      {plate ? (
        <ViewerMetadataGroup title="Plate">
          <ViewerMetadataFacts
            rows={[
              Boolean(plate.name) && { label: "Name", value: plate.name },
              { label: "On the stage", value: placeName(plate, picture) },
              { label: "Path", value: picture },
              {
                label: "Wells with a picture",
                value: `${plate.wells.length} of ${plate.rows.length * plate.columns.length}`,
              },
            ]}
          />
        </ViewerMetadataGroup>
      ) : null}
      {images.length > 1 ? (
        <ViewerMetadataGroup title="Pictures">
          <ViewerMetadataFacts
            rows={images.map(({ path, name: called }) => ({
              label: called ?? path,
              value: path === picture ? "On the stage" : null,
            }))}
          />
        </ViewerMetadataGroup>
      ) : null}
    </ViewerMetadata>
  );
}
