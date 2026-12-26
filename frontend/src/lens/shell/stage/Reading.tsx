/** Where the pointer is, or the point, and what the file holds there. */
import { Fragment, useEffect, useMemo, useRef, type CSSProperties } from "react";
import { Readout } from "@/components/ui/readout";
import { viewportOf } from "../../model/overlay";
import { positionText, valueText } from "../../model/reading";
import { channelName, type LensFile } from "../../model/source";
import { isFull, type Place, type Reading as Read } from "../../session/readings";
import type { LensSession } from "../../session/session";
import { isAlike, useStore, useWhole } from "../../store";
import { useLens } from "../context";
import { partsOf, widestPosition, widestValues } from "./widest";

/** The values at the point are said once it has rested for so long. */
const REST_MS = 500;

/** One for each channel in the picture. `lost` stands for a value that cannot be read. */
const valuesIn = (file: LensFile, { values }: Read, lost: string) =>
  values.map(({ channel, value, slice }) => {
    if (value === undefined) return { channel, text: "…" };
    return { channel, text: value ? valueText(file, channel, value, slice) : lost };
  });

export function Reading({ session }: { session: LensSession }) {
  const { file, readings, tiles } = session;
  const reading = useStore(
    readings.reading,
    (read) =>
      read && {
        across: read.across,
        thick: read.thick,
        position: partsOf(positionText(file, read.sample)),
        values: valuesIn(file, read, "–"),
      },
  );
  const tile = useStore(tiles, (all) => all.find(({ id }) => id === reading?.across));
  const widest = useMemo(() => widestPosition(file), [file]);
  useSpokenValues(session);
  if (!reading || !tile) return null;
  const { across, thick, position, values } = reading;
  const place = {
    "--lens-right": `${tile.x + tile.width}px`,
    "--lens-bottom": `${tile.y + tile.height}px`,
  } as CSSProperties;
  return (
    <Readout className="lens-reading h-auto" style={place}>
      {position.map((text, part) => (
        // The space is for whoever does not see that these are parts.
        <Fragment key={part}>
          <Steady text={text} widest={widest[part]} />{" "}
        </Fragment>
      ))}
      {values.map(({ channel, text }) => (
        <Fragment key={`channel ${channel}`}>
          <Value
            session={session}
            channel={channel}
            text={text}
            place={{ across, thick }}
            isAlone={values.length === 1}
          />{" "}
        </Fragment>
      ))}
    </Readout>
  );
}

/** Words that change all the time, and those that keep their place as wide as it can get. */
function Steady({ text, widest }: { text: string; widest: string[] }) {
  return (
    <span className="lens-steady">
      {widest.map((words) => (
        <span key={words} aria-hidden="true">
          {words}
        </span>
      ))}
      <span>{text}</span>
    </span>
  );
}

interface ValueProps {
  session: LensSession;
  channel: number;
  text: string;
  place: Pick<Place, "across" | "thick">;
  /** Whether there is no other channel. */
  isAlone: boolean;
}

/** What a channel holds, with its colour. */
function Value({ session: { file, state, report }, channel, text, place, isAlone }: ValueProps) {
  const color = useStore(state, ({ channels }) => {
    const present = channels[channel].color;
    return "solid" in present ? present.solid : null;
  });
  const widest = useStore(report, (seen) => {
    const channels = viewportOf(seen, place.across)?.channels;
    const own = channels?.find((each) => each.channel === channel);
    return own ? widestValues(file, own, place) : [];
  });
  return (
    <span className="lens-value">
      {color ? <i style={{ background: color }} /> : null}
      {isAlone ? null : <span className="sr-only">{`${channelName(file, channel)} `}</span>}
      <Steady text={text} widest={widest} />
    </span>
  );
}

/** Says what the file holds at the point that somebody has put, there or in the next slice. The
 * reading under a moving pointer is not said, nor what passes while something plays or a video is
 * made. */
const useSpokenValues = (session: LensSession) => {
  const { file, state, readings, player, isFilmed } = session;
  const { say } = useLens();
  const last = useRef<object | null>(null);
  const isPlaying = useStore(player.playing, (course) => course !== null);
  const isPassing = useWhole(isFilmed) || isPlaying;
  const point = useStore(state, (present) => (present.isPointSet ? present.point : null));
  const spoken = useStore(readings.reading, (read) => {
    if (!read || !isFull(read) || !isAlike(read.sample, point)) return null;
    const texts = valuesIn(file, read, "not loaded").map(({ channel, text }, _, { length }) =>
      length > 1 ? `${channelName(file, channel)} ${text}` : text,
    );
    return { sample: read.sample, time: read.time, text: texts.join(", ") };
  });
  useEffect(() => {
    // Where somebody puts it next is new, be it the same place.
    if (!point) last.current = null;
  }, [point]);
  useEffect(() => {
    // The pointer has left, and the reading is at the point again.
    if (isPassing || !spoken || isAlike(spoken, last.current)) return;
    const timer = window.setTimeout(() => {
      last.current = spoken;
      say(spoken.text);
    }, REST_MS);
    return () => window.clearTimeout(timer);
  }, [isPassing, spoken, say]);
};
