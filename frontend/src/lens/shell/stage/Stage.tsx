/** The place of the pictures: the engine's canvas, and what lies on it. */
import { useState, type ComponentProps, type CSSProperties, type Ref } from "react";
import { cn } from "@/lib/utils";
import type { Report } from "../../engine/protocol";
import { axisOf, type Tile } from "../../model/layout";
import type { LensFile } from "../../model/source";
import type { Status } from "../../session/controller";
import type { LensSession } from "../../session/session";
import { createStore, useStore, type Store } from "../../store";
import { useIsPhone } from "../fullscreen";
import { useNoScrolling } from "./listeners";
import { Pictures } from "./Pictures";
import { Reading } from "./Reading";
import { OpeningWords, Words } from "./Words";
import { Scale, Zoom } from "./Zoom";
import "./stage.css";

export interface StageProps extends ComponentProps<"div"> {
  /** Becomes the place of the engine, which fills it. */
  host: Ref<HTMLDivElement>;
  status: Status;
  /** The open file, or while the next one opens the one before. */
  session: LensSession | null;
  /** Whether the panel with the numbers of the slice and of the time is on screen. */
  showsPanel: boolean;
  /** Whether the menu around the stage is `open`. */
  "data-state"?: string;
}

const NOTHING: Store<Report | null> = createStore<Report | null>(null);

/** Whether what is on the canvas goes with the names around it. Until the engine has said something
 * about this file, the one before may be there. A picture of the same file is kept, and if the
 * engine is busy, for longer than its names are. */
const isItsOwn = (report: Report | null): boolean => report !== null && !report.keepsPicture;

export function Stage({ host, status, session, showsPanel, ...props }: StageProps) {
  const [over, setOver] = useState<HTMLElement | null>(null);
  useNoScrolling(over);
  const isOwn = useStore(session?.report ?? NOTHING, isItsOwn);
  const keepsPicture = status.kind === "opening" && status.isSameFile === true;
  return (
    <div
      {...props}
      className={cn("viewer-stage lens-stage", !session && "viewer-stage-wait")}
      data-status={status.kind}
      data-has-picture={keepsPicture || (status.kind === "open" && isOwn)}
    >
      <div ref={host} className="lens-host" />
      <div ref={setOver} className="lens-over">
        {session ? (
          <>
            <Pictures
              session={session}
              showsPanel={showsPanel}
              isMenuOpen={props["data-state"] === "open"}
            />
            <Legend session={session} />
            <Zoom session={session} />
          </>
        ) : null}
        {status.kind === "opening" ? (
          <OpeningWords isFirst={!session} preparing={status.preparing} />
        ) : null}
      </div>
    </div>
  );
}

/** A tile that is narrower or lower than this has no room for a reading above the scale. */
const SMALL = 170;
/** Half of a narrower tile is too little for a reading. */
const WIDE = 300;

/** How the words, the reading and the scale share the tile in the lower left corner: there is one
 * at a time, in a wide tile in its left half, or the reading stands `beside` the others, in the
 * slice that it belongs to, or all are `stacked`, or the scale is `apart`. Two by two that tile
 * runs through the depth, and what is seen in it may be flat. */
const formOf = ({ width, height }: Tile, isPhone: boolean, isTwoByTwo: boolean) => {
  const isWide = width >= WIDE;
  if (Math.min(width, height) < SMALL) return isWide ? "single-half" : "single";
  if (isWide) return isPhone ? "stacked" : "beside";
  return isTwoByTwo ? "apart" : "stacked";
};

/** What stands at the right edge of a tile, with a little space before it: the axes of a volume,
 * or the letter of a patient. */
const edgeOf = ({ isPatient }: LensFile, tile: Tile): number => {
  if (axisOf(tile) === null) return 68;
  return isPatient ? 28 : 0;
};

/** What is missing, the reading and the scale. */
function Legend({ session }: { session: LensSession }) {
  const isPhone = useIsPhone();
  const tile = useStore(session.tiles, ([first]) => first);
  const isTwoByTwo = useStore(session.tiles, ({ length }) => length === 4);
  if (!tile) return null;
  const edge = edgeOf(session.file, tile);
  const sizes = {
    "--lens-tile": `${tile.width}px`,
    "--lens-height": `${tile.height}px`,
    "--lens-edge": `${edge}px`,
    // Patients have a letter at the lower edge, too. The axes of a volume stand in the corner.
    "--lens-foot": `${axisOf(tile) === null ? 0 : edge}px`,
  } as CSSProperties;
  return (
    <div className="lens-legend" data-form={formOf(tile, isPhone, isTwoByTwo)} style={sizes}>
      <Words session={session} />
      <Reading session={session} />
      <Scale session={session} />
    </div>
  );
}
