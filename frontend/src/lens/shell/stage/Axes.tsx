/** Three short axes that turn with a volume. */
import { viewportOf } from "../../model/overlay";
import type { LensSession } from "../../session/session";
import { useStore } from "../../store";
import { axesSeen } from "./orientation";

/** In CSS pixels: half the box, an axis, and from its end to the middle of its letter. */
const HALF = 32;
const LENGTH = 16;
const GAP = 8;
/** An axis looks longer when it comes closer, so that two in one direction part company. */
const PERSPECTIVE = 0.2;
/** One that is seen shorter than this part of its length points almost at the eye. The less there
 * is of it, the less there is of its letter, which would lie on the others in the end. */
const SHORT = 0.3;

export function Axes({ session, id }: { session: LensSession; id: number }) {
  const axes = useStore(session.report, (report) => {
    const camera = viewportOf(report, id)?.camera;
    return camera?.kind === "volume" ? axesSeen(session.file, camera) : null;
  });
  if (!axes) return null;
  const drawn = axes.map(({ letter, end: [x, y], depth }) => {
    const seen = Math.hypot(x, y);
    const length = LENGTH * (1 - PERSPECTIVE * depth);
    const beyond = length + GAP / Math.max(seen, Number.EPSILON);
    return {
      letter,
      line: { x1: HALF, y1: HALF, x2: HALF + x * length, y2: HALF + y * length },
      place: { left: HALF + x * beyond, top: HALF + y * beyond },
      opacity: Math.min(seen / SHORT, 1),
    };
  });
  return (
    <div data-in-picture className="lens-axes bg-glass text-micro text-on-glass" aria-hidden="true">
      <svg>
        {drawn.map(({ letter, line }) => (
          <line key={letter} {...line} />
        ))}
      </svg>
      {drawn.map(({ letter, place, opacity }) => (
        <span key={letter} style={{ ...place, opacity }}>
          {letter}
        </span>
      ))}
    </div>
  );
}
