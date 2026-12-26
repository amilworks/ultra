/** The wells as they lie on the plate. The open one is marked. Those that hold a picture can be
 * pressed. */
import { useEffect, useRef, type CSSProperties, type KeyboardEvent } from "react";
import { cn } from "@/lib/utils";
import { wellAtEnd, wellName, wellToward, type Plate } from "../../model/plate";
import "./wells.css";

/** The most that a well measures from one to the next, and what all of a row have at least
 * (`wells.css`). */
const PITCH = 28;
const ROOM = 296;
/** A smaller well could not be told from the ones beside it. */
const LEAST = 3;
/** How much a letter of a name needs, and the space to the next name. */
const LETTER = 6.5;
const SPACE = 4;
/** Where not all names have room, there is one at every so many wells. */
const EVERY = [1, 2, 3, 4, 6, 8, 12, 24, 48];
const LINE = 11;

/** Rows down and columns to the right. */
const ARROWS: Record<string, readonly [number, number]> = {
  ArrowLeft: [0, -1],
  ArrowRight: [0, 1],
  ArrowUp: [-1, 0],
  ArrowDown: [1, 0],
};

/** Whether there is a map at all. A list of places may have hundreds of them in one row. A map with
 * as many rows would also hold up the page. */
export const hasMap = ({ rows, columns }: Plate): boolean =>
  ROOM / Math.max(rows.length, columns.length) >= LEAST;

const longest = (names: string[]) => Math.max(1, ...names.map((name) => name.length));

/** The well under a pointer. */
const wellAt = ({ target }: { target: EventTarget }): string | null =>
  (target as Element).closest<HTMLElement>("[data-well]")?.dataset.well ?? null;

export function WellMap({ plate, open, onOpen, onPoint, takesNext }: {
  plate: Plate;
  /** The path of the well that is marked. */
  open: string;
  onOpen: (well: string) => void;
  onPoint: (well: string | null) => void;
  /** Whether a key that is held goes on. */
  takesNext: () => boolean;
}) {
  const { rows, columns, wells } = plate;
  const grid = useRef<HTMLDivElement>(null);
  const held = new Set(wells);
  const [openRow, openColumn] = open.split("/");
  const pitch = Math.min(PITCH, Math.floor(ROOM / columns.length));
  const everyFor = (room: number) =>
    EVERY.find((every) => every * pitch >= room) ?? EVERY[EVERY.length - 1];
  const everyColumn = everyFor(LETTER * longest(columns) + SPACE);
  const everyRow = everyFor(LINE);

  const wellFor = (key: string): string | null => {
    if (key in ARROWS) return wellToward(plate, open, ARROWS[key]);
    if (key === "Home") return wellAtEnd(plate, open, "first");
    if (key === "End") return wellAtEnd(plate, open, "last");
    return null;
  };
  const onKeyDown = (event: KeyboardEvent) => {
    if (event.shiftKey || event.metaKey || event.ctrlKey || event.altKey) return;
    if (!(event.key in ARROWS) && event.key !== "Home" && event.key !== "End") return;
    event.preventDefault();
    const well = event.repeat && !takesNext() ? null : wellFor(event.key);
    if (well !== null) onOpen(well);
  };
  // The focus goes along with the open well, whoever has opened it.
  useEffect(() => {
    if (!grid.current?.contains(document.activeElement)) return;
    const cell = grid.current.querySelector<HTMLElement>('[aria-selected="true"]');
    cell?.focus({ preventScroll: true });
  }, [open]);
  return (
    <div className="lens-wells">
      <div
        ref={grid}
        role="grid"
        aria-label="Wells"
        className="lens-wells-plate"
        style={{ "--columns": columns.length, "--names": `${longest(rows)}ch` } as CSSProperties}
        onKeyDown={onKeyDown}
        onPointerOver={(event) => onPoint(wellAt(event))}
        onPointerLeave={() => onPoint(null)}
        onClick={(event) => {
          const well = wellAt(event);
          if (well !== null && held.has(well)) onOpen(well);
        }}
      >
        <div role="row">
          <span role="presentation" />
          {columns.map((column, index) => (
            <span
              key={column}
              role="columnheader"
              aria-label={column}
              className={cn("lens-wells-name", column === openColumn && "is-open")}
            >
              {index % everyColumn === 0 ? column : null}
            </span>
          ))}
        </div>
        {rows.map((row, index) => (
          <div key={row} role="row">
            <span
              role="rowheader"
              aria-label={row}
              className={cn("lens-wells-name is-row", row === openRow && "is-open")}
            >
              {index % everyRow === 0 ? row : null}
            </span>
            {columns.map((column) => {
              const well = `${row}/${column}`;
              const holds = held.has(well);
              return (
                <span
                  key={column}
                  role="gridcell"
                  data-well={well}
                  data-holds={holds || undefined}
                  aria-label={holds ? wellName(well) : `${wellName(well)}, no picture`}
                  aria-selected={holds ? well === open : undefined}
                  aria-disabled={!holds || undefined}
                  tabIndex={well === open ? 0 : -1}
                  className="lens-well"
                />
              );
            })}
          </div>
        ))}
      </div>
    </div>
  );
}
