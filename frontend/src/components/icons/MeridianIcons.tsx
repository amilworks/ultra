import { useId, type CSSProperties, type SVGProps } from "react";

import { cn } from "@/lib/utils";

/* The Meridian symbol set — small instrument drawings, not illustrations.
   Stroke-only, currentColor, one weight, so every mark survives being stamped
   at 16px in a single colour. Both are RESERVED — defined so the next surface
   that needs them uses these instead of inventing new marks, deliberately
   unwired until then:

     Reticle  — a fiducial cross in an aperture: alignment, calibration,
                "measured against". (It briefly served as the app mark; the
                brand stays on the BisQue glyph by decision — the product's
                lineage outranks the language's own iconography.)
     Transit  — a crossing of the reference line: checkpoints, run
                milestones, timestamps.

   The third symbol, the point of light, is not an icon — it is drawn with
   --accent-live (see .running-status-point and MeridianField). */

export function ReticleIcon(props: SVGProps<SVGSVGElement>) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.5}
      strokeLinecap="round"
      aria-hidden="true"
      {...props}
    >
      {/* Ticks deliberately cross the rim — a fiducial is drawn through its
          aperture, not butted against it. */}
      <circle cx="12" cy="12" r="7.4" />
      <path d="M12 1.6v6.4M12 16v6.4M1.6 12H8M16 12h6.4" />
      <circle cx="12" cy="12" r="1.3" fill="currentColor" stroke="none" />
    </svg>
  );
}

export function TransitIcon(props: SVGProps<SVGSVGElement>) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.5}
      strokeLinecap="round"
      aria-hidden="true"
      {...props}
    >
      <path d="M12 3v18" />
      <path d="M9 6h6M9 18h6" opacity={0.45} />
      <path d="M6 12h12" strokeWidth={1.8} />
      <circle cx="12" cy="12" r="1.5" fill="currentColor" stroke="none" />
    </svg>
  );
}

/* The icons of the sidebar. Every one is drawn on the same grid: 24 units, corners of 2.5, and Lucide's own
   stroke, so they stand beside Lucide's in the rest of the app. And every one has two poses. At rest it is
   whole. While its button is pointed at, or reached with the keyboard, one part does what the place does: a
   sheet rises from the folder, a line is written, the slices part. The move is a transition between the two,
   so it can be left half way, and it comes home the way it went. The CSS is .meridian-icon in styles.css. */

type Part = Pick<SVGProps<SVGElement>, "className" | "pathLength" | "strokeDasharray"> & { style: CSSProperties };

const part = (pose: Record<`--icon-${string}`, string | number>, origin?: string): Part => ({
  className: "meridian-icon-part",
  style: { ...pose, transformOrigin: origin } as CSSProperties,
});

/** A part that goes somewhere and stays while it is pointed at. */
const moves = (to: string, origin?: string): Part => part({ "--icon-to": to }, origin);

/** A line that gets written. `rest` is how much of it is there already, from 0 to 1. */
const writes = ({ rest = 0, after = 0 }: { rest?: number; after?: number } = {}): Part => ({
  // The dash is as long as the line. Half a line further back, its round end does not show either.
  ...part({ "--icon-unwritten": rest === 0 ? 1.5 : 1 - rest, "--icon-after": `${after}ms` }),
  pathLength: 1,
  strokeDasharray: "1 2",
});

/** A part that is not there at rest. It arrives from `from`. */
const arrives = (from: string): Part => part({ "--icon-from": from, "--icon-shown": 0 });

function Icon({ name, className, children, ...props }: SVGProps<SVGSVGElement> & { name: string }) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={2}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      data-meridian-icon={name}
      className={cn("meridian-icon", className)}
      {...props}
    >
      {children}
    </svg>
  );
}

/** The plus turns a quarter. */
export function MeridianNewChatIcon(props: SVGProps<SVGSVGElement>) {
  return (
    <Icon name="new-chat" {...props}>
      <path d="M20 12.25V15a2.5 2.5 0 0 1-2.5 2.5H9.75L5.2 20.7A.75.75 0 0 1 4 20.1V7a2.5 2.5 0 0 1 2.5-2.5h5.25" />
      <path {...moves("rotate(90deg)", "18px 6px")} d="M18 2.75v6.5M14.75 6h6.5" />
    </Icon>
  );
}

/** A sheet rises out of the folder. */
export function MeridianFolderIcon(props: SVGProps<SVGSVGElement>) {
  const behind = useId();
  return (
    <Icon name="folder" {...props}>
      {/* The sheet is seen only above the folder's edge, so at rest it is behind it. */}
      <clipPath id={behind}>
        <path d="M0-4h24V8H0Z" />
      </clipPath>
      <g clipPath={`url("#${behind}")`}>
        <path {...moves("translateY(-5.6px)")} d="M12.5 14.5V10a1 1 0 0 1 1-1H17a1 1 0 0 1 1 1v4.5" />
      </g>
      <path d="M5.5 20h13a2.5 2.5 0 0 0 2.5-2.5v-7A2.5 2.5 0 0 0 18.5 8h-6.9a2 2 0 0 1-1.66-.9l-.98-1.45a2 2 0 0 0-1.66-.9H5.5A2.5 2.5 0 0 0 3 7.25V17.5A2.5 2.5 0 0 0 5.5 20Z" />
    </Icon>
  );
}

/** Two more lines are written, one after the other. */
export function MeridianNotesIcon(props: SVGProps<SVGSVGElement>) {
  return (
    <Icon name="notes" {...props}>
      <rect x="4" y="3" width="16" height="18" rx="2.5" />
      <path d="M8.5 3v18M12.5 8H16" />
      <path {...writes()} d="M12.5 12H16" />
      <path {...writes({ after: 80 })} d="M12.5 16H14" />
    </Icon>
  );
}

/** A loss curve. It runs on and settles. */
export function MeridianTrainingIcon(props: SVGProps<SVGSVGElement>) {
  return (
    <Icon name="training" {...props}>
      <path d="M4 4v13.5A2.5 2.5 0 0 0 6.5 20H20.5" />
      <path d="M8.25 4.5C8.75 10.75 11.5 14 16.75 14" />
      {/* The point goes where the line goes, at the same pace, so it stays at the line's end. */}
      <path {...writes({ rest: 0.01 })} d="M16.75 14h2.75" />
      <circle {...moves("translateX(2.75px)")} cx="16.75" cy="14" r="2" fill="currentColor" stroke="none" />
    </Icon>
  );
}

/** Someone steps up. */
export function MeridianAdminIcon(props: SVGProps<SVGSVGElement>) {
  return (
    <Icon name="admin" {...props}>
      <path d="M12 2.75l6.95 2.35A1.55 1.55 0 0 1 20 6.57V12c0 4.6-3.2 7.6-8 9.25C7.2 19.6 4 16.6 4 12V6.57A1.55 1.55 0 0 1 5.05 5.1Z" />
      <g {...arrives("translateY(3px)")}>
        <circle cx="12" cy="9.25" r="1.9" />
        <path d="M8.4 15.9a3.85 3.85 0 0 1 7.2 0" />
      </g>
    </Icon>
  );
}

/** The slices part. */
export function MeridianLensIcon(props: SVGProps<SVGSVGElement>) {
  return (
    <Icon name="lens" {...props}>
      <path
        {...moves("translateY(-1.5px)")}
        d="M11.15 3.28a1.9 1.9 0 0 1 1.7 0l7.3 3.65a.75.75 0 0 1 0 1.34l-7.3 3.65a1.9 1.9 0 0 1-1.7 0l-7.3-3.65a.75.75 0 0 1 0-1.34Z"
      />
      <path d="M3.5 12.2l7.65 3.8a1.9 1.9 0 0 0 1.7 0l7.65-3.8" />
      <path {...moves("translateY(1.25px)")} d="M3.5 16.6l7.65 3.8a1.9 1.9 0 0 0 1.7 0l7.65-3.8" />
    </Icon>
  );
}

/** The two halves close on each other. */
export function MeridianLinkIcon(props: SVGProps<SVGSVGElement>) {
  return (
    <Icon name="link" {...props}>
      <path {...moves("translateX(1.75px)")} d="M8 16.5H6.75a4.5 4.5 0 0 1 0-9H8" />
      <path {...moves("translateX(-1.75px)")} d="M16 7.5h1.25a4.5 4.5 0 0 1 0 9H16" />
      <path d="M9 12h6" />
    </Icon>
  );
}

/** The picture behind comes further out. */
export function MeridianImagesIcon(props: SVGProps<SVGSVGElement>) {
  return (
    <Icon name="images" {...props}>
      <path {...moves("translate(1.25px, -1.25px)")} d="M8.5 3.5H18A2.5 2.5 0 0 1 20.5 6v9.5" />
      <rect x="3.5" y="7" width="13.5" height="13.5" rx="2.5" />
      <path d="M4 17.4l3-3a1.7 1.7 0 0 1 2.4 0l5.7 5.7" />
    </Icon>
  );
}

/** One layer becomes two. */
export function MeridianDatasetsIcon(props: SVGProps<SVGSVGElement>) {
  const layer = "M4 12c0 1.66 3.58 3 8 3s8-1.34 8-3";
  return (
    <Icon name="datasets" {...props}>
      <ellipse cx="12" cy="6" rx="8" ry="3" />
      <path d="M4 6v12c0 1.66 3.58 3 8 3s8-1.34 8-3V6" />
      <path {...moves("translateY(-2px)")} d={layer} />
      <path {...moves("translateY(2px)")} d={layer} />
    </Icon>
  );
}

/** Two columns become three. */
export function MeridianTablesIcon(props: SVGProps<SVGSVGElement>) {
  return (
    <Icon name="tables" {...props}>
      <rect x="4" y="4" width="16" height="16" rx="2.5" />
      <path d="M4 9.5h16" />
      <path {...moves("translateX(-2.67px)")} d="M12 9.5V20" />
      <path {...moves("translateX(2.67px)")} d="M12 9.5V20" />
    </Icon>
  );
}

/** What was said runs to the end of its line. */
export function MeridianRecentsIcon(props: SVGProps<SVGSVGElement>) {
  return (
    <Icon name="recents" {...props}>
      <path d="M4 7a2.5 2.5 0 0 1 2.5-2.5h11A2.5 2.5 0 0 1 20 7v8a2.5 2.5 0 0 1-2.5 2.5H9.75L5.2 20.7A.75.75 0 0 1 4 20.1Z" />
      <path {...writes({ rest: 0.35 })} d="M8.5 11h7" />
    </Icon>
  );
}

/** The edge of the sidebar leans the way it will go. */
export function MeridianSidebarIcon({ closes = false, ...props }: SVGProps<SVGSVGElement> & { closes?: boolean }) {
  return (
    <Icon name="sidebar" {...props}>
      <rect x="4" y="4" width="16" height="16" rx="2.5" />
      <path {...moves(closes ? "translateX(-2px)" : "translateX(2px)")} d="M9.75 4v16" />
    </Icon>
  );
}

/** Lucide's gear, which turns by one tooth. */
export function MeridianSettingsIcon(props: SVGProps<SVGSVGElement>) {
  return (
    <Icon name="settings" {...props}>
      <path
        {...moves("rotate(60deg)")}
        d="M9.671 4.136a2.34 2.34 0 0 1 4.659 0 2.34 2.34 0 0 0 3.319 1.915 2.34 2.34 0 0 1 2.33 4.033 2.34 2.34 0 0 0 0 3.831 2.34 2.34 0 0 1-2.33 4.033 2.34 2.34 0 0 0-3.319 1.915 2.34 2.34 0 0 1-4.659 0 2.34 2.34 0 0 0-3.32-1.915 2.34 2.34 0 0 1-2.33-4.033 2.34 2.34 0 0 0 0-3.831A2.34 2.34 0 0 1 6.35 6.051a2.34 2.34 0 0 0 3.319-1.915"
      />
      <circle cx="12" cy="12" r="3" />
    </Icon>
  );
}
