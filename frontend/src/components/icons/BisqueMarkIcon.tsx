import type { CSSProperties, SVGProps } from "react";

import { cn } from "@/lib/utils";

/** BisQue's mark. As a row's icon it `moves`: it takes the weight of the icons around it, and its wave rises. */
export function BisqueMarkIcon({ moves = false, className, ...props }: SVGProps<SVGSVGElement> & { moves?: boolean }) {
  return (
    <svg
      xmlns="http://www.w3.org/2000/svg"
      viewBox="0 0 128 128"
      fill="none"
      aria-hidden="true"
      className={cn(moves && "meridian-icon", className)}
      {...props}
    >
      <g stroke="currentColor" strokeWidth={moves ? 32 / 3 : 8} strokeLinecap="round" strokeLinejoin="round">
        <path d="M20 32V64A44 44 0 0 0 108 64V32" />
        <path
          className={moves ? "meridian-icon-part" : undefined}
          style={moves ? ({ "--icon-to": "translateY(-10px)" } as CSSProperties) : undefined}
          d="M34 58A16 16 0 0 1 64 48A16 16 0 0 0 94 58"
        />
      </g>
    </svg>
  );
}
