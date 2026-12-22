import type { ComponentProps, ReactNode } from "react";
import { ChevronRight } from "lucide-react";

import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

type MountedFoldProps = {
  /** The one line you see. */
  summary: ReactNode;
  children: ReactNode;
  className?: string;
};

/* One quiet line that opens. The body stays mounted while it is shut: the live stream has a single
   consumer inside one, and the browser can still find text in it. */
export function MountedFold({ summary, children, className }: MountedFoldProps) {
  return (
    <details className={cn("chat-fold", className)}>
      <summary>
        <ChevronRight className="size-4 shrink-0" aria-hidden="true" />
        {summary}
      </summary>
      <div className="chat-fold-body">{children}</div>
    </details>
  );
}

/* The same line as a button, for a body that is mounted only once it opens. */
export function FoldButton({
  open,
  children,
  className,
  ...props
}: ComponentProps<typeof Button> & { open: boolean }) {
  return (
    <Button
      type="button"
      size="sm"
      variant="ghost"
      aria-expanded={open}
      className={cn("-ml-3 gap-1 self-start pl-2 text-muted-foreground", className)}
      {...props}
    >
      <ChevronRight
        aria-hidden="true"
        className={cn("transition-transform duration-(--motion-geometry)", open && "rotate-90")}
      />
      {children}
    </Button>
  );
}
