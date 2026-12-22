import { useId, useState, type ReactNode } from "react";
import { ChevronRight } from "lucide-react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

/** Something to read if you want it. The chevron turns down while it is open. */
export function Fold({
  title,
  note,
  open: controlledOpen,
  defaultOpen = false,
  onOpenChange,
  className,
  children,
}: {
  title: ReactNode;
  /** A count or a date, said without opening it. */
  note?: ReactNode;
  open?: boolean;
  defaultOpen?: boolean;
  onOpenChange?: (open: boolean) => void;
  className?: string;
  children: ReactNode;
}) {
  const [ownOpen, setOwnOpen] = useState(defaultOpen);
  const open = controlledOpen ?? ownOpen;
  const contentId = useId();
  return (
    <div className={cn("min-w-0", className)}>
      {/* The chevron stands on the gutter; the button's own padding hangs outside it. */}
      <Button
        type="button"
        variant="ghost"
        className="-ml-3 max-w-full gap-1 pl-2"
        aria-expanded={open}
        aria-controls={contentId}
        onClick={() => {
          setOwnOpen(!open);
          onOpenChange?.(!open);
        }}
      >
        <ChevronRight
          aria-hidden
          className={cn(
            "text-ink-secondary transition-transform duration-(--motion-geometry) motion-reduce:transition-none",
            open && "rotate-90",
          )}
        />
        {title}
        {note ? <span className="truncate text-small text-muted-foreground">{note}</span> : null}
      </Button>
      {open ? (
        <div id={contentId} className="grid gap-3 pt-2 pb-4">
          {children}
        </div>
      ) : null}
    </div>
  );
}
