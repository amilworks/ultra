import type { ComponentProps } from "react";

import { DropdownMenuContent } from "@/components/ui/dropdown-menu";
import { cn } from "@/lib/utils";

/** Attach, Workflow and Intelligence open upward from the bar, like the other menus of the composer. */
export function ComposerMenuContent({
  className,
  ...props
}: ComponentProps<typeof DropdownMenuContent>) {
  return (
    <DropdownMenuContent
      side="top"
      sideOffset={8}
      collisionPadding={12}
      className={cn("composer-control-menu", className)}
      {...props}
    />
  );
}
