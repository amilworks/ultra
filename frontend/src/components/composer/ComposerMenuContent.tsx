import type { ComponentProps } from "react";

import { DropdownMenuContent } from "@/components/ui/dropdown-menu";
import { cn } from "@/lib/utils";

/** Shared placement and surface for Attach, Workflow, and Intelligence. */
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
