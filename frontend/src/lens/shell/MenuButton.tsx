/** The button that opens the menu of the picture, for everybody who does not think of a right click. */
import { useRef, useState } from "react";
import { Ellipsis } from "lucide-react";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuCheckboxItem,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Tip } from "@/components/ui/tooltip";
import { focusCameFromKeyboard } from "@/lib/focusSource";
import { useLens } from "./context";
import { Offers, type Lines, type Offered } from "./Offers";

const LINES: Lines = {
  Item: DropdownMenuItem,
  CheckboxItem: DropdownMenuCheckboxItem,
  Separator: DropdownMenuSeparator,
};

export interface MenuButtonProps extends Offered {
  /** Gives the focus to the picture. */
  onClosed: () => void;
}

export function MenuButton({ onClosed, ...offered }: MenuButtonProps) {
  const { session, portal } = useLens();
  const [stage, setStage] = useState<Element | null>(null);
  /** What has to wait until the menu has given the focus back. */
  const next = useRef<(() => void) | null>(null);
  const onOpenChange = (isOpen: boolean) => {
    if (isOpen) setStage(portal?.querySelector(".lens-stage") ?? null);
  };
  return (
    <DropdownMenu onOpenChange={onOpenChange}>
      <Tip label="More actions" side="bottom" align="end">
        <DropdownMenuTrigger asChild>
          <Button type="button" variant="ghost" size="icon" aria-label="More actions">
            <Ellipsis aria-hidden="true" />
          </Button>
        </DropdownMenuTrigger>
      </Tip>
      <DropdownMenuContent
        align="end"
        onCloseAutoFocus={(event) => {
          // Who uses keys is back at the button.
          if (!focusCameFromKeyboard()) {
            event.preventDefault();
            onClosed();
          }
          next.current?.();
          next.current = null;
        }}
      >
        {stage ? (
          <Offers
            {...offered}
            lines={LINES}
            session={session}
            stage={stage}
            // Nobody has pressed a place in the data.
            read={null}
            onNext={(action) => (next.current = action)}
          />
        ) : null}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}
