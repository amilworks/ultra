/** What a right click, a long press or the menu key on the picture offers. */
import { useRef, useState, type MouseEvent, type ReactElement } from "react";
import {
  ContextMenu,
  ContextMenuCheckboxItem,
  ContextMenuContent,
  ContextMenuItem,
  ContextMenuSeparator,
  ContextMenuTrigger,
} from "@/components/ui/context-menu";
import { focusCameFromKeyboard } from "@/lib/focusSource";
import { middleOf } from "../model/layout";
import type { Reader } from "../session/readings";
import type { LensSession } from "../session/session";
import { Offers, type Lines, type Offered } from "./Offers";
import { pixelOf } from "./stage/listeners";

const LINES: Lines = {
  Item: ContextMenuItem,
  CheckboxItem: ContextMenuCheckboxItem,
  Separator: ContextMenuSeparator,
};

export interface MenuProps extends Offered {
  /** The open file. Without one there is no menu. */
  session: LensSession | null;
  /** The menu has closed, and the focus is free. */
  onClosed: () => void;
  /** The stage. */
  children: ReactElement;
}

type Pressed = Pick<MouseEvent, "currentTarget" | "clientX" | "clientY">;

/** The menu as it was opened. */
interface Press {
  session: LensSession;
  stage: Element;
  /** Reads what is in the data at the place. `null` where there is none. */
  read: Reader | null;
}

/** Not every system opens a menu by Shift+F10. */
const openByKey = (tile: Element) => {
  const { left, top, width, height } = tile.getBoundingClientRect();
  tile.dispatchEvent(
    new window.MouseEvent("contextmenu", {
      bubbles: true,
      cancelable: true,
      clientX: left + width / 2,
      clientY: top + height / 2,
    }),
  );
};

/** A button on the picture has no menu. */
const isOnButton = ({ target }: MouseEvent): boolean =>
  (target as Element).closest("button, a") !== null;

export function Menu({ session, onClosed, children, ...offered }: MenuProps) {
  const pressed = useRef<Pressed>({ currentTarget: document.body, clientX: 0, clientY: 0 });
  const [press, setPress] = useState<Press | null>(null);
  /** Ends what is read ahead. */
  const ahead = useRef<AbortController | null>(null);
  /** What has to wait until the menu has given the focus back. */
  const next = useRef<(() => void) | null>(null);

  const remember = ({ currentTarget, clientX, clientY }: MouseEvent) => {
    pressed.current = { currentTarget, clientX, clientY };
  };
  const onOpenChange = (isOpen: boolean) => {
    ahead.current?.abort();
    if (!isOpen || !session) return;
    // Exactly where the reading is taken, or the sample beside it would be copied.
    const tile = focusCameFromKeyboard() ? session.activeTile() : undefined;
    const pixel = tile ? middleOf(tile) : pixelOf(pressed.current);
    const { currentTarget: stage } = pressed.current;
    const read = session.readerAt(pixel);
    // Nearly always the values are there by the time somebody has chosen to copy them.
    ahead.current = new AbortController();
    read?.(ahead.current.signal).catch(() => {});
    setPress({ session, stage, read });
  };

  return (
    <ContextMenu onOpenChange={onOpenChange}>
      <ContextMenuTrigger
        asChild
        disabled={!session}
        onPointerDown={(event) => {
          remember(event);
          // The start of a long press.
          if (event.pointerType !== "mouse" && isOnButton(event)) event.preventDefault();
        }}
        onContextMenu={(event) => {
          if (isOnButton(event)) event.preventDefault();
          // A browser may round this place. It does not round that of the press before it.
          const { clientX: x, clientY: y } = pressed.current;
          const isSame = Math.abs(event.clientX - x) < 1 && Math.abs(event.clientY - y) < 1;
          if (!isSame) remember(event);
        }}
        onKeyDown={(event) => {
          const tile = (event.target as Element).closest("[data-tile]");
          if (event.key !== "F10" || !event.shiftKey || !tile) return;
          event.preventDefault();
          openByKey(tile);
        }}
      >
        {children}
      </ContextMenuTrigger>
      {press && press.session === session ? (
        <ContextMenuContent
          onCloseAutoFocus={(event) => {
            event.preventDefault();
            onClosed();
            next.current?.();
            next.current = null;
          }}
        >
          <Offers
            {...offered}
            {...press}
            lines={LINES}
            onNext={(action) => (next.current = action)}
          />
        </ContextMenuContent>
      ) : null}
    </ContextMenu>
  );
}
