/** The pictures of a file. They take the hand, and what lies on them says what is seen. */
import {
  useEffect,
  useMemo,
  useRef,
  useState,
  type MouseEvent,
  type PointerEvent,
} from "react";
import { focusCameFromKeyboard } from "@/lib/focusSource";
import type { Vec2 } from "../../engine/protocol";
import type { Tile } from "../../model/layout";
import type { LensSession } from "../../session/session";
import { useStore, useWhole } from "../../store";
import { useLens } from "../context";
import { Hand, type Under } from "./hand";
import { pixelOf, useContrastKey, useSqueeze } from "./listeners";
import { Picture } from "./Picture";
import { cornersPath } from "./shapes";

interface PicturesProps {
  session: LensSession;
  showsPanel: boolean;
  /** Whether the menu around the stage is open. */
  isMenuOpen: boolean;
}

/** What the pointer looks like. */
const cursorOn = (under: Under, isMeasuring: boolean): string | undefined => {
  if (under === "volume") return "grab";
  if (under === "held") return "grabbing";
  if (isMeasuring) return "crosshair";
  return under === "middle" ? "move" : undefined;
};

const tileUnder = (target: EventTarget): HTMLElement | null =>
  target instanceof Element ? target.closest<HTMLElement>("[data-tile]") : null;

export function Pictures({ session, showsPanel, isMenuOpen }: PicturesProps) {
  const { say } = useLens();
  const tiles = useWhole(session.tiles);
  const hand = useMemo(() => new Hand(session, say), [session, say]);
  const under = useWhole(hand.under);
  const isMeasuring = useStore(session.state, (state) => state.isMeasuring);
  const [element, setElement] = useState<HTMLElement | null>(null);
  /** The tile that has the focus, and whether that came by keyboard. */
  const [focus, setFocus] = useState<{ id: Tile["id"]; isByKeyboard: boolean } | null>(null);
  /** Where a mouse is. */
  const mouse = useRef<Vec2 | null>(null);
  useContrastKey(hand);
  useSqueeze(element, hand);
  // The finger that has opened it by resting is still there.
  useEffect(() => {
    if (isMenuOpen) hand.letGo();
  }, [isMenuOpen, hand]);

  const takeFocus = (id: Tile["id"]) => {
    const isByKeyboard = focusCameFromKeyboard();
    session.setFocus(id, isByKeyboard);
    setFocus({ id, isByKeyboard });
  };
  const leaveFocus = () => {
    session.setFocus(null);
    setFocus(null);
  };
  // In a low window the volume has no tile. Whoever was on it goes on with the first slice.
  const isLost = focus !== null && !tiles.some(({ id }) => id === focus.id);
  useEffect(() => {
    if (!isLost) return;
    element?.querySelector<HTMLElement>("[data-tile]")?.focus({ preventScroll: true });
  }, [isLost, element]);
  // The next file finds the mouse and the focus where they are.
  useEffect(() => {
    session.setPointer(mouse.current);
    const id = document.activeElement?.closest<HTMLElement>("[data-tile]")?.dataset.tile;
    if (id !== undefined) session.setFocus(Number(id), focusCameFromKeyboard());
  }, [session]);

  const onPointerDown = (event: PointerEvent<HTMLElement>) => {
    const tile = tileUnder(event.target);
    if (tile) {
      tile.focus({ preventScroll: true });
      setFocus({ id: Number(tile.dataset.tile), isByKeyboard: false });
    }
    hand.goDown(event, pixelOf(event));
    if (event.button === 0) event.currentTarget.setPointerCapture(event.pointerId);
    // The menu around the stage opens under a finger that rests.
    if (hand.isMeasuringByFinger) event.stopPropagation();
  };
  const onPointerMove = (event: PointerEvent<HTMLElement>) => {
    const at = pixelOf(event);
    if (event.pointerType !== "touch") mouse.current = at;
    hand.move(event, at);
  };
  const onPointerLeave = () => {
    mouse.current = null;
    session.setPointer(null);
  };
  const onContextMenu = (event: MouseEvent) => {
    if (!hand.isMeasuringByFinger) return;
    event.preventDefault();
    event.stopPropagation();
  };

  return (
    <div
      ref={setElement}
      className="lens-pictures"
      style={{ cursor: cursorOn(under, isMeasuring) }}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={(event) => hand.goUp(event, pixelOf(event))}
      onPointerCancel={(event) => hand.lose(event)}
      onLostPointerCapture={(event) => hand.lose(event)}
      onPointerLeave={onPointerLeave}
      onWheel={(event) => hand.turnWheel(event, pixelOf(event))}
      onContextMenu={onContextMenu}
      // A browser would imitate a mouse now, which takes the focus out of a menu that has opened.
      onTouchEnd={(event) => event.cancelable && event.preventDefault()}
    >
      {tiles.map((tile, place) => (
        <Picture
          key={tile.id}
          session={session}
          tile={tile}
          isFirst={place === 0}
          isFocused={focus?.id === tile.id && focus.isByKeyboard}
          showsPanel={showsPanel}
          onFocus={() => takeFocus(tile.id)}
          onBlur={leaveFocus}
        />
      ))}
      <svg className="lens-corners" aria-hidden="true">
        <path d={cornersPath(tiles)} />
      </svg>
    </div>
  );
}
