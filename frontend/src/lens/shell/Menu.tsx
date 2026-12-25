/** What a right click, a long press or the menu key on the picture offers. */
import { useRef, useState, type MouseEvent, type ReactElement } from "react";
import {
  Copy,
  Crosshair,
  Download,
  History,
  ImageDown,
  Keyboard,
  Layers,
  Maximize,
  Maximize2,
  Minimize2,
  Palette,
  Ruler,
} from "lucide-react";
import {
  ContextMenu,
  ContextMenuCheckboxItem,
  ContextMenuContent,
  ContextMenuItem,
  ContextMenuSeparator,
  ContextMenuTrigger,
} from "@/components/ui/context-menu";
import {
  canCopyImageToClipboard,
  copyBlobToClipboard,
  copyTextToClipboard,
  downloadBlob,
  downloadFromUrl,
  exportFileStem,
} from "@/components/viewer/captureView";
import { focusCameFromKeyboard } from "@/lib/focusSource";
import { showActionToast, showErrorToast } from "@/lib/toast";
import { inTime } from "../engine/http";
import { middleOf } from "../model/layout";
import { copiedText } from "../model/reading";
import type { LensFile } from "../model/source";
import { setMeasuring } from "../model/state";
import { fit } from "../session/commands";
import type { Reader } from "../session/readings";
import type { LensSession } from "../session/session";
import { useStore } from "../store";
import { useLens } from "./context";
import type { Fullscreen } from "./fullscreen";
import { pictureOf, type StagePicture } from "./picture";
import { pixelOf } from "./stage/listeners";

export interface MenuProps {
  /** The open file. Without one there is no menu. */
  session: LensSession | null;
  name: string;
  /** Where the original can be loaded. `null` if it is not one file. */
  downloadUrl: string | null;
  fullscreen: Fullscreen;
  onKeys: () => void;
  /** `null` if there is no other viewer for the file. */
  onUsePrevious: (() => void) | null;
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

/** So long a copy waits for the values. After that it might take the place of something else. */
const COPY_MS = 10_000;

/** A button on the picture has no menu. */
const isOnButton = ({ target }: MouseEvent): boolean =>
  (target as Element).closest("button, a") !== null;

export function Menu({ session, onClosed, children, ...offers }: MenuProps) {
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
          <Offers {...offers} {...press} onNext={(action) => (next.current = action)} />
        </ContextMenuContent>
      ) : null}
    </ContextMenu>
  );
}

interface OffersProps extends Omit<MenuProps, "session" | "onClosed" | "children">, Press {
  onNext: (action: () => void) => void;
}

/** Whether three channels can be the three parts of a colour. In a stack with more than 8 bits
 * they are stains. */
const canBeColor = ({ opened, isRgb, isLabels, hasDepth }: LensFile): boolean =>
  !isRgb &&
  !isLabels &&
  opened.info.channels.length === 3 &&
  (opened.dataType === "uint8" || !hasDepth);

function Offers(props: OffersProps) {
  const { session, stage, read, name, downloadUrl, fullscreen, onKeys, onUsePrevious } = props;
  const { controller, say, picture: image } = useLens();
  const { file } = session;
  const isMeasuring = useStore(session.state, (state) => state.isMeasuring);
  const hasSlices = useStore(session.state, (state) => state.view !== "volume");

  /** Returns whether it has worked. */
  const copy = async (copying: Promise<boolean>, what: string): Promise<boolean> => {
    const isCopied = await copying;
    if (isCopied) say("Copied");
    else if (!session.isClosed) showErrorToast(`Couldn’t copy the ${what}. Try again.`);
    return isCopied;
  };
  const copyPlace = (read: Reader) => {
    // It begins before the menu closes, so that what is being read ahead goes on loading.
    const end = new AbortController();
    const reading = inTime(read(end.signal), COPY_MS).finally(() => end.abort());
    const line = reading.then((values) => copiedText(file, values));
    void copy(copyTextToClipboard(line), "position");
  };
  const warn = (what: string, { isUnfinished }: StagePicture) => {
    if (!isUnfinished) return;
    showActionToast(`${what} before the picture was complete. Parts of it may be blurred.`);
  };
  const copyPicture = async () => {
    const picture = pictureOf(session, stage, image);
    const copying = copyBlobToClipboard(picture.then(({ blob }) => blob));
    if (await copy(copying, "picture")) warn("Copied", await picture);
  };
  const save = async () => {
    try {
      const picture = await pictureOf(session, stage, image);
      downloadBlob(picture.blob, `${exportFileStem(name)}-${picture.name}.png`);
      warn("Saved", picture);
    } catch {
      // Who has gone on to another file before the picture was complete does not wait for it.
      if (!session.isClosed) showErrorToast("Couldn’t save the picture. Try again.");
    }
  };
  const FullscreenIcon = fullscreen.isOn ? Minimize2 : Maximize2;
  return (
    <>
      <ContextMenuItem onSelect={() => fit(session)}>
        <Maximize aria-hidden="true" />
        Fit image to view
      </ContextMenuItem>
      {hasSlices ? (
        <ContextMenuCheckboxItem
          checked={isMeasuring}
          onCheckedChange={(isOn) => session.apply(setMeasuring(isOn))}
        >
          <Ruler aria-hidden="true" />
          Measure
        </ContextMenuCheckboxItem>
      ) : null}
      <ContextMenuSeparator />
      {read ? (
        <ContextMenuItem onSelect={() => copyPlace(read)}>
          <Crosshair aria-hidden="true" />
          Copy position and value
        </ContextMenuItem>
      ) : null}
      {canCopyImageToClipboard() ? (
        <ContextMenuItem onSelect={() => void copyPicture()}>
          <Copy aria-hidden="true" />
          Copy picture
        </ContextMenuItem>
      ) : null}
      <ContextMenuItem onSelect={() => void save()}>
        <ImageDown aria-hidden="true" />
        Save picture
      </ContextMenuItem>
      {downloadUrl ? (
        <ContextMenuItem onSelect={() => downloadFromUrl(downloadUrl, name)}>
          <Download aria-hidden="true" />
          Download original
        </ContextMenuItem>
      ) : null}
      <ContextMenuSeparator />
      {file.isRgb ? (
        <ContextMenuItem onSelect={() => controller.setMeaning("intensity")}>
          <Layers aria-hidden="true" />
          Show as channels
        </ContextMenuItem>
      ) : null}
      {canBeColor(file) ? (
        <ContextMenuItem onSelect={() => controller.setMeaning("rgb")}>
          <Palette aria-hidden="true" />
          Show as a color picture
        </ContextMenuItem>
      ) : null}
      <ContextMenuItem onSelect={fullscreen.toggle}>
        <FullscreenIcon aria-hidden="true" />
        {fullscreen.isOn ? "Exit full screen" : "Full screen"}
      </ContextMenuItem>
      {window.matchMedia("(pointer: coarse)").matches ? null : (
        <ContextMenuItem onSelect={() => props.onNext(onKeys)}>
          <Keyboard aria-hidden="true" />
          Keys
        </ContextMenuItem>
      )}
      {onUsePrevious ? (
        <ContextMenuItem onSelect={() => props.onNext(onUsePrevious)}>
          <History aria-hidden="true" />
          Use the previous viewer
        </ContextMenuItem>
      ) : null}
    </>
  );
}
