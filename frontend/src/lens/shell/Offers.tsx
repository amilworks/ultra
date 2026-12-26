/** What can be done with the picture as a whole. A right click on it offers this, and so does a button in
 * the toolbar. */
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
import type {
  ContextMenuCheckboxItem,
  ContextMenuItem,
  ContextMenuSeparator,
} from "@/components/ui/context-menu";
import type {
  DropdownMenuCheckboxItem,
  DropdownMenuItem,
  DropdownMenuSeparator,
} from "@/components/ui/dropdown-menu";
import {
  canCopyImageToClipboard,
  copyBlobToClipboard,
  copyTextToClipboard,
  downloadBlob,
  downloadFromUrl,
  exportFileStem,
} from "@/components/viewer/captureView";
import { showActionToast, showErrorToast } from "@/lib/toast";
import { inTime } from "../engine/http";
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

/** What is the same wherever the menu opens. */
export interface Offered {
  name: string;
  /** Where the original can be loaded. `null` as long as it is not known which file it is. */
  downloadUrl: string | null;
  /** Whether it is a folder, which is loaded as one ZIP file. */
  isFolder: boolean;
  fullscreen: Fullscreen;
  onKeys: () => void;
  /** `null` if there is no other viewer for the file. */
  onUsePrevious: (() => void) | null;
}

/** The lines of a menu. Each kind of menu has its own, and they look the same. */
export interface Lines {
  Item: typeof ContextMenuItem | typeof DropdownMenuItem;
  CheckboxItem: typeof ContextMenuCheckboxItem | typeof DropdownMenuCheckboxItem;
  Separator: typeof ContextMenuSeparator | typeof DropdownMenuSeparator;
}

interface OffersProps extends Offered {
  lines: Lines;
  session: LensSession;
  /** What a picture is taken of. */
  stage: Element;
  /** Reads what is in the data at the place that was pressed. `null` where there is none. */
  read: Reader | null;
  /** Does something once the menu has given the focus back. */
  onNext: (action: () => void) => void;
}

/** So long a copy waits for the values. After that it might take the place of something else. */
const COPY_MS = 10_000;

/** Whether three channels can be the three parts of a colour. In a stack with more than 8 bits
 * they are stains. */
const canBeColor = ({ opened, isRgb, isLabels, hasDepth }: LensFile): boolean =>
  !isRgb &&
  !isLabels &&
  opened.info.channels.length === 3 &&
  (opened.dataType === "uint8" || !hasDepth);

export function Offers(props: OffersProps) {
  const { session, stage, read, name, downloadUrl, isFolder } = props;
  const { fullscreen, onKeys, onUsePrevious } = props;
  const { Item, CheckboxItem, Separator } = props.lines;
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
      <Item onSelect={() => fit(session)}>
        <Maximize aria-hidden="true" />
        Fit image to view
      </Item>
      {hasSlices ? (
        <CheckboxItem
          checked={isMeasuring}
          onCheckedChange={(isOn) => session.apply(setMeasuring(isOn))}
        >
          <Ruler aria-hidden="true" />
          Measure
        </CheckboxItem>
      ) : null}
      <Separator />
      {read ? (
        <Item onSelect={() => copyPlace(read)}>
          <Crosshair aria-hidden="true" />
          Copy position and value
        </Item>
      ) : null}
      {canCopyImageToClipboard() ? (
        <Item onSelect={() => void copyPicture()}>
          <Copy aria-hidden="true" />
          Copy picture
        </Item>
      ) : null}
      <Item onSelect={() => void save()}>
        <ImageDown aria-hidden="true" />
        Save picture
      </Item>
      {downloadUrl ? (
        <Item onSelect={() => downloadFromUrl(downloadUrl, name)}>
          <Download aria-hidden="true" />
          {isFolder ? "Download as zip" : "Download original"}
        </Item>
      ) : null}
      <Separator />
      {file.isRgb ? (
        <Item onSelect={() => controller.setMeaning("intensity")}>
          <Layers aria-hidden="true" />
          Show as channels
        </Item>
      ) : null}
      {canBeColor(file) ? (
        <Item onSelect={() => controller.setMeaning("rgb")}>
          <Palette aria-hidden="true" />
          Show as a color picture
        </Item>
      ) : null}
      <Item onSelect={fullscreen.toggle}>
        <FullscreenIcon aria-hidden="true" />
        {fullscreen.isOn ? "Exit full screen" : "Full screen"}
      </Item>
      {window.matchMedia("(pointer: coarse)").matches ? null : (
        <Item onSelect={() => props.onNext(onKeys)}>
          <Keyboard aria-hidden="true" />
          Keys
        </Item>
      )}
      {onUsePrevious ? (
        <Item onSelect={() => props.onNext(onUsePrevious)}>
          <History aria-hidden="true" />
          Use the previous viewer
        </Item>
      ) : null}
    </>
  );
}
