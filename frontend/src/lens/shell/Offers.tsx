/** What can be done with the picture as a whole. A right click on it offers this, and so does a button in
 * the toolbar. */
import {
  Copy,
  Crosshair,
  Download,
  Film,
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
import { plansFor } from "../model/video";
import { fit } from "../session/commands";
import type { Reader } from "../session/readings";
import type { LensSession } from "../session/session";
import { useStore } from "../store";
import { useLens } from "./context";
import type { Fullscreen } from "./fullscreen";
import { pictureOf } from "./picture";
import { PREVIOUS } from "./StageProblem";

/** What is the same wherever the menu opens. */
export interface Offered {
  name: string;
  /** Where the original can be loaded. `null` as long as it is not known which file it is. */
  downloadUrl: string | null;
  /** Whether it is a folder, which is loaded as one ZIP file. */
  isFolder: boolean;
  fullscreen: Fullscreen;
  /** `null` if this browser cannot make videos. */
  onVideo: (() => void) | null;
  onKeys: () => void;
  /** `null` if there is no other viewer for the file. */
  onUsePrevious: (() => void) | null;
  previousName?: string;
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

const UNFINISHED = "before the picture was complete. Parts of it may be blurred.";

/** Whether three channels can be the three parts of a colour. In a stack with more than 8 bits
 * they are stains. */
const canBeColor = ({ opened, isRgb, isLabels, hasDepth }: LensFile): boolean =>
  !isRgb &&
  !isLabels &&
  opened.info.channels.length === 3 &&
  (opened.dataType === "uint8" || !hasDepth);

export function Offers(props: OffersProps) {
  const { session, stage, read, name, downloadUrl, isFolder } = props;
  const { fullscreen, onVideo, onKeys, onUsePrevious } = props;
  const { Item, CheckboxItem, Separator } = props.lines;
  const { controller, picture: image } = useLens();
  const { file } = session;
  const isMeasuring = useStore(session.state, (state) => state.isMeasuring);
  const hasSlices = useStore(session.state, (state) => state.view !== "volume");
  const canMove = useStore(session.state, (state) => plansFor(file, state).length > 0);

  const fail = (what: string) => {
    // Who has gone on to another file does not wait for it any longer.
    if (!session.isClosed) showErrorToast(`Couldn’t ${what}. Try again.`);
  };
  const copyPlace = async (read: Reader) => {
    // It begins before the menu closes, so that what is being read ahead goes on loading.
    const end = new AbortController();
    const reading = inTime(read(end.signal), COPY_MS).finally(() => end.abort());
    const line = reading.then((values) => copiedText(file, values, image));
    // Nobody sees a clipboard, and the menu has closed.
    if (await copyTextToClipboard(line)) showActionToast("Position copied");
    else fail("copy the position");
  };
  const copyPicture = async () => {
    const picture = pictureOf(session, stage, image);
    if (!(await copyBlobToClipboard(picture.then(({ blob }) => blob)))) {
      return fail("copy the picture");
    }
    const { isUnfinished } = await picture;
    showActionToast(isUnfinished ? `Copied ${UNFINISHED}` : "Picture copied");
  };
  const save = async () => {
    try {
      const { blob, name: part, isUnfinished } = await pictureOf(session, stage, image);
      downloadBlob(blob, `${exportFileStem(name)}-${part}.png`);
      if (isUnfinished) showActionToast(`Saved ${UNFINISHED}`);
    } catch {
      fail("save the picture");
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
        <Item onSelect={() => void copyPlace(read)}>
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
      {onVideo && canMove ? (
        <Item onSelect={() => props.onNext(onVideo)}>
          <Film aria-hidden="true" />
          Save video
        </Item>
      ) : null}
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
          Use {props.previousName ?? PREVIOUS}
        </Item>
      ) : null}
    </>
  );
}
