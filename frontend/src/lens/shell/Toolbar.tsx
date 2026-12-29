/** The views of a file, full screen, and the menu of the picture. */
import type { ReactNode } from "react";
import { Maximize2, Minimize2, PanelRight } from "lucide-react";
import { Button } from "@/components/ui/button";
import { TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Tip } from "@/components/ui/tooltip";
import { ViewerFullscreenName } from "@/components/viewer/ViewerFrame";
import { cn } from "@/lib/utils";
import { hasPanel, type LensFile } from "../model/source";
import type { Fullscreen } from "./fullscreen";

interface ToolbarProps {
  /** `null` before the first file has been opened. */
  file: LensFile | null;
  isWaiting: boolean;
  name: string;
  context: string | null;
  fullscreen: Fullscreen;
  isPhone: boolean;
  /** Data or Metadata covers the picture and the panel. */
  isCovered: boolean;
  isPanelHidden: boolean;
  onPanelHidden: (isHidden: boolean) => void;
  onTabPressed: () => void;
  /** `null` before the first file has been opened. */
  menu: ReactNode;
}

/** `needs` is what a file must have. */
const VIEWS: { value: string; label: string; needs?: "hasDepth" | "hasMore" }[] = [
  { value: "2d", label: "2D" },
  { value: "slices", label: "Slices", needs: "hasDepth" },
  { value: "volume", label: "Volume", needs: "hasDepth" },
  { value: "data", label: "Data", needs: "hasMore" },
  { value: "metadata", label: "Metadata" },
];

export function Toolbar(props: ToolbarProps) {
  const { file, isWaiting, name, context, fullscreen, isPanelHidden, onPanelHidden, menu } = props;
  const FullscreenIcon = fullscreen.isOn ? Minimize2 : Maximize2;
  const fullscreenLabel = fullscreen.isOn ? "Exit full screen" : "Full screen";
  const panelLabel = isPanelHidden ? "Show panel" : "Hide panel";
  // On a phone the picture is alone with the views.
  const isRoomy = fullscreen.isOn && !props.isPhone;
  const views = VIEWS.filter(({ needs }) => !needs || file?.[needs]);
  // Beside five of them a phone has room for one button only. That is the menu, which has Full
  // screen, too, and in full screen it is the way out.
  const isCrowded = views.length > 4;
  // What cannot be used for a while keeps its room, so that the views do not move away from the
  // pointer.
  const visibility = props.isCovered ? "hidden" : undefined;
  return (
    // On most phones the line is just wide enough. The signs on the buttons have room around them.
    <div className="viewer-surface-toolbar max-[410px]:gap-0!">
      {isRoomy ? <ViewerFullscreenName name={name} context={context} /> : null}
      {file ? (
        <TabsList
          variant="segment"
          aria-label="View"
          // So much a finger needs beside the first of them.
          className="max-[361px]:gap-px"
          inert={isWaiting}
        >
          {views.map(({ value, label }) => (
            <TabsTrigger
              key={value}
              value={value}
              className="min-w-(--control) max-[410px]:px-1.5"
              onClick={props.onTabPressed}
            >
              {label}
            </TabsTrigger>
          ))}
        </TabsList>
      ) : (
        <span aria-hidden="true" className="h-(--control)" />
      )}
      {isRoomy && file && hasPanel(file) ? (
        <Tip label={panelLabel} side="bottom">
          <Button
            type="button"
            variant="ghost"
            size="icon"
            style={{ visibility }}
            aria-label={panelLabel}
            onClick={() => onPanelHidden(!isPanelHidden)}
          >
            <PanelRight aria-hidden="true" />
          </Button>
        </Tip>
      ) : null}
      {file || fullscreen.isOn ? (
        <Tip label={fullscreenLabel} shortcut="F" side="bottom" align="end">
          <Button
            type="button"
            variant="ghost"
            size="icon"
            className={cn(
              "viewer-fullscreen-toggle",
              isCrowded && !fullscreen.isOn && "max-[441px]:hidden",
            )}
            aria-label={fullscreenLabel}
            aria-keyshortcuts="f"
            onClick={fullscreen.toggle}
          >
            <FullscreenIcon aria-hidden="true" />
          </Button>
        </Tip>
      ) : null}
      {menu ? (
        // A window is only narrower than any phone if the page is enlarged to 400 %.
        <div
          className={cn(
            "max-[359px]:hidden",
            isCrowded && (fullscreen.isOn ? "max-[441px]:hidden" : "max-[441px]:ml-auto"),
          )}
          style={{ visibility }}
          inert={isWaiting}
        >
          {menu}
        </div>
      ) : null}
    </div>
  );
}
