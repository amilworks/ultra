/** The views of a file, and full screen. */
import { Maximize2, Minimize2, PanelRight } from "lucide-react";
import { Button } from "@/components/ui/button";
import { TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Tip } from "@/components/ui/tooltip";
import { ViewerFullscreenName } from "@/components/viewer/ViewerFrame";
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
  /** Metadata covers the panel. */
  isPanelCovered: boolean;
  isPanelHidden: boolean;
  onPanelHidden: (isHidden: boolean) => void;
  onTabPressed: () => void;
}

const VIEWS = [
  { value: "2d", label: "2D", needsDepth: false },
  { value: "slices", label: "Slices", needsDepth: true },
  { value: "volume", label: "Volume", needsDepth: true },
  { value: "metadata", label: "Metadata", needsDepth: false },
];

export function Toolbar(props: ToolbarProps) {
  const { file, isWaiting, name, context, fullscreen, isPanelHidden, onPanelHidden } = props;
  const FullscreenIcon = fullscreen.isOn ? Minimize2 : Maximize2;
  const fullscreenLabel = fullscreen.isOn ? "Exit full screen" : "Full screen";
  const panelLabel = isPanelHidden ? "Show panel" : "Hide panel";
  // On a phone the picture is alone with the views.
  const isRoomy = fullscreen.isOn && !props.isPhone;
  const views = VIEWS.filter(({ needsDepth }) => file?.hasDepth || !needsDepth);
  return (
    <div className="viewer-surface-toolbar">
      {isRoomy ? <ViewerFullscreenName name={name} context={context} /> : null}
      {file ? (
        <TabsList variant="segment" aria-label="View" inert={isWaiting}>
          {views.map(({ value, label }) => (
            <TabsTrigger
              key={value}
              value={value}
              className="min-w-(--control)"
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
            // Its room stays, so that the views do not move away from the pointer.
            style={{ visibility: props.isPanelCovered ? "hidden" : undefined }}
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
            className="viewer-fullscreen-toggle"
            aria-label={fullscreenLabel}
            aria-keyshortcuts="f"
            onClick={fullscreen.toggle}
          >
            <FullscreenIcon aria-hidden="true" />
          </Button>
        </Tip>
      ) : null}
    </div>
  );
}
