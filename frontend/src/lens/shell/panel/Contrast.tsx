/** Which values are dark and which are bright, for one channel at a time. */
import { useState } from "react";
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { ViewerPanelGroup } from "@/components/viewer/ViewerPanel";
import { solidOf } from "../../model/colors";
import { channelName } from "../../model/source";
import { chooseActive } from "../../model/state";
import { useStore } from "../../store";
import { useLens } from "../context";
import { ColorSelect } from "./ColorSelect";
import { LabelsOffer } from "./LabelsOffer";
import { Marks } from "./Marks";
import { MoreContrast } from "./MoreContrast";
import { NamedWindows } from "./NamedWindows";
import { SameForAll } from "./SameForAll";
import { SavedThreshold } from "./SavedThreshold";
import { Swatch } from "./Swatch";
import { ThresholdField } from "./ThresholdField";
import { WindowFields } from "./WindowFields";
import { WindowLine } from "./WindowLine";

export function Contrast() {
  const { session } = useLens();
  const { isLabels, isRgb, hasContrast } = session.file;
  const channel = useStore(session.state, ({ active }) => active);
  const isMask = useStore(session.state, ({ channels, active }) => channels[active].isMask);
  // Not in the fold itself, which is gone while the numbers are taken for labels.
  const [isMoreOpen, setMoreOpen] = useState(false);
  // Labels have a single look. What is left is the way back to numbers. Then the colours are in the
  // fold, and whoever has just chosen one finds them again.
  if (isLabels) return <ColorSelect onLeaveLabels={() => setMoreOpen(true)} />;
  if (!hasContrast) return null;
  return (
    <ViewerPanelGroup title="Contrast" action={isRgb ? null : <OfChannel />}>
      <WindowLine channel={channel} />
      {isMask ? <ThresholdField channel={channel} /> : <WindowFields channel={channel} />}
      <NamedWindows channel={channel} />
      {isMask ? <SavedThreshold channel={channel} /> : <LabelsOffer />}
      <SameForAll channel={channel} />
      {isRgb ? (
        <Marks />
      ) : (
        <MoreContrast channel={channel} isOpen={isMoreOpen} onOpenChange={setMoreOpen} />
      )}
    </ViewerPanelGroup>
  );
}

/** Says whose contrast it is, where several channels are shown. */
function OfChannel() {
  const { session, portal } = useLens();
  const { file } = session;
  const { active, shown, colors } = useStore(session.state, (state) => ({
    active: state.active,
    shown: state.shown,
    colors: state.shown.map((channel) => solidOf(state.channels[channel].color)),
  }));
  if (shown.length < 2) return null;
  return (
    <Select
      value={String(active)}
      onValueChange={(channel) => session.apply(chooseActive(Number(channel)))}
    >
      <SelectTrigger size="sm" aria-label="Channel" className="max-w-3/5 min-w-0">
        <SelectValue />
      </SelectTrigger>
      <SelectContent container={portal} position="popper" align="end">
        <SelectGroup>
          {shown.map((channel, index) => (
            <SelectItem key={channel} value={String(channel)}>
              <Swatch color={colors[index]} />
              <span className="min-w-0 truncate">{channelName(file, channel)}</span>
            </SelectItem>
          ))}
        </SelectGroup>
      </SelectContent>
    </Select>
  );
}
