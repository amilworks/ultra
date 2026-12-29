/** What else changes how the values of a channel become brightness and colour. */
import { ViewerPanelFold, ViewerPanelSwitch } from "@/components/viewer/ViewerPanel";
import { plain } from "../../model/numbers";
import { setLook } from "../../model/state";
import { useStore } from "../../store";
import { useLens } from "../context";
import { ColorSelect } from "./ColorSelect";
import { FactorSlider } from "./FactorSlider";
import { Marks, useMarkColors } from "./Marks";

export function MoreContrast({
  channel,
  isOpen,
  onOpenChange,
}: {
  channel: number;
  isOpen: boolean;
  onOpenChange: (isOpen: boolean) => void;
}) {
  const { session } = useLens();
  const { gamma, invert, isMask } = useStore(session.state, ({ channels }) => ({
    gamma: channels[channel].gamma,
    invert: channels[channel].invert,
    isMask: channels[channel].isMask,
  }));
  const summary = useMarkColors();
  // Of a mask only the colour is left, which one of several channels has in its line.
  if (isMask && session.file.opened.info.channels.length > 1) return null;
  return (
    <ViewerPanelFold
      title="More contrast"
      summary={summary}
      open={isOpen}
      onOpenChange={onOpenChange}
    >
      <div className="grid gap-2">
        {isMask ? null : (
          <>
            <FactorSlider
              label="Gamma"
              factor={gamma}
              display={plain(gamma, 2)}
              most={5}
              onFactorChange={(value) => session.apply(setLook(channel, { gamma: value }))}
            />
            <ViewerPanelSwitch
              label="Negative"
              checked={invert}
              onCheckedChange={(isOn) => session.apply(setLook(channel, { invert: isOn }))}
            />
            <Marks />
          </>
        )}
        <ColorSelect />
      </div>
    </ViewerPanelFold>
  );
}
