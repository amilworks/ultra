/** The colour of a channel, and what opens to change it. */
import { useState } from "react";
import { Button } from "@/components/ui/button";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { Tip } from "@/components/ui/tooltip";
import { ViewerPanelRow } from "@/components/viewer/ViewerPanel";
import { CHANNEL_COLORS, solidOf } from "../../model/colors";
import { colorInFile } from "../../model/first";
import { channelName } from "../../model/source";
import { setLook } from "../../model/state";
import { useStore } from "../../store";
import { useLens } from "../context";
import { Swatch } from "./Swatch";

export function ColorMenu({ channel }: { channel: number }) {
  const { session, portal } = useLens();
  const { file } = session;
  const [isOpen, setOpen] = useState(false);
  const color = useStore(session.state, ({ channels }) => solidOf(channels[channel].color));
  const inFile = colorInFile(file, channel);
  const name = `Color of ${channelName(file, channel)}`;
  const choose = (solid: string) => session.apply(setLook(channel, { color: { solid } }));
  return (
    <Popover open={isOpen} onOpenChange={setOpen}>
      <Tip label="Color" container={portal}>
        <PopoverTrigger asChild>
          <Button
            type="button"
            variant="ghost"
            size="icon-sm"
            aria-label={name}
            // The colour itself, and not its button, begins where the name of the group does.
            className="-ml-2 justify-start pl-2"
          >
            <Swatch color={color} />
          </Button>
        </PopoverTrigger>
      </Tip>
      <PopoverContent
        container={portal}
        align="start"
        aria-label={name}
        collisionPadding={8}
        className="grid max-h-(--radix-popover-content-available-height) w-auto gap-1 overflow-y-auto p-2"
        // The tip of the colour that has the focus would keep the first Esc for itself.
        onKeyDown={({ key }) => {
          if (key === "Escape") setOpen(false);
        }}
      >
        <ToggleGroup
          type="single"
          aria-label="Color"
          className="grid h-auto w-full grid-cols-3 pointer-coarse:gap-2"
          value={color}
          onValueChange={(solid) => {
            if (solid) choose(solid);
          }}
        >
          {CHANNEL_COLORS.map((one) => (
            <Tip key={one.color} label={one.name} container={portal}>
              <ToggleGroupItem value={one.color} aria-label={one.name}>
                <Swatch color={one.color} />
              </ToggleGroupItem>
            </Tip>
          ))}
        </ToggleGroup>
        <ViewerPanelRow as="label" label="Other color" className="pl-2">
          <input
            type="color"
            className="lens-color-field"
            value={color}
            onChange={(event) => choose(event.target.value)}
          />
        </ViewerPanelRow>
        {/* It is there from the start, so that nothing moves when a colour is chosen. */}
        {inFile ? (
          <Button
            type="button"
            variant="ghost"
            className="justify-between px-2"
            onClick={() => {
              choose(inFile);
              setOpen(false);
            }}
          >
            As in the file
            <Swatch color={inFile} />
          </Button>
        ) : null}
      </PopoverContent>
    </Popover>
  );
}
