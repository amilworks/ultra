/** Windows that have a name. The one in use is marked. */
import { useState } from "react";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import type { DisplayWindow } from "../../engine/protocol";
import { isSameWindow, namedWindows } from "../../model/contrast";
import { awaitsWindow, setWindow } from "../../model/state";
import { isEvenIn, isMissing } from "../../model/words";
import { useStore } from "../../store";
import { useLens } from "../context";

export function NamedWindows({ channel }: { channel: number }) {
  const { session } = useLens();
  const { file, windows } = session;
  const found = useStore(windows.findings, (findings) => findings[channel]);
  const inView = useStore(
    windows.inView,
    (all) => all.find((one) => one.channel === channel)?.window ?? null,
  );
  const named = namedWindows(file, channel, found, inView);
  const isLost = useStore(session.report, (report) => isMissing(report, channel));
  const isEven = useStore(session.report, (report) => {
    return isEvenIn(report, file.isRgb ? null : channel);
  });
  const searched = useStore(
    windows.searches,
    (searches) => searches.find((one) => one.channel === channel)?.name,
  );
  const inUse = useStore(session.state, (state) => {
    if (awaitsWindow(state, channel)) return [];
    const { window } = state.channels[channel];
    return named.filter((one) => isSameWindow(one.window, window)).map(({ name }) => name);
  });
  // Two of them can be the same window. Then it is the one that was pressed.
  const [pressed, setPressed] = useState<string | null>(null);
  const marked = inUse.find((name) => name === pressed) ?? inUse[0] ?? "";
  // In a lost channel nothing can be found, however often somebody asks, and no window in what is
  // the same everywhere.
  const isOff = (name: string, window?: DisplayWindow | null) => {
    if (window) return false;
    if (name === "In view") return isLost || isEven;
    return name !== "Auto" || isLost;
  };
  const choose = (name: string) => {
    const window = named.find((one) => one.name === name)?.window;
    if (isOff(name, window)) return;
    setPressed(name);
    if (name === "Auto") {
      void windows.setAuto(channel);
    } else if (window) {
      // It may be the one that the channel has. Then nothing else changes.
      windows.giveUp(channel);
      session.apply(setWindow(channel, window));
    } else {
      void windows.setInView(channel);
    }
  };
  return (
    <ToggleGroup
      type="single"
      aria-label="Window"
      className="grid h-auto w-full grid-cols-[repeat(auto-fit,minmax(--spacing(25),1fr))] pointer-coarse:gap-2"
      // It is marked at once, even if it has to be found first.
      value={searched ?? marked}
      onValueChange={choose}
    >
      {named.map(({ name, window }) => (
        <ToggleGroupItem
          key={name}
          value={name}
          className="px-1"
          // It may have been pressed a moment ago, and keeps the focus.
          aria-disabled={isOff(name, window)}
        >
          {name}
        </ToggleGroupItem>
      ))}
    </ToggleGroup>
  );
}
