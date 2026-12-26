/** Windows that have a name. The one in use is marked. */
import { useState } from "react";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { cn } from "@/lib/utils";
import type { DisplayWindow } from "../../engine/protocol";
import { ALL_WELLS, isSameWindow, namedWindows } from "../../model/contrast";
import { canBeMask, leaveMask } from "../../model/mask";
import { all, awaitsWindow, setWindow } from "../../model/state";
import { isEvenIn, isMissing } from "../../model/words";
import { useStore } from "../../store";
import { useLens } from "../context";

/** Not a window, but as one of them it is where somebody looks for it. */
const MASK = "Mask";

/** Longer names, or more of them, stand in lines of two to four. Auto, Full, In view and Mask have
 * room beside each other, on the narrowest phone as well. */
const LINES = "grid-cols-[repeat(auto-fit,minmax(--spacing(25),1fr))]";
const ONE_LINE = "grid-cols-4";

export function NamedWindows({ channel }: { channel: number }) {
  const { session } = useLens();
  const { file, windows, masks } = session;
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
  const isMask = useStore(session.state, ({ channels }) => channels[channel].isMask);
  const search = useStore(masks.search, (present) =>
    present?.channel === channel ? { isLong: present.isLong } : null,
  );
  const inUse = useStore(session.state, (state) => {
    if (awaitsWindow(state, channel)) return [];
    const { window, isChosen } = state.channels[channel];
    const same = named.filter((one) => isSameWindow(one.window, window)).map(({ name }) => name);
    // This well may have the same one by itself. Then it depends on what somebody has chosen.
    return same.filter((name) => (name === ALL_WELLS) !== isChosen || !same.includes(ALL_WELLS));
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
    if (name === MASK) {
      windows.giveUp(channel);
      void masks.show(channel);
      return;
    }
    if (name === "") {
      // Pressed again, a mask makes way for all values as they were before. A window stays.
      masks.giveUp();
      if (isMask) session.apply(leaveMask(channel));
      return;
    }
    const window = named.find((one) => one.name === name)?.window;
    if (isOff(name, window)) return;
    setPressed(name);
    masks.giveUp();
    if (name === "Auto") {
      session.apply(leaveMask(channel));
      void windows.setAuto(channel);
    } else if (name === ALL_WELLS) {
      session.apply(leaveMask(channel));
      windows.followWells(channel);
    } else if (window) {
      // It may be the one that the channel has. Then nothing else changes.
      windows.giveUp(channel);
      session.apply(all(setWindow(channel, window), leaveMask(channel)));
    } else {
      session.apply(leaveMask(channel));
      void windows.setInView(channel);
    }
  };
  // It is marked at once, even if it has to be found first.
  const chosen = isMask || search ? MASK : (searched ?? marked);
  const hasMask = canBeMask(file, channel);
  const isOneLine = hasMask && named.length === 3 && named.every(({ name }) => name.length < 8);
  return (
    <>
      <ToggleGroup
        type="single"
        aria-label="Window"
        className={cn("grid h-auto w-full pointer-coarse:gap-2", isOneLine ? ONE_LINE : LINES)}
        value={chosen}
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
        {hasMask ? (
          <ToggleGroupItem value={MASK} className="px-1" aria-disabled={isLost && !isMask}>
            {MASK}
          </ToggleGroupItem>
        ) : null}
      </ToggleGroup>
      {search?.isLong ? (
        <p role="status" className="text-caption text-muted-foreground">
          Looking for a threshold
        </p>
      ) : null}
    </>
  );
}
