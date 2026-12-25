/** The histogram of a channel, with its window as two handles on it. */
import { useEffect, useState } from "react";
import { ViewerHistogramRange } from "@/components/viewer/ViewerPanel";
import { barsOver, lineOver } from "../../model/lines";
import { shortValue } from "../../model/reading";
import { setWindow } from "../../model/state";
import type { ContrastLine, Windows } from "../../session/windows";
import { useStore, useWhole } from "../../store";
import { useLens } from "../context";

export function WindowLine({ channel }: { channel: number }) {
  const { session } = useLens();
  const { file, windows } = session;
  const window = useStore(session.state, ({ channels }) => channels[channel].window);
  const line = useWhole(windows.line);
  useEffect(() => {
    windows.wantLine(true);
    return () => {
      // Nobody hears any more that a handle is let go.
      windows.letGo();
      windows.wantLine(false);
    };
  }, [windows]);

  // When the line has got a new scale, the bars from before stay until the new ones are counted.
  const [counted, setCounted] = useState<{ of: Windows; line: ContrastLine } | null>(null);
  if (line?.counts && line !== counted?.line) setCounted({ of: windows, line });
  const known = counted?.of === windows && counted.line.channel === channel ? counted.line : null;

  // The place is kept until the window is known.
  if (!window || line?.channel !== channel) return <div className="h-14" />;
  return (
    <ViewerHistogramRange
      label="Histogram"
      startName="Darkest"
      endName="Brightest"
      bins={known?.counts ? barsOver(file, channel, known.range, known.counts) : null}
      start={window.low}
      end={window.high}
      {...lineOver(file, channel, line.range)}
      valueText={(value) => shortValue(file, channel, value)}
      onRangeChange={(low, high) => session.apply(setWindow(channel, { low, high }))}
      onEditStart={() => windows.hold()}
      onEditEnd={() => windows.letGo()}
    />
  );
}
