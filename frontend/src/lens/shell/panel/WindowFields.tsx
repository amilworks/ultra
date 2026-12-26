/** The window of a channel as two numbers. */
import { ViewerPanelNumber, ViewerPanelNumbers } from "@/components/viewer/ViewerPanel";
import type { DisplayWindow } from "../../engine/protocol";
import {
  levelOf,
  offersCtWindows,
  widthOf,
  withBrightest,
  withDarkest,
  withLevel,
  withWidth,
} from "../../model/contrast";
import { parseNumber } from "../../model/numbers";
import { shortValue } from "../../model/reading";
import { setWindow } from "../../model/state";
import { useStore } from "../../store";
import { useLens } from "../context";
import { digitsOf } from "./digits";

interface WindowField {
  name: string;
  of: (window: DisplayWindow) => number;
  change: (window: DisplayWindow, value: number) => DisplayWindow;
}

const ENDS: WindowField[] = [
  { name: "Darkest", of: ({ low }) => low, change: withDarkest },
  { name: "Brightest", of: ({ high }) => high, change: withBrightest },
];

/** The same window in the words of radiology. */
const LEVEL_AND_WIDTH: WindowField[] = [
  { name: "Level", of: levelOf, change: withLevel },
  { name: "Width", of: widthOf, change: withWidth },
];

export function WindowFields({ channel }: { channel: number }) {
  const { session } = useLens();
  const write = (value: number) => shortValue(session.file, channel, value);
  const window = useStore(session.state, ({ channels }) => channels[channel].window);
  const found = useStore(session.windows.findings, (findings) => findings[channel]);
  const fields = offersCtWindows(session.file, found) ? LEVEL_AND_WIDTH : ENDS;
  // The ends of all samples count as well, so that the fields stay where they are while a handle
  // moves.
  const values = [window, found.seen].flatMap((some) =>
    some ? fields.map(({ of }) => of(some)) : [],
  );
  return (
    <ViewerPanelNumbers>
      {fields.map(({ name, of, change }) => (
        <ViewerPanelNumber
          key={name}
          label={name}
          digits={digitsOf(session.file, channel, values)}
          disabled={!window}
          value={window ? write(of(window)) : ""}
          onEnter={(typed) => {
            const value = parseNumber(typed);
            if (window && value !== null) session.apply(setWindow(channel, change(window, value)));
          }}
        />
      ))}
    </ViewerPanelNumbers>
  );
}
