/** The threshold of a mask as a number, and beside it the one that divides the samples best. */
import { Button } from "@/components/ui/button";
import { ViewerPanelNumber, ViewerPanelNumbers } from "@/components/viewer/ViewerPanel";
import { codeOf, setThreshold, thresholdOf } from "../../model/mask";
import { parseNumber } from "../../model/numbers";
import { shortValue } from "../../model/reading";
import { useStore, useWhole } from "../../store";
import { useLens } from "../context";
import { digitsOf } from "./digits";

export function ThresholdField({ channel }: { channel: number }) {
  const { session } = useLens();
  const { file, masks } = session;
  const threshold = useStore(session.state, (state) => thresholdOf(file, state, channel));
  const time = useStore(session.state, (state) => state.time);
  const isSearching = useStore(masks.search, (search) => search?.channel === channel);
  const seen = useStore(session.windows.findings, (findings) => findings[channel].seen);
  useWhole(masks.found);
  const otsu = masks.otsuOf(channel, time);
  const isOtsu =
    typeof otsu === "number" &&
    threshold !== null &&
    codeOf(file, channel, otsu) === codeOf(file, channel, threshold);
  const values = [threshold, seen?.low, seen?.high].filter((one) => typeof one === "number");
  return (
    <ViewerPanelNumbers>
      <ViewerPanelNumber
        label="Threshold"
        digits={digitsOf(file, channel, values)}
        value={threshold === null ? "" : shortValue(file, channel, threshold)}
        onEnter={(typed) => {
          const value = parseNumber(typed);
          if (value !== null) session.apply(setThreshold(channel, value));
        }}
      />
      <div className="flex flex-1 items-center">
        {otsu === null ? null : (
          <Button
            size="sm"
            variant="outline"
            aria-pressed={isSearching || isOtsu}
            onClick={() => {
              if (!isOtsu) void masks.takeOtsu(channel);
            }}
          >
            Otsu
          </Button>
        )}
      </div>
    </ViewerPanelNumbers>
  );
}
