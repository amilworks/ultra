/** One channel in the panel: its colour, its name, and a check while it is part of the picture. */
import { Check } from "lucide-react";
import { Button } from "@/components/ui/button";
import { channelName } from "../../model/source";
import { MOST_CHANNELS, toggleChannel } from "../../model/state";
import { isMissing } from "../../model/words";
import { useStore } from "../../store";
import { useLens } from "../context";
import { ColorMenu } from "./ColorMenu";

export function ChannelLine({
  channel,
  reasonId,
}: {
  channel: number;
  /** Names the words that say why no more channels can be shown. */
  reasonId: string;
}) {
  const { session } = useLens();
  const { file } = session;
  const { isShown, isLast, isOff } = useStore(session.state, ({ shown }) => {
    const isShown = shown.includes(channel);
    return {
      isShown,
      isLast: isShown && shown.length === 1,
      isOff: !isShown && shown.length >= MOST_CHANNELS,
    };
  });
  const isLost = useStore(session.report, (report) => isShown && isMissing(report, channel));
  return (
    <li className="flex items-center gap-1">
      {file.isLabels ? null : <ColorMenu channel={channel} />}
      <Button
        type="button"
        variant="ghost"
        role="checkbox"
        aria-checked={isShown}
        // One channel stays. It is on and not off, so it does not fade.
        aria-readonly={isLast}
        aria-disabled={isOff}
        aria-describedby={isOff ? reasonId : undefined}
        className="h-auto min-h-(--control) min-w-0 flex-1 justify-between px-2 py-1 text-left whitespace-normal"
        onClick={() => session.apply(toggleChannel(channel))}
      >
        <span className="min-w-0 wrap-anywhere">{channelName(file, channel)}</span>
        {isLost ? (
          <span className="ml-auto text-caption text-muted-foreground">Not loaded</span>
        ) : null}
        {isShown ? <Check aria-hidden="true" /> : null}
      </Button>
    </li>
  );
}
