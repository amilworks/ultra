/** Which channels are part of the picture, and in which colour. */
import { useId } from "react";
import { ViewerPanelGroup } from "@/components/viewer/ViewerPanel";
import { MOST_CHANNELS } from "../../model/state";
import { channelLines } from "../../session/commands";
import { useStore } from "../../store";
import { useLens } from "../context";
import { ChannelLine } from "./ChannelLine";
import { ChooseChannels } from "./ChooseChannels";

export function Channels() {
  const { session } = useLens();
  const { file } = session;
  const { length } = file.opened.info.channels;
  const reasonId = useId();
  const lines = useStore(session.state, () => channelLines(session));
  const isLimited = useStore(
    session.state,
    ({ shown }) => shown.length >= MOST_CHANNELS && lines.length > shown.length,
  );
  if (length < 2 || file.isRgb) return null;
  return (
    <ViewerPanelGroup title="Channels">
      {/* Over the lines, so that its open list stays where it is while they come and go. */}
      {length > MOST_CHANNELS ? <ChooseChannels /> : null}
      <ul>
        {lines.map((channel) => (
          <ChannelLine key={channel} channel={channel} reasonId={reasonId} />
        ))}
      </ul>
      {isLimited ? (
        <p id={reasonId} className="text-caption text-muted-foreground">
          {MOST_CHANNELS} at most
        </p>
      ) : null}
    </ViewerPanelGroup>
  );
}
