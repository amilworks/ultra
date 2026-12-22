import { MarkdownResponseStream } from "@/components/prompt-kit/markdown-response-stream";

import { MountedFold } from "./Fold";

export type LiveStreamRegionProps = {
  messageId: string;
  liveStream: AsyncIterable<string>;
  // When true (a multi-step agentic run), the running first-person narration folds into an opt-in
  // "live reasoning" disclosure so the calm step timeline above stays the primary surface. A plain
  // reply (false) streams inline for responsiveness.
  foldIntoReasoning: boolean;
  onComplete: () => void;
};

// The streaming-response region. The fold keeps the stream body MOUNTED while collapsed, so the
// MarkdownResponseStream keeps consuming the (single-consumer) liveStream and accumulating — expanding
// reveals the full text with no lost tokens. The body is identical in both modes.
export function LiveStreamRegion({
  messageId,
  liveStream,
  foldIntoReasoning,
  onComplete,
}: LiveStreamRegionProps) {
  const body = (
    <div
      id={messageId}
      className="pk-message-content text-foreground"
      // a11y: the text updates ~60fps while streaming. aria-busy tells assistive tech the region is
      // mid-update and aria-live="off" suppresses per-frame announcements.
      aria-busy="true"
      aria-live="off"
    >
      <MarkdownResponseStream
        className="w-full text-foreground"
        textStream={liveStream}
        onComplete={onComplete}
      />
    </div>
  );

  if (!foldIntoReasoning) {
    return body;
  }

  return (
    <MountedFold summary="Live reasoning" className="live-reasoning">
      {body}
    </MountedFold>
  );
}
