// What happened since the last visit: up to three events, plus a line for anything a more urgent step has
// pushed aside. When nothing happened it says nothing.

import { ListRow } from "@/components/ui/list-row";
import type { TrainingDemotedNote } from "@/features/training/state";
import type { TrainingRecentEvent } from "@/types";
import { formatDay, plainText } from "./format";

const SET_ASIDE: Record<string, string> = {
  "candidate-verdict": "Another version has been compared. You can decide on it after the live trial.",
  "gate-ready": "There are enough new images for another update. It can start after the live trial.",
  "canary-soaking": "Another version is in a live trial. Finish that trial before starting a new one.",
};

export function SinceDigest({
  events,
  demoted,
  firstVisit,
  onOpenHistory,
}: {
  events: TrainingRecentEvent[];
  demoted: TrainingDemotedNote[];
  firstVisit: boolean;
  onOpenHistory: () => void;
}) {
  if (events.length === 0 && demoted.length === 0) {
    return null;
  }
  return (
    <section className="grid gap-1" aria-label="What changed">
      {events.length ? (
        <>
          <h3 className="text-heading text-foreground">
            {firstVisit ? "What happened lately" : "Since your last visit"}
          </h3>
          {/* The rows' words stand on the gutter, and their fill hangs outside it. */}
          <div className="-mx-3 grid">
            {events.map((event) => (
              <ListRow
                key={`${event.ts}-${event.summary}`}
                title={plainText(event.summary)}
                end={formatDay(event.ts)}
                onClick={onOpenHistory}
              />
            ))}
          </div>
        </>
      ) : null}
      {demoted.map((note) => (
        <p key={note.state} className="text-body text-ink-secondary">
          {SET_ASIDE[note.state] ?? note.summary}
        </p>
      ))}
    </section>
  );
}
