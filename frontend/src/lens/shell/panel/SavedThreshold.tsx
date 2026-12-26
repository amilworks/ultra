/** What is saved with the file about the mask of a channel, and what can be done about it. */
import { useRef } from "react";
import { Button } from "@/components/ui/button";
import { showErrorToast } from "@/lib/toast";
import { followSaved, savedValue } from "../../model/mask";
import { shortValue } from "../../model/reading";
import type { LensSession } from "../../session/session";
import { useStore, useWhole } from "../../store";
import { useLens } from "../context";

const TROUBLE = {
  overtaken: "Somebody else has changed it meanwhile",
  failed: "The threshold couldn’t be saved",
};
const DONE = { save: "Saved with the file", remove: "Removed from the file" };

/** A press so soon after the last one belongs to it: a double click, or a key that is held. */
const PAUSE_MS = 500;

/** Whether what is said here about a channel can be seen now. */
const isInSight = (
  part: HTMLElement | null,
  { state, isClosed }: LensSession,
  channel: number,
): boolean => {
  const { active, showsMetadata } = state.get();
  // Without a mask or without a panel the part is not on the page.
  return part !== null && !isClosed && !showsMetadata && active === channel;
};

export function SavedThreshold({ channel }: { channel: number }) {
  const { session, name, say } = useLens();
  const { file, masks } = session;
  const saved = useStore(session.state, (state) => savedValue(file, state, channel));
  const time = useStore(session.state, (state) => state.time);
  const now = useWhole(masks.saving);
  /** When the button was pressed last, or had done what it says. */
  const last = useRef(-PAUSE_MS);
  const part = useRef<HTMLDivElement>(null);
  const line = useRef<HTMLParagraphElement>(null);
  // Without Otsu's threshold there is nothing that the file could keep beside this one.
  const maySave = (masks.store?.maySave ?? false) && masks.otsuOf(channel, time) !== null;
  const own = now?.channel === channel ? now.kind : null;
  if (!saved && !maySave && !own) return null;
  // The button to save and the one to remove stand in the same place.
  const change = async (what: keyof typeof DONE) => {
    const isAgain = performance.now() - last.current < PAUSE_MS;
    last.current = performance.now();
    if (isAgain) return;
    const isDone = await masks[what](channel);
    last.current = performance.now();
    if (isDone) say(DONE[what]);
    else if (!isInSight(part.current, session, channel)) {
      showErrorToast(`Couldn’t ${what} the threshold of ${name}. Try again.`);
    }
  };
  const follow = () => {
    session.apply(followSaved(channel));
    // The button is gone now, and the line says that the saved one is in use.
    line.current?.focus();
  };
  const isInUse = saved?.isInUse ?? false;
  const words = isInUse
    ? DONE.save
    : saved && `Saved: ${shortValue(file, channel, saved.value)}`;
  return (
    <div ref={part} className="grid gap-1">
      <div
        className="flex min-h-(--control-in) flex-wrap items-center justify-end gap-2 empty:hidden"
      >
        {words ? (
          <p
            ref={line}
            tabIndex={-1}
            className="mr-auto rounded-(--corner-in) text-body text-muted-foreground tabular-nums"
          >
            {words}
          </p>
        ) : null}
        {saved && !isInUse ? (
          <Button size="sm" variant="ghost" onClick={follow}>
            Use it
          </Button>
        ) : null}
        {!maySave ? null : isInUse ? (
          <Button
            size="sm"
            variant="ghost"
            aria-label="Remove the saved threshold"
            aria-disabled={now?.kind === "saving"}
            onClick={() => void change("remove")}
          >
            {own === "saving" ? "Removing…" : "Remove"}
          </Button>
        ) : (
          <Button
            size="sm"
            variant="outline"
            aria-disabled={now?.kind === "saving"}
            onClick={() => void change("save")}
          >
            {own === "saving" ? "Saving…" : saved ? "Replace it" : "Save with the file"}
          </Button>
        )}
      </div>
      {own === "overtaken" || own === "failed" ? (
        <p role="status" className="text-caption text-muted-foreground">
          {TROUBLE[own]}
        </p>
      ) : null}
    </div>
  );
}
