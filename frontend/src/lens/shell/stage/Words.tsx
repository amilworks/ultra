/** The words for what is missing. The stage waits without them until it takes long. */
import { useEffect, useRef, type ReactNode } from "react";
import { Readout, ReadoutButton, ReadoutText } from "@/components/ui/readout";
import { OPENING } from "@/components/viewer/ViewerFrame";
import { useLongWait } from "@/hooks/use-long-wait";
import { keepFocusNear } from "@/hooks/use-return-focus";
import { cn } from "@/lib/utils";
import { setVolume } from "../../model/state";
import { ACTIONS, isComplete, preparingText, type Notice } from "../../model/words";
import type { LensController } from "../../session/controller";
import type { LensSession } from "../../session/session";
import { useStore, useWhole } from "../../store";
import { useLens } from "../context";

/** Only words with a long name in them have more letters. They need more room. */
const LONG = 80;

/** One line on the glass, and what can be done about it. */
function Line({ children, action, isLong = false, isInPicture = false }: {
  children: ReactNode;
  action?: ReactNode;
  isLong?: boolean;
  /** Whether it is also in a picture or a video that is saved. */
  isInPicture?: boolean;
}) {
  return (
    <Readout
      data-in-picture={isInPicture || undefined}
      data-long={isLong || undefined}
      className="lens-words h-auto"
    >
      <ReadoutText className="whitespace-normal">{children}</ReadoutText>
      {action}
    </Readout>
  );
}

/** What is missing in the pictures of the open file. */
export function Words({ session }: { session: LensSession }) {
  const { controller, say } = useLens();
  const notice = useWhole(session.notices.notice);
  const isLoaded = useStore(session.report, isComplete);
  /** Of this file it was said that something is missing. So it is also said when it has arrived. */
  const waiting = useRef<LensSession | null>(null);
  const spoken = notice && (notice.spoken ?? notice.text);
  useEffect(() => {
    if (spoken) say(spoken);
  }, [spoken, say]);
  useEffect(() => {
    if (notice) {
      waiting.current = notice.isWaiting ? session : null;
    } else if (waiting.current === session && isLoaded) {
      waiting.current = null;
      say("Loaded");
    }
  }, [session, notice, isLoaded, say]);
  if (!notice) return null;
  const { text, action, isWaiting } = notice;
  return (
    <Line
      action={action && <Action action={action} session={session} controller={controller} />}
      isLong={text.length > LONG}
      // Where nothing is missing, they wait for something that the picture does not show.
      isInPicture={!(isWaiting && isLoaded)}
    >
      {text}
    </Line>
  );
}

function Action({ action, session, controller }: {
  action: NonNullable<Notice["action"]>;
  session: LensSession;
  controller: LensController;
}) {
  const label = ACTIONS[action];
  if (action === "sign-in") {
    // In a new tab, so that nothing that was set is lost.
    return (
      <ReadoutButton asChild size="sm" type={undefined}>
        <a href="/" target="_blank" rel="noreferrer">
          {label}
        </a>
      </ReadoutButton>
    );
  }
  const act = {
    "open-again": () => controller.reopen(),
    retry: () => session.retry(),
    "full-detail": () => session.apply(setVolume({ isFullDetail: true })),
  }[action];
  return (
    <ReadoutButton
      size="sm"
      onClick={(event) => {
        keepFocusNear(event.currentTarget);
        act();
      }}
    >
      {label}
    </ReadoutButton>
  );
}

/** While a file is opened. `isFirst` says that there is no picture yet to lie on: then the words
 * stay where the workspace has shown them until now. */
export function OpeningWords({ isFirst, preparing }: {
  isFirst: boolean;
  preparing?: { progress: number | null };
}) {
  const isLate = useLongWait(OPENING);
  const words = (
    <>
      {/* How far it is would be said again and again. */}
      <span className="sr-only">{preparing ? preparingText(null) : OPENING}</span>
      <span aria-hidden="true">{preparing ? preparingText(preparing.progress) : OPENING}</span>
    </>
  );
  // Nothing else can speak before the first file is there.
  return (
    <div
      role="status"
      data-late={isLate}
      className={cn(
        "lens-opening",
        isFirst ? "viewer-stage-message h-full text-body text-muted-foreground" : "lens-legend",
      )}
    >
      {isLate ? isFirst ? <p>{words}</p> : <Line>{words}</Line> : null}
    </div>
  );
}
