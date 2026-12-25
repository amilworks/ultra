import { useRef, type ReactNode } from "react";
import { ChevronDown, History, Layers, Link2, Table2, type LucideIcon } from "lucide-react";

import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Notice } from "@/components/ui/notice";
import { useNoticeReceipt } from "@/lib/noticeReceipts";

/* Home: an empty chat. One question over the composer, and under it at most three quiet things to do
   instead of writing. On a phone the composer is docked, so only the question and the notice show. */

export const PRO_NOTICE_ID = "pro-mode-launch-2026-08-20";

export function WelcomeGreeting({
  name,
  drawing,
  notice,
}: {
  name: string | null;
  /** The grid. Phones go without it. */
  drawing?: ReactNode;
  /** Phones only: the desktop puts the notice under the composer. */
  notice?: ReactNode;
}) {
  return (
    <div className="welcome-greeting">
      {drawing}
      <div className="flex flex-col items-center gap-2 max-md:gap-3">
        {name ? <p className="text-body text-muted-foreground">Welcome back, {name}</p> : null}
        <h2 className="welcome-question">What are we working on?</h2>
      </div>
      {notice}
    </div>
  );
}

/** Says once that Pro exists. Either answer, trying it or closing the line, is final. */
export function ProNotice({
  audienceId,
  onTryPro,
  onDismissed,
}: {
  audienceId: string;
  onTryPro: () => void;
  onDismissed: () => void;
}) {
  const [seen, markSeen] = useNoticeReceipt(PRO_NOTICE_ID, audienceId);
  if (seen) {
    return null;
  }
  return (
    <Notice
      title="Pro is new."
      className="max-md:max-w-xs max-md:flex-wrap max-md:justify-center max-md:gap-y-3 max-md:text-center"
      action={
        <Button
          type="button"
          variant="ghost"
          className="text-foreground"
          onClick={() => {
            markSeen();
            onTryPro();
          }}
        >
          Try Pro
        </Button>
      }
      onDismiss={() => {
        markSeen();
        onDismissed();
      }}
    >
      <span className="max-md:mt-1 max-md:block">Deeper reasoning, with added verification.</span>
    </Notice>
  );
}

export type WelcomePrimaryAction = {
  conversationId: string;
  kind: "resume" | "continue";
  label: string;
  meta: string | null;
};

/** What the way back is called, and what waits there when the name alone does not say it. */
export const resumeWords = (
  waiting: "active-run" | "draft",
  title: string
): Pick<WelcomePrimaryAction, "label" | "meta"> => {
  const named = title !== "" && title !== "New conversation" && title !== "Unsent draft";
  if (waiting === "draft") {
    return { label: named ? `Resume draft in “${title}”` : "Resume unsent draft", meta: null };
  }
  return named
    ? { label: `Resume “${title}”`, meta: "Run in progress" }
    : { label: "Resume active run", meta: null };
};

/** Back into the last conversation, or into the run or the draft that is waiting in one. */
export function WelcomeResumeButton({
  action,
  onOpenConversation,
}: {
  action: WelcomePrimaryAction;
  onOpenConversation: (conversationId: string) => void;
}) {
  return (
    <Button
      type="button"
      variant="outline"
      className="max-w-75"
      data-kind={action.kind}
      onClick={() => onOpenConversation(action.conversationId)}
    >
      <History aria-hidden="true" className="text-muted-foreground" />
      <span className="min-w-0 truncate">{action.label}</span>
      {action.meta ? (
        <span className="shrink-0 text-caption text-ink-secondary">{action.meta}</span>
      ) : null}
    </Button>
  );
}

type StartingPoint = { label: string; icon: LucideIcon; onSelect: () => void };

export function WelcomeStarters({
  notice,
  primaryAction,
  firstUse,
  onOpenConversation,
  onDraftDashboard,
  onOpenLens,
  onConnectBisque,
}: {
  notice?: ReactNode;
  primaryAction: WelcomePrimaryAction | null;
  /** Nothing to go back to yet, so the starting points stand in the open. */
  firstUse: boolean;
  onOpenConversation: (conversationId: string) => void;
  onDraftDashboard: () => void;
  onOpenLens: () => void;
  /** Left out once the account is linked. */
  onConnectBisque?: () => void;
}) {
  const chosenRef = useRef<(() => void) | null>(null);
  const points: StartingPoint[] = [
    { label: "Draft a dashboard from my data", icon: Table2, onSelect: onDraftDashboard },
    { label: "Inspect an image in Lens", icon: Layers, onSelect: onOpenLens },
    ...(onConnectBisque
      ? [{ label: "Connect my BisQue library", icon: Link2, onSelect: onConnectBisque }]
      : []),
  ];
  return (
    <div className="welcome-starters">
      {notice}
      {primaryAction ? (
        <WelcomeResumeButton action={primaryAction} onOpenConversation={onOpenConversation} />
      ) : null}
      {firstUse ? (
        <div className="flex flex-wrap justify-center gap-1" role="group" aria-label="Starting points">
          {points.map((point) => (
            <Button
              key={point.label}
              type="button"
              variant="ghost"
              className="text-muted-foreground"
              onClick={point.onSelect}
            >
              {point.label}
            </Button>
          ))}
        </div>
      ) : (
        <DropdownMenu>
          <DropdownMenuTrigger asChild>
            <Button
              type="button"
              variant="ghost"
              className="gap-1 text-muted-foreground aria-expanded:text-foreground"
            >
              Starting points
              <ChevronDown aria-hidden="true" />
            </Button>
          </DropdownMenuTrigger>
          <DropdownMenuContent
            align="center"
            collisionPadding={12}
            onCloseAutoFocus={(event) => {
              // Run the choice once the menu has let go of focus: the draft and Lens both take it.
              const chosen = chosenRef.current;
              chosenRef.current = null;
              if (chosen) {
                event.preventDefault();
                chosen();
              }
            }}
          >
            {points.map((point) => (
              <DropdownMenuItem
                key={point.label}
                onSelect={() => {
                  chosenRef.current = point.onSelect;
                }}
              >
                <point.icon aria-hidden="true" />
                {point.label}
              </DropdownMenuItem>
            ))}
          </DropdownMenuContent>
        </DropdownMenu>
      )}
    </div>
  );
}
