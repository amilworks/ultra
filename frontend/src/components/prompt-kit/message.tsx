import { Button } from "@/components/ui/button";
import { Tip } from "@/components/ui/tooltip";
import { cn } from "@/lib/utils";
import React from "react";
import { LazyMarkdown } from "./lazy-markdown";
import type { MarkdownProps } from "./markdown";

export type MessageProps = {
  children: React.ReactNode;
  className?: string;
} & React.HTMLProps<HTMLDivElement>;

export function Message({
  children,
  className,
  ...props
}: MessageProps) {
  return (
    <div className={cn("pk-message flex gap-3", className)} {...props}>
      {children}
    </div>
  );
}

export type MessageContentProps = {
  children: React.ReactNode;
  markdown?: boolean;
  className?: string;
} & Omit<MarkdownProps, "children" | "className"> &
  React.HTMLAttributes<HTMLDivElement>;

export function MessageContent({
  children,
  markdown = false,
  className,
  components,
  id,
  ...props
}: MessageContentProps) {
  const classNames = cn(
    "pk-message-content text-foreground break-words whitespace-normal",
    className
  );

  if (markdown) {
    const markdownText = typeof children === "string" ? children : String(children ?? "");
    return (
      <React.Suspense
        fallback={
          <div id={id} className={classNames} {...props}>
            <div className="pk-message-content-plain whitespace-pre-wrap">
              {markdownText}
            </div>
          </div>
        }
      >
        <LazyMarkdown id={id} components={components} className={classNames}>
          {markdownText}
        </LazyMarkdown>
      </React.Suspense>
    );
  }

  return (
    <div id={id} className={classNames} {...props}>
      <div className="pk-message-content-plain">{children}</div>
    </div>
  );
}

export type MessageActionsProps = {
  /** Whose message it is: a question's actions sit under its end, an answer's under its start. */
  from: "user" | "assistant";
  /** The last turn keeps its actions in sight. Every other row shows them on hover and focus. */
  pinned?: boolean;
  /** The answer is still being written: the row keeps its place and shows nothing. */
  waiting?: boolean;
  children: React.ReactNode;
};

export function MessageActions({ from, pinned = false, waiting = false, children }: MessageActionsProps) {
  return (
    <div
      className="chat-message-actions"
      data-role={from}
      data-pinned={pinned || undefined}
      data-waiting={waiting || undefined}
    >
      {children}
    </div>
  );
}

export type MessageActionProps = Omit<React.ComponentProps<"button">, "aria-label"> & {
  /** Says what it does, and once done, that it is done. It is the accessible name. */
  label: string;
  /** The shorter words beside the pointer. */
  tip: string;
};

export function MessageAction({ label, tip, className, children, ...props }: MessageActionProps) {
  return (
    <Tip label={tip}>
      <Button
        type="button"
        variant="ghost"
        size="icon"
        aria-label={label}
        className={cn("text-muted-foreground", className)}
        {...props}
      >
        {children}
      </Button>
    </Tip>
  );
}
