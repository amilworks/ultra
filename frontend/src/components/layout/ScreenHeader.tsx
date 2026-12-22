import { createContext, useContext, type ReactNode } from "react";
import { createPortal } from "react-dom";

import { PHONE_MAX, useBreakpoint } from "@/hooks/use-breakpoint";
import { cn } from "@/lib/utils";

/* The phone's top bar belongs to the app shell. A screen puts its one action into it from here, so the
   action keeps the screen's state and is written once. */
const PhoneBarActionSlot = createContext<HTMLElement | null>(null);

export const PhoneBarActionProvider = PhoneBarActionSlot.Provider;

export function PhoneBarAction({ children }: { children: ReactNode }) {
  const slot = useContext(PhoneBarActionSlot);
  return slot ? createPortal(children, slot) : null;
}

/* The other end of the same bar. It holds the button that opens the sidebar, and a screen that has gone one
   level in puts its way back there instead. */
const PhoneBarLeadingSlot = createContext<HTMLElement | null>(null);

export const PhoneBarLeadingProvider = PhoneBarLeadingSlot.Provider;

export function PhoneBarLeading({ children }: { children: ReactNode }) {
  const slot = useContext(PhoneBarLeadingSlot);
  return slot ? createPortal(children, slot) : null;
}

/** True below 720, where the phone form applies. The CSS tokens switch at the same width. */
export function usePhoneForm(): boolean {
  return useBreakpoint(PHONE_MAX);
}

/**
 * The same line at the top of every screen: the name on the gutter, what it holds beside it, and what you
 * can do at the right. On a phone the app's top bar already carries the name, so only `phoneAction` is
 * left, and it moves up there, with `phoneLeading` at the other end while there is somewhere to go back to.
 */
export function ScreenHeader({
  title,
  context,
  actions,
  phoneAction,
  phoneLeading,
  headingLevel: Heading = "h2",
  headingId,
  className,
}: {
  title: ReactNode;
  /** A count, a kind, a size. Never a sentence. */
  context?: ReactNode;
  actions?: ReactNode;
  /** One icon button, 44 by 44. */
  phoneAction?: ReactNode;
  /** The way back, one icon button, 44 by 44. It takes the place of the sidebar button. */
  phoneLeading?: ReactNode;
  headingLevel?: "h1" | "h2";
  headingId?: string;
  className?: string;
}) {
  const isPhone = usePhoneForm();
  if (isPhone) {
    return (
      <>
        {phoneLeading ? <PhoneBarLeading>{phoneLeading}</PhoneBarLeading> : null}
        {phoneAction ? <PhoneBarAction>{phoneAction}</PhoneBarAction> : null}
      </>
    );
  }
  return (
    <header
      data-slot="screen-header"
      className={cn("flex h-(--head) min-w-0 shrink-0 items-center gap-3", className)}
    >
      <Heading id={headingId} data-slot="screen-title" className="min-w-0 truncate text-title text-foreground">
        {title}
      </Heading>
      {context ? (
        // Four down, so 14 on 20 stands on the same line as 20 on 28. The name is the last thing to give way:
        // where they do not both fit, the context is left out whole (it drops to a second line, which is cut)
        // rather than ending in half a number.
        <p
          data-slot="screen-context"
          className="mt-1 flex h-5 min-w-0 shrink-1000 flex-wrap overflow-hidden text-body text-muted-foreground before:h-5 before:content-['']"
        >
          <span className="shrink-0 whitespace-nowrap">{context}</span>
        </p>
      ) : null}
      {actions ? (
        <div data-slot="screen-actions" className="ml-auto flex shrink-0 items-center gap-2">
          {actions}
        </div>
      ) : null}
    </header>
  );
}

/** The row under the header: search, filters, what the screen is showing. */
export function ScreenToolbar({ className, children }: { className?: string; children: ReactNode }) {
  return (
    <div data-slot="screen-toolbar" className={cn("flex min-h-(--control) shrink-0 items-center gap-2", className)}>
      {children}
    </div>
  );
}
