import { Suspense, lazy, useEffect, useState, type ComponentType } from "react";
import { Check, CircleAlert } from "lucide-react";

import { buttonVariants } from "@/components/ui/button";
import { loadSonnerModule } from "@/lib/toast";

const LazyToaster = lazy(async () => {
  const module = await loadSonnerModule();
  return {
    default: module.Toaster as ComponentType<any>,
  };
});

/* A toast is a float like any other: raised ground, ink words. Only the icon of a problem is red, and
   nothing is green, because a thing that worked is not news. */
const TOAST_CLASSES = {
  toast:
    "group/toast flex min-h-(--control-lg) w-(--width) items-center gap-2 rounded-card border border-raised-edge bg-popover bg-clip-padding py-1 pr-1 pl-4 text-body text-popover-foreground shadow-(--shadow)",
  icon: "shrink-0 text-ink-secondary [&>svg]:size-4",
  content: "min-w-0 flex-1 py-2 pr-2",
  title: "text-body [overflow-wrap:anywhere]",
  description: "text-small text-ink-secondary [overflow-wrap:anywhere]",
  actionButton: buttonVariants({ variant: "ghost" }),
  cancelButton: buttonVariants({ variant: "ghost" }),
  error: "[&_[data-icon]]:text-destructive",
};

export function DeferredToaster({ theme }: { theme: "light" | "dark" }) {
  const [ready, setReady] = useState(false);

  useEffect(() => {
    if (typeof window === "undefined") {
      return;
    }

    const show = () => setReady(true);
    if (typeof window.requestIdleCallback === "function") {
      const idleId = window.requestIdleCallback(show, { timeout: 3_000 });
      return () => window.cancelIdleCallback(idleId);
    }

    const timeoutId = window.setTimeout(show, 1_200);
    return () => window.clearTimeout(timeoutId);
  }, []);

  if (!ready) {
    return null;
  }

  return (
    <Suspense fallback={null}>
      <LazyToaster
        theme={theme}
        position="bottom-right"
        style={{ zIndex: "var(--layer-toast)" }}
        icons={{ success: <Check aria-hidden />, error: <CircleAlert aria-hidden /> }}
        toastOptions={{ unstyled: true, duration: 4200, classNames: TOAST_CLASSES }}
      />
    </Suspense>
  );
}
