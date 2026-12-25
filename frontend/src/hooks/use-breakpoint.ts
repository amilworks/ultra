import * as React from "react";

/** The phone form applies below this width. Same value as BREAKPOINT.phone in design-system/tokens.mjs. */
export const PHONE_MAX = 720;

const getServerSnapshot = (): boolean => false;

/** Whether a media query holds. `holds` may answer in its place; then the query only says when to
 * ask again. */
export function useMedia(query: string, holds = () => window.matchMedia(query).matches) {
  const subscribe = React.useCallback(
    (onStoreChange: () => void) => {
      const media = window.matchMedia(query);
      media.addEventListener("change", onStoreChange);
      return () => media.removeEventListener("change", onStoreChange);
    },
    [query]
  );

  return React.useSyncExternalStore(subscribe, holds, getServerSnapshot);
}

export function useBreakpoint(breakpoint: number) {
  return useMedia(`(max-width: ${breakpoint - 1}px)`, () => window.innerWidth < breakpoint);
}
