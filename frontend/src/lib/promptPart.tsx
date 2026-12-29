import { useEffect, useState, type ComponentType, type ReactNode } from "react";

/**
 * A component whose code is loaded when it is first shown. `waiting` stands in its place until
 * then. If the code cannot be loaded, the component throws, for an error boundary to answer.
 *
 * `lazy` in a `Suspense` does the same, but React leaves a fallback on screen for at least 300 ms.
 * This is for parts that can have finished their work by then.
 */
export function promptPart<Props extends object>(
  load: () => Promise<ComponentType<Props>>,
  waiting: ReactNode
): ComponentType<Props> {
  /** Shared by all places that show it. */
  let loading: Promise<void> | null = null;
  let loaded: ComponentType<Props> | null = null;
  const begin = (): Promise<void> =>
    (loading ??= load().then((part) => {
      loaded = part;
    }));

  return function PromptPart(props: Props) {
    const [part, setPart] = useState(() => ({ Part: loaded }));
    const [failure, setFailure] = useState<{ reason: unknown } | null>(null);
    // The code is on its way before anything is drawn.
    const [arrival] = useState(begin);
    const { Part } = part;
    useEffect(() => {
      if (Part) return;
      let isShown = true;
      arrival.then(
        () => isShown && setPart({ Part: loaded }),
        (reason: unknown) => isShown && setFailure({ reason })
      );
      return () => {
        isShown = false;
      };
    }, [Part, arrival]);
    if (failure) throw failure.reason;
    return Part ? <Part {...props} /> : waiting;
  };
}
