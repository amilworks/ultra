/** A value that parts of the screen follow, each only as far as it shows something of it. */
import { useCallback, useRef, useSyncExternalStore } from "react";

export interface Store<T> {
  get(): T;
  set(next: T): void;
  /** Returns how to stop. */
  subscribe(listener: () => void): () => void;
}

export const createStore = <T>(first: T): Store<T> => {
  let value = first;
  const listeners = new Set<() => void>();
  return {
    get: () => value,
    set: (next) => {
      if (Object.is(next, value)) return;
      value = next;
      for (const listener of [...listeners]) {
        // One before it may have stopped it.
        if (listeners.has(listener)) listener();
      }
    },
    subscribe: (listener) => {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
  };
};

/** Whether two values look the same on the screen: the same down to every number and word in
 * them. For small values only. */
export const isAlike = (a: unknown, b: unknown): boolean => {
  if (Object.is(a, b)) return true;
  if (typeof a !== "object" || typeof b !== "object" || a === null || b === null) return false;
  const [one, other] = [Object.entries(a), Object.entries(b)];
  return (
    Array.isArray(a) === Array.isArray(b) &&
    one.length === other.length &&
    one.every(([key, value]) => key in b && isAlike(value, (b as Record<string, unknown>)[key]))
  );
};

/** The whole value, for one that is replaced and never changed. */
export const useWhole = <T>(store: Store<T>): T =>
  useSyncExternalStore(store.subscribe, store.get, store.get);

/** What `select` finds in the value. The component renders again only when that is no longer
 * alike. */
export const useStore = <T, S>(store: Store<T>, select: (value: T) => S): S => {
  const last = useRef<{ store: Store<T>; value: S } | null>(null);
  const read = useCallback(() => {
    const value = select(store.get());
    if (last.current?.store === store && isAlike(last.current.value, value)) {
      return last.current.value;
    }
    last.current = { store, value };
    return value;
  }, [store, select]);
  return useSyncExternalStore(store.subscribe, read, read);
};
