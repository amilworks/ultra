import { useCallback, useState, type Dispatch, type SetStateAction } from "react";

type Kept<T> = { account: string | null; value: T };

/**
 * State that belongs to an account. Whoever signs in next starts with a state of their own, which nothing
 * changes that was begun for somebody else and ends only then.
 */
export function useAccountState<T>(
  account: string | null,
  initialFor: (account: string | null) => T
): [T, Dispatch<SetStateAction<T>>] {
  const [kept, setKept] = useState<Kept<T>>(() => ({ account, value: initialFor(account) }));
  let shown = kept;
  if (kept.account !== account) {
    shown = { account, value: initialFor(account) };
    setKept(shown);
  }
  const setValue = useCallback(
    (next: SetStateAction<T>) =>
      setKept((current) => {
        if (current.account !== account) {
          return current;
        }
        const value = next instanceof Function ? next(current.value) : next;
        return Object.is(value, current.value) ? current : { account, value };
      }),
    [account]
  );
  return [shown.value, setValue];
}
