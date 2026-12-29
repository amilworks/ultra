import { act, renderHook } from "@testing-library/react";
import { expect, it } from "vitest";

import { useAccountState } from "./useAccountState";

it("neither shows the state of one account to the next, nor lets it change that one's", () => {
  const shown: string[] = [];
  const { result, rerender } = renderHook(
    ({ account }: { account: string | null }) => {
      const state = useAccountState(account, (owner) => `kept for ${owner}`);
      shown.push(`${account}: ${state[0]}`);
      return state;
    },
    { initialProps: { account: "anna" as string | null } }
  );
  const [, setForAnna] = result.current;
  act(() => setForAnna((before) => `${before}, changed`));
  expect(result.current[0]).toBe("kept for anna, changed");

  shown.length = 0;
  rerender({ account: "ben" });
  // Something that Anna had begun ends only now.
  act(() => setForAnna("of Anna"));
  expect(new Set(shown)).toEqual(new Set(["ben: kept for ben"]));

  act(() => result.current[1]("of Ben"));
  expect(result.current[0]).toBe("of Ben");
  rerender({ account: null });
  expect(result.current[0]).toBe("kept for null");
});
