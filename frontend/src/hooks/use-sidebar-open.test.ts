import { act, renderHook } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";

import { useSidebarOpen } from "./use-sidebar-open";

afterEach(() => vi.unstubAllGlobals());

/** A window that can be turned. Only the query for a low one can hold in it. */
const turnable = (isLow: boolean) => {
  const media = new EventTarget() as EventTarget & { matches: boolean };
  media.matches = isLow;
  vi.stubGlobal("matchMedia", (query: string) => {
    expect(query).toBe("(max-height: 479.98px) and (max-width: 1079.98px)");
    return media;
  });
  return (next: boolean) =>
    act(() => {
      media.matches = next;
      media.dispatchEvent(new Event("change"));
    });
};

it("starts folded in a low window only, and keeps what was chosen in each of the two", () => {
  const turn = turnable(false);
  const { result } = renderHook(useSidebarOpen);
  const isOpen = () => result.current[0];
  const choose = (open: boolean) => act(() => result.current[1](open));
  expect(isOpen()).toBe(true);
  turn(true);
  expect(isOpen()).toBe(false);
  choose(true);
  expect(isOpen()).toBe(true);
  turn(false);
  choose(false);
  turn(true);
  expect(isOpen()).toBe(true);
  turn(false);
  expect(isOpen()).toBe(false);
});
