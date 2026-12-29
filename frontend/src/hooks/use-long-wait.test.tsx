import { act, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import { useLongWait } from "./use-long-wait";

beforeEach(() => vi.useFakeTimers());
afterEach(() => vi.useRealTimers());

const Wait = ({ words = "Opening" }) => <p>{useLongWait(words) ? "long" : "short"}</p>;
const pass = (ms: number) => act(() => vi.advanceTimersByTime(ms));

it("is long after two seconds", () => {
  render(<Wait />);
  pass(1999);
  expect(screen.getByText("short")).toBeInTheDocument();
  pass(1);
  expect(screen.getByText("long")).toBeInTheDocument();
});

it("goes on where another with the same words ends, and is long at once if that one was", () => {
  const { rerender } = render(<Wait key="file" />);
  pass(1500);
  rerender(<Wait key="viewer" />);
  pass(500);
  expect(screen.getByText("long")).toBeInTheDocument();
  rerender(<Wait key="picture" />);
  expect(screen.getByText("long")).toBeInTheDocument();
});

it.each([
  ["with other words", 0, "Signing in"],
  ["after a pause", 150, "Opening"],
])("begins anew %s", (_, pause, words) => {
  const { rerender } = render(<Wait />);
  pass(1500);
  rerender(<p>open</p>);
  pass(pause);
  rerender(<Wait words={words} />);
  pass(1500);
  expect(screen.getByText("short")).toBeInTheDocument();
});
