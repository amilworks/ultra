import { fireEvent, render, screen, within } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import { StageProblem } from "./StageProblem";

const show = (props: Partial<Parameters<typeof StageProblem>[0]>) => {
  const onRetry = vi.fn();
  const onUsePrevious = vi.fn();
  render(<StageProblem problem="unavailable" {...{ onRetry, onUsePrevious, ...props }} />);
  const alert = screen.getByRole("alert");
  const offers = ["button", "link"].flatMap((role) => within(alert).queryAllByRole(role));
  return { alert, offers: offers.map(({ textContent }) => textContent), onRetry, onUsePrevious };
};

it.each([
  ["unavailable", "This file couldn’t be opened", ["Try again"]],
  ["signed-out", "Your session has ended", ["Sign in again"]],
  ["not-found", "This file is not here, or not shared with you", []],
  ["download", "The viewer couldn’t be loaded", ["Try again"]],
  ["unstable", "The picture stopped working", ["Try again", "Use the previous viewer"]],
] as const)("says what is wrong, and what can be done: %s", (problem, title, actions) => {
  const { alert, offers } = show({ problem });
  expect(alert).toHaveTextContent(title);
  expect(offers).toEqual(actions);
});

it("does what it offers", () => {
  const { onRetry, onUsePrevious } = show({ problem: "unstable" });
  fireEvent.click(screen.getByRole("button", { name: "Try again" }));
  expect(onRetry).toHaveBeenCalledOnce();
  fireEvent.click(screen.getByRole("button", { name: "Use the previous viewer" }));
  expect(onUsePrevious).toHaveBeenCalledOnce();
});

it("calls the other viewer by its name, if it has one", () => {
  const { offers } = show({ problem: "unstable", previousName: "the player" });
  expect(offers).toEqual(["Try again", "Use the player"]);
});

it("offers no other viewer for a file that only this one can show", () => {
  expect(show({ problem: "unstable", onUsePrevious: null }).offers).toEqual(["Try again"]);
});

it("lets somebody sign in on another page, so that nothing that was set is lost", () => {
  show({ problem: "signed-out" });
  expect(screen.getByRole("link", { name: "Sign in again" })).toHaveAttribute("target", "_blank");
});
