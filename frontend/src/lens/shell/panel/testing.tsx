/** For tests: the panel of an open file, and hands for what is in it. */
import { act, fireEvent, screen, within } from "@testing-library/react";
import { vi } from "vitest";
import type { Report, Vec2 } from "../../engine/protocol";
import type { Edit, LensState } from "../../model/state";
import type { MaskStore } from "../../session/masks";
import { renderInLens, reportOn, sessionFor, type FileLike } from "../../testing";
import { Panel } from "./Panel";

// The whole panel is on the page in each test.
vi.setConfig({ testTimeout: 15_000 });

// A list that opens brings the chosen line into sight. Without a layout there is nothing to do.
Element.prototype.scrollIntoView = () => {};

export const openPanel = (
  like: FileLike,
  change?: Partial<LensState>,
  options?: { picture?: string; hasOthers?: boolean; masks?: MaskStore },
) => {
  const all = sessionFor(like, change, undefined, { masks: options?.masks });
  const { session, engine } = all;
  const report = (next: Report) => act(() => session.onReport(next));
  return {
    ...all,
    ...renderInLens(<Panel isWaiting={false} />, session, options),
    state: () => session.state.get(),
    apply: (edit: Edit) => act(() => session.apply(edit)),
    report,
    /** The engine has drawn everything, and has seen these values in every channel. */
    see: (low: number, high: number) => {
      const whole = reportOn(session);
      const range: Vec2 = [low, high];
      const viewports = whole.viewports.map((viewport) => ({
        ...viewport,
        channels: viewport.channels.map((channel) => ({ ...channel, range })),
      }));
      report({ ...whole, viewports });
    },
    /** The gestures that the engine has been told. It is told once per frame. */
    gestures: async () => {
      await act(() => new Promise((resolve) => requestAnimationFrame(resolve)));
      return engine.told.flatMap((told) => ("gesture" in told ? [told.gesture] : []));
    },
  };
};

/** The names of the groups, from the first to the last. */
export const groups = (): string[] =>
  [...screen.getByRole("complementary", { name: "Controls" }).children].map(
    (group) => group.querySelector("h2, button[aria-expanded], span")?.textContent ?? "",
  );

/** The names of all that have a role, from the first to the last, in a group with a heading or
 * in the whole panel. */
export const namesOf = (role: string, group?: string): (string | null)[] => {
  const place = group ? within(screen.getByRole("region", { name: group })) : screen;
  return place
    .queryAllByRole(role)
    .map((element) => element.getAttribute("aria-label") ?? element.textContent);
};

/** What is marked in a row of buttons of which one is in use. */
export const marked = (choice: string): (string | null)[] =>
  within(screen.getByRole("radiogroup", { name: choice }))
    .queryAllByRole("radio", { checked: true })
    .map(({ textContent }) => textContent);

export const field = (name: string) => screen.getByRole<HTMLInputElement>("textbox", { name });
/** What a slider says that it is at. */
export const at = (slider: string): string | null =>
  screen.getByRole("slider", { name: slider }).getAttribute("aria-valuetext");

export const type = (name: string, typed: string): void => {
  act(() => field(name).focus());
  fireEvent.change(field(name), { target: { value: typed } });
};
export const enter = (name: string, typed: string): void => {
  type(name, typed);
  fireEvent.keyDown(field(name), { key: "Enter" });
};

/** Presses a key and keeps it down. Returns whether the key is left to others. */
export const press = (slider: string, key: string, times = 1): boolean => {
  const handle = screen.getByRole("slider", { name: slider });
  act(() => handle.focus());
  let isLeft = true;
  for (let n = 0; n < times; n += 1) isLeft = fireEvent.keyDown(handle, { key });
  return isLeft;
};
export const release = (slider: string, key: string): void => {
  fireEvent.keyUp(screen.getByRole("slider", { name: slider }), { key });
};

export const click = (role: string, name: string | RegExp): void => {
  fireEvent.click(screen.getByRole(role, { name }));
};

export const open = (list: string): void => {
  fireEvent.keyDown(screen.getByRole("combobox", { name: list }), { key: "ArrowDown" });
};
export const choose = (list: string, option: string): void => {
  open(list);
  click("option", option);
};
