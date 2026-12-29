import { act, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { createStore, isAlike, useStore, useWhole, type Store } from "./store";

describe("a store", () => {
  it("tells everybody who follows it about a new value, and nobody about the same", () => {
    const store = createStore(1);
    const [one, other] = [vi.fn(), vi.fn()];
    store.subscribe(one);
    const stop = store.subscribe(other);
    store.set(2);
    store.set(2);
    expect(store.get()).toBe(2);
    expect([one, other].map(({ mock }) => mock.calls.length)).toEqual([1, 1]);
    stop();
    store.set(3);
    expect([one, other].map(({ mock }) => mock.calls.length)).toEqual([2, 1]);
  });

  it("tells nothing to somebody who was stopped a moment ago", () => {
    const store = createStore(1);
    const late = vi.fn();
    store.subscribe(() => stop());
    const stop = store.subscribe(late);
    store.set(2);
    expect(late).not.toHaveBeenCalled();
  });
});

describe("two values are alike", () => {
  it("if every number and word in them is the same", () => {
    expect(isAlike({ a: [1, "x"], b: null }, { b: null, a: [1, "x"] })).toBe(true);
    expect(isAlike(Number.NaN, Number.NaN)).toBe(true);
  });

  it.each<[unknown, unknown]>([
    [[1, 2], [1, 3]],
    [[1, 2], [1, 2, 3]],
    [{ a: 1 }, { a: "1" }],
    [{ a: 1 }, { b: 1 }],
    [{ a: undefined }, { b: undefined }],
    [{ a: { b: [1] } }, { a: { b: [2] } }],
    [[], {}],
    [null, {}],
    [0, null],
    [0, {}],
    ["", []],
  ])("but not %j and %j", (a, b) => {
    expect(isAlike(a, b)).toBe(false);
    expect(isAlike(b, a)).toBe(false);
  });
});

interface Seen {
  slice: number;
  time: number;
}

/** Shows what `select` finds, and counts how often it was rendered. */
const show = (store: Store<Seen>, select: (seen: Seen) => unknown) => {
  const rendered = vi.fn();
  function Part({ of }: { of: Store<Seen> }) {
    rendered();
    return <p>{JSON.stringify(useStore(of, select))}</p>;
  }
  const view = render(<Part of={store} />);
  return { rendered, follow: (other: Store<Seen>) => view.rerender(<Part of={other} />) };
};

describe("a part of the screen", () => {
  it("renders again only if what it reads has changed", () => {
    const store = createStore({ slice: 1, time: 1 });
    const { rendered } = show(store, ({ slice }) => ({ slice, isFirst: slice === 0 }));
    act(() => store.set({ slice: 1, time: 2 }));
    act(() => store.set({ slice: 1, time: 3 }));
    expect(rendered).toHaveBeenCalledTimes(1);
    act(() => store.set({ slice: 0, time: 3 }));
    expect(rendered).toHaveBeenCalledTimes(2);
    expect(screen.getByText('{"slice":0,"isFirst":true}')).toBeInTheDocument();
  });

  it("follows another store as soon as it is given one", () => {
    const [one, other] = [createStore({ slice: 1, time: 1 }), createStore({ slice: 7, time: 1 })];
    const { follow } = show(one, ({ slice }) => slice);
    follow(other);
    expect(screen.getByText("7")).toBeInTheDocument();
    act(() => one.set({ slice: 2, time: 1 }));
    expect(screen.getByText("7")).toBeInTheDocument();
    act(() => other.set({ slice: 8, time: 1 }));
    expect(screen.getByText("8")).toBeInTheDocument();
  });

  it("can read the whole value", () => {
    const store = createStore("one");
    function Part() {
      return <p>{useWhole(store)}</p>;
    }
    render(<Part />);
    act(() => store.set("other"));
    expect(screen.getByText("other")).toBeInTheDocument();
  });
});
