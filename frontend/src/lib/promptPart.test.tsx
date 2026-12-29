import { act, render, screen } from "@testing-library/react";
import { StrictMode, type ComponentType } from "react";
import { createRoot } from "react-dom/client";
import { describe, expect, it, vi } from "vitest";

import { ErrorBoundary } from "@/components/ErrorBoundary";
import { promptPart } from "./promptPart";

const Name = ({ name }: { name: string }) => <p>I am {name}</p>;

/** A part whose code arrives when the test says so. */
const build = () => {
  let arrive!: (part: ComponentType<{ name: string }>) => void;
  let fail!: (error: Error) => void;
  const load = vi.fn(
    () =>
      new Promise<ComponentType<{ name: string }>>((resolve, reject) => {
        arrive = resolve;
        fail = reject;
      })
  );
  const Part = promptPart(load, <p>Loading</p>);
  return {
    Part,
    load,
    arrive: () => act(async () => arrive(Name)),
    fail: () => act(async () => fail(new Error("offline"))),
  };
};

describe("promptPart", () => {
  it("shows the part once its code is there, with the newest properties", async () => {
    const { Part, load, arrive } = build();
    expect(load).not.toHaveBeenCalled();
    const { rerender } = render(<Part name="A" />, { wrapper: StrictMode });
    expect(screen.getByText("Loading")).toBeVisible();
    rerender(<Part name="B" />);
    await arrive();
    expect(screen.getByText("I am B")).toBeVisible();
    expect(screen.queryByText("Loading")).toBeNull();
    expect(load).toHaveBeenCalledTimes(1);
  });

  it("does not hold it back, as React does with the content of a `Suspense`", async () => {
    // As in the application: outside of `act`, where React's own clock counts. It stands still.
    vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", false);
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout", "performance"] });
    const work = async () => {
      for (let turn = 0; turn < 20; turn += 1) await new Promise(setImmediate);
    };
    let arrive!: (part: typeof Name) => void;
    const Part = promptPart(
      () => new Promise<typeof Name>((resolve) => (arrive = resolve)),
      <p>Loading</p>
    );
    const place = document.createElement("div");
    const root = createRoot(place);
    try {
      root.render(<Part name="A" />);
      await work();
      expect(place).toHaveTextContent("Loading");
      arrive(Name);
      await work();
      expect(place).toHaveTextContent("I am A");
    } finally {
      root.unmount();
      vi.useRealTimers();
      vi.unstubAllGlobals();
    }
  });

  it("is there at once the next time", async () => {
    const { Part, load, arrive } = build();
    const first = render(<Part name="A" />);
    await arrive();
    first.unmount();
    render(<Part name="B" />);
    expect(screen.getByText("I am B")).toBeVisible();
    expect(load).toHaveBeenCalledTimes(1);
  });

  it("can go before its code comes", async () => {
    const { Part, arrive } = build();
    render(<Part name="A" />).unmount();
    await arrive();
    render(<Part name="B" />);
    expect(screen.getByText("I am B")).toBeVisible();
  });

  it("throws in its place if the code cannot be loaded", async () => {
    vi.spyOn(console, "error").mockImplementation(() => undefined);
    const { Part, fail } = build();
    render(
      <ErrorBoundary fallback={({ error }) => <p>No code: {error.message}</p>}>
        <Part name="A" />
      </ErrorBoundary>
    );
    await fail();
    expect(screen.getByText("No code: offline")).toBeVisible();
  });
});
