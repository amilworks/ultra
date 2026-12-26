import { act, fireEvent, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { LensDataError } from "../../engine/client";
import { putPoint } from "../../model/state";
import { CELLS, reportOn, SCAN, sessionFor } from "../../testing";
import { showStage, standInForBrowser, wait } from "./testing";

standInForBrowser();

describe("the words for what is missing", () => {
  it("are written on the stage and said, and go when nothing is missing any more", () => {
    const { said, draw } = showStage(SCAN);
    const words = "Some parts of this file are damaged";
    draw({}, { problem: "damaged" });
    expect(screen.getByText(words)).toBeInTheDocument();
    draw();
    expect(screen.queryByText(words)).toBeNull();
    expect(said).toEqual([words]);
  });

  it("say that the loading is over to whoever was told about it", async () => {
    const { said, draw } = showStage(SCAN);
    draw({ state: "loading" });
    await wait(2000);
    draw();
    expect(said).toEqual(["Loading", "Loaded"]);
  });

  it("say so, too, once the rest has arrived after some trouble", () => {
    const { said, draw, session } = showStage(SCAN);
    const [{ channels }] = reportOn(session).viewports;
    draw({ channels: channels.map((channel) => ({ ...channel, failed: 2 })) });
    // The words go before it has arrived, for example in the next slice.
    draw({ state: "loading" });
    expect(said).toHaveLength(1);
    draw();
    draw({}, { problem: "signed-out" });
    draw();
    draw({}, { problem: "offline" });
    draw();
    expect(said).toEqual([
      "Some parts couldn’t be loaded",
      "Loaded",
      "Your session has ended",
      "Loaded",
      "The server doesn’t answer. Parts that were loaded stay visible",
      "Loaded",
    ]);
  });

  it("say once that the file is being prepared, and not each time how far it is", () => {
    const { said, draw, session } = showStage(SCAN);
    draw();
    for (const progress of [0.42, 0.43, 0.44]) {
      act(() => session.notices.setPreparing({ progress }));
    }
    expect(screen.getByText("Preparing this file · 44%")).toBeInTheDocument();
    act(() => session.notices.setPreparing(null));
    expect(said).toEqual(["Preparing this file", "Loaded"]);
  });

  it("are in a saved picture, unless that has everything and they wait for more", async () => {
    const { draw, engine, session, apply } = showStage(SCAN);
    const isSaved = (words: string) =>
      screen.getByText(words).closest("[data-in-picture]") !== null;
    act(() => session.notices.setPreparing({ progress: 0.17 }));
    expect(isSaved("Preparing this file · 17%")).toBe(false);
    // Now a part of it is not there yet.
    draw({ state: "loading" });
    expect(isSaved("Preparing this file · 17%")).toBe(true);
    act(() => session.notices.setPreparing(null));
    // Only a value could not be read.
    apply(putPoint([256, 256, 20]));
    engine.probes[0].fail(new LensDataError("signed-out", "401"));
    await wait(0);
    expect(isSaved("Your session has ended")).toBe(false);
  });

  it("are said once, also if they are there before the picture", () => {
    const { said, draw } = showStage(SCAN, { projection: "maximum", thickness: 10 });
    const coarse = reportOn(sessionFor(SCAN).session).viewports[0].detail;
    const detail = { ...coarse, level: 1, reduction: "mean" as const };
    draw({ state: "preview", detail });
    draw({ detail });
    expect(said).toEqual(["Small spots may be missing"]);
  });

  it("say nothing more about a file that is closed", () => {
    const { said, draw, session } = showStage(SCAN);
    draw({}, { problem: "offline" });
    act(() => session.close());
    expect(said).toHaveLength(1);
  });

  it("open a file again that has changed", () => {
    const { draw, controller } = showStage(SCAN);
    const reopen = vi.spyOn(controller, "reopen").mockResolvedValue();
    draw({}, { problem: "changed" });
    fireEvent.click(screen.getByRole("button", { name: "Open again" }));
    expect(reopen).toHaveBeenCalledTimes(1);
  });

  it("lead to another tab to sign in, so that nothing is lost here", () => {
    const { draw } = showStage(SCAN);
    draw({}, { problem: "signed-out" });
    const link = screen.getByRole("link", { name: "Sign in again" });
    expect(link).toHaveAttribute("href", "/");
    expect(link).toHaveAttribute("target", "_blank");
  });

  it("try again what could not be loaded", () => {
    const { draw, engine, session } = showStage(SCAN);
    const [{ channels }] = reportOn(session).viewports;
    draw({ channels: channels.map((channel) => ({ ...channel, failed: 2 })) });
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(engine.told).toContainEqual({ retry: true });
  });

  it("load full detail where small spots may be missing", () => {
    const { draw, session } = showStage(CELLS, { view: "volume" });
    const [{ detail }] = reportOn(session).viewports;
    draw({ detail: { ...detail, level: 1, reduction: "mean" } });
    fireEvent.click(screen.getByRole("button", { name: "Full detail" }));
    expect(session.state.get().volume.isFullDetail).toBe(true);
  });
});
