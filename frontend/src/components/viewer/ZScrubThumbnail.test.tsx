import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { ZScrubThumbnail } from "./ZScrubThumbnail";

const sliceUrlFor = (z: number) => `/slice?z=${z}`;

describe("ZScrubThumbnail", () => {
  it("scrubs through z planes on wheel after hover loads the z count", async () => {
    const loadZCount = vi.fn().mockResolvedValue(10);
    const prefetch = vi.fn();
    render(
      <ZScrubThumbnail
        fileId="f1"
        alt="cells"
        staticThumbnailUrl="/thumb/f1"
        sliceUrlFor={sliceUrlFor}
        loadZCount={loadZCount}
        prefetch={prefetch}
      />,
    );
    const img = screen.getByAltText("cells");
    expect(img).toHaveAttribute("src", "/thumb/f1");

    fireEvent.mouseEnter(img);
    await waitFor(() => expect(loadZCount).toHaveBeenCalledWith("f1"));
    await waitFor(() => expect(img).toHaveAttribute("data-zscrub", "true"));

    fireEvent.wheel(img, { deltaY: 100, deltaMode: 0 });
    expect(img).toHaveAttribute("src", "/slice?z=2");
    expect(img).toHaveAttribute("data-z", "2");
    expect(prefetch).toHaveBeenCalledWith(["/slice?z=0", "/slice?z=1", "/slice?z=3", "/slice?z=4"]);

    fireEvent.wheel(img, { deltaY: -100, deltaMode: 0 });
    expect(img).toHaveAttribute("src", "/slice?z=0");
  });

  it("scrubs through z planes as the cursor moves down the thumbnail", async () => {
    const loadZCount = vi.fn().mockResolvedValue(10);
    const prefetch = vi.fn();
    render(
      <ZScrubThumbnail
        fileId="f1"
        alt="cells"
        staticThumbnailUrl="/thumb/f1"
        sliceUrlFor={sliceUrlFor}
        loadZCount={loadZCount}
        prefetch={prefetch}
      />,
    );
    const img = screen.getByAltText("cells");
    // jsdom returns an all-zero rect; give the thumbnail a real height so the
    // pointer offset maps to a plane.
    vi.spyOn(img, "getBoundingClientRect").mockReturnValue({
      top: 0, left: 0, right: 100, bottom: 100, width: 100, height: 100, x: 0, y: 0, toJSON: () => ({}),
    } as DOMRect);

    fireEvent.mouseEnter(img);
    await waitFor(() => expect(img).toHaveAttribute("data-zscrub", "true"));

    // mousemove is rAF-coalesced (latest-position-wins), so flush a frame before
    // asserting the applied plane.
    fireEvent.mouseMove(img, { clientY: 100 }); // bottom edge -> last plane
    await waitFor(() => expect(img).toHaveAttribute("src", "/slice?z=9"));
    expect(img).toHaveAttribute("data-z", "9");

    fireEvent.mouseMove(img, { clientY: 50 }); // middle -> plane 5
    await waitFor(() => expect(img).toHaveAttribute("src", "/slice?z=5"));

    fireEvent.mouseMove(img, { clientY: 0 }); // top edge -> first plane
    await waitFor(() => expect(img).toHaveAttribute("data-z", "0"));
  });

  it("applies the pointer's entry plane after the lazy z count resolves", async () => {
    let resolveZCount: (count: number) => void = () => undefined;
    const loadZCount = vi.fn(
      () => new Promise<number>((resolve) => {
        resolveZCount = resolve;
      }),
    );
    render(
      <ZScrubThumbnail
        fileId="f1"
        alt="cells"
        staticThumbnailUrl="/thumb/f1"
        sliceUrlFor={sliceUrlFor}
        loadZCount={loadZCount}
        prefetch={vi.fn()}
      />,
    );
    const img = screen.getByAltText("cells");
    vi.spyOn(img, "getBoundingClientRect").mockReturnValue({
      top: 0, left: 0, right: 100, bottom: 100, width: 100, height: 100, x: 0, y: 0, toJSON: () => ({}),
    } as DOMRect);

    // A real pointer enters once and can stop moving while viewer metadata is
    // still loading. The resolved stack must honor that original position.
    fireEvent.mouseEnter(img, { clientY: 75 });
    resolveZCount(10);

    await waitFor(() => expect(img).toHaveAttribute("src", "/slice?z=7"));
    expect(img).toHaveAttribute("data-z", "7");
  });

  it("reapplies the entry plane when returning with a cached z count", async () => {
    render(
      <ZScrubThumbnail
        fileId="f1"
        alt="cells"
        staticThumbnailUrl="/thumb/f1"
        sliceUrlFor={sliceUrlFor}
        loadZCount={vi.fn().mockResolvedValue(10)}
        prefetch={vi.fn()}
      />,
    );
    const img = screen.getByAltText("cells");
    vi.spyOn(img, "getBoundingClientRect").mockReturnValue({
      top: 0, left: 0, right: 100, bottom: 100, width: 100, height: 100, x: 0, y: 0, toJSON: () => ({}),
    } as DOMRect);

    fireEvent.mouseEnter(img, { clientY: 75 });
    await waitFor(() => expect(img).toHaveAttribute("src", "/slice?z=7"));
    fireEvent.mouseLeave(img);
    expect(img).toHaveAttribute("src", "/thumb/f1");

    fireEvent.mouseEnter(img, { clientY: 25 });
    await waitFor(() => expect(img).toHaveAttribute("src", "/slice?z=2"));
  });

  it("does not scrub a flat (single-plane) image", async () => {
    const loadZCount = vi.fn().mockResolvedValue(1);
    render(
      <ZScrubThumbnail
        fileId="f2"
        alt="flat"
        staticThumbnailUrl="/thumb/f2"
        sliceUrlFor={sliceUrlFor}
        loadZCount={loadZCount}
        prefetch={vi.fn()}
      />,
    );
    const img = screen.getByAltText("flat");
    fireEvent.mouseEnter(img);
    await waitFor(() => expect(loadZCount).toHaveBeenCalled());
    await waitFor(() => expect(img).toHaveAttribute("data-zscrub", "false"));

    fireEvent.wheel(img, { deltaY: 100, deltaMode: 0 });
    expect(img).toHaveAttribute("src", "/thumb/f2");
  });

  it("resets to the static thumbnail when the pointer leaves", async () => {
    const loadZCount = vi.fn().mockResolvedValue(8);
    render(
      <ZScrubThumbnail
        fileId="f3"
        alt="stack"
        staticThumbnailUrl="/thumb/f3"
        sliceUrlFor={sliceUrlFor}
        loadZCount={loadZCount}
        prefetch={vi.fn()}
      />,
    );
    const img = screen.getByAltText("stack");
    fireEvent.mouseEnter(img);
    await waitFor(() => expect(img).toHaveAttribute("data-zscrub", "true"));
    fireEvent.wheel(img, { deltaY: 100, deltaMode: 0 });
    expect(img).toHaveAttribute("src", "/slice?z=2");

    fireEvent.mouseLeave(img);
    expect(img).toHaveAttribute("src", "/thumb/f3");
    expect(img).toHaveAttribute("data-z", "0");
  });

  it("restores the static thumbnail after a failed dynamic slice without failing the card", async () => {
    const onError = vi.fn();
    const dynamicSliceUrl = vi.fn(sliceUrlFor);
    render(
      <ZScrubThumbnail
        fileId="f4"
        alt="recovering stack"
        staticThumbnailUrl="/thumb/f4"
        sliceUrlFor={dynamicSliceUrl}
        loadZCount={vi.fn().mockResolvedValue(8)}
        prefetch={vi.fn()}
        onError={onError}
      />,
    );
    const img = screen.getByAltText("recovering stack");
    fireEvent.mouseEnter(img);
    await waitFor(() => expect(img).toHaveAttribute("data-zscrub", "true"));
    fireEvent.wheel(img, { deltaY: 100, deltaMode: 0 });
    expect(img).toHaveAttribute("src", "/slice?z=2");

    fireEvent.error(img);
    expect(img).toHaveAttribute("src", "/thumb/f4");
    expect(img).toHaveAttribute("data-z", "0");
    expect(onError).not.toHaveBeenCalled();
    expect(img).toHaveAttribute("data-zscrub", "false");

    const callsAfterFailure = dynamicSliceUrl.mock.calls.length;
    fireEvent.wheel(img, { deltaY: 100, deltaMode: 0 });
    expect(dynamicSliceUrl).toHaveBeenCalledTimes(callsAfterFailure);
    expect(img).toHaveAttribute("src", "/thumb/f4");

    fireEvent.error(img);
    expect(onError).toHaveBeenCalledTimes(1);
  });

  it("tries again when the pointer comes back, until three slices in a row have failed", async () => {
    render(
      <ZScrubThumbnail
        fileId="f6"
        alt="busy stack"
        staticThumbnailUrl="/thumb/f6"
        sliceUrlFor={sliceUrlFor}
        loadZCount={vi.fn().mockResolvedValue(8)}
        prefetch={vi.fn()}
      />,
    );
    const img = screen.getByAltText("busy stack");
    const comeBackAndTurn = () => {
      fireEvent.mouseLeave(img);
      fireEvent.mouseEnter(img);
      fireEvent.wheel(img, { deltaY: 100, deltaMode: 0 });
    };
    fireEvent.mouseEnter(img);
    await waitFor(() => expect(img).toHaveAttribute("data-zscrub", "true"));
    for (const fails of [true, true, false, true, true, true]) {
      comeBackAndTurn();
      expect(img).toHaveAttribute("src", "/slice?z=2");
      if (fails) {
        fireEvent.error(img);
        expect(img).toHaveAttribute("src", "/thumb/f6");
      } else {
        fireEvent.load(img);
      }
    }
    comeBackAndTurn();
    expect(img).toHaveAttribute("src", "/thumb/f6");
    expect(img).toHaveAttribute("data-zscrub", "false");
  });

  it("asks again how many slices there are when the pointer comes back", async () => {
    const loadZCount = vi.fn().mockRejectedValueOnce(new Error("busy")).mockResolvedValue(8);
    render(
      <ZScrubThumbnail
        fileId="f7"
        alt="late stack"
        staticThumbnailUrl="/thumb/f7"
        sliceUrlFor={sliceUrlFor}
        loadZCount={loadZCount}
        prefetch={vi.fn()}
      />,
    );
    const img = screen.getByAltText("late stack");
    await act(async () => void fireEvent.mouseEnter(img));
    fireEvent.mouseMove(img, { clientY: 10 });
    expect(loadZCount).toHaveBeenCalledTimes(1);
    expect(img).toHaveAttribute("data-zscrub", "false");
    fireEvent.mouseLeave(img);
    await act(async () => void fireEvent.mouseEnter(img));
    expect(loadZCount).toHaveBeenCalledTimes(2);
    expect(img).toHaveAttribute("data-zscrub", "true");
  });

  it("keeps the slice that the wheel has chosen when the list is drawn again", async () => {
    const loadZCount = vi.fn().mockResolvedValue(100);
    // Like the list, which makes new functions each time.
    const inList = () => (
      <ZScrubThumbnail
        fileId="f8"
        alt="deep stack"
        staticThumbnailUrl="/thumb/f8"
        sliceUrlFor={(z) => sliceUrlFor(z)}
        loadZCount={(id) => loadZCount(id)}
        prefetch={() => undefined}
      />
    );
    const { rerender } = render(inList());
    const img = screen.getByAltText("deep stack");
    vi.spyOn(img, "getBoundingClientRect").mockReturnValue({
      top: 0, left: 0, right: 100, bottom: 100, width: 100, height: 100, x: 0, y: 0, toJSON: () => ({}),
    } as DOMRect);
    fireEvent.mouseEnter(img, { clientY: 10 });
    await waitFor(() => expect(img).toHaveAttribute("data-z", "10"));
    fireEvent.wheel(img, { deltaY: 100, deltaMode: 0 });
    const chosen = img.getAttribute("data-z");
    expect(chosen).not.toBe("10");
    rerender(inList());
    await act(async () => void (await new Promise((resolve) => setTimeout(resolve, 50))));
    expect(img).toHaveAttribute("data-z", chosen);
  });

  it("reenables dynamic slices only when the static thumbnail identity changes", async () => {
    const loadZCount = vi.fn().mockResolvedValue(8);
    const dynamicSliceUrl = vi.fn(sliceUrlFor);
    const { rerender } = render(
      <ZScrubThumbnail
        fileId="f5"
        alt="identity stack"
        staticThumbnailUrl="/thumb/f5?sha=old"
        sliceUrlFor={dynamicSliceUrl}
        loadZCount={loadZCount}
        prefetch={vi.fn()}
      />,
    );
    let img = screen.getByAltText("identity stack");
    fireEvent.mouseEnter(img);
    await waitFor(() => expect(img).toHaveAttribute("data-zscrub", "true"));
    fireEvent.wheel(img, { deltaY: 100, deltaMode: 0 });
    fireEvent.error(img);
    const callsAfterFailure = dynamicSliceUrl.mock.calls.length;
    fireEvent.wheel(img, { deltaY: 100, deltaMode: 0 });
    expect(dynamicSliceUrl).toHaveBeenCalledTimes(callsAfterFailure);

    rerender(
      <ZScrubThumbnail
        fileId="f5"
        alt="identity stack"
        staticThumbnailUrl="/thumb/f5?sha=new"
        sliceUrlFor={dynamicSliceUrl}
        loadZCount={loadZCount}
        prefetch={vi.fn()}
      />,
    );
    img = screen.getByAltText("identity stack");
    expect(img).toHaveAttribute("src", "/thumb/f5?sha=new");
    fireEvent.mouseEnter(img);
    await waitFor(() => expect(img).toHaveAttribute("data-zscrub", "true"));
    fireEvent.wheel(img, { deltaY: 100, deltaMode: 0 });
    expect(dynamicSliceUrl.mock.calls.length).toBeGreaterThan(callsAfterFailure);
    expect(img).toHaveAttribute("src", "/slice?z=2");
    expect(loadZCount).toHaveBeenCalledTimes(2);
  });
});
