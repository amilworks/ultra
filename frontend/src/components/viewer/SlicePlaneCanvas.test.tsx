import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import type * as ThreeModule from "three";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { UploadViewerInfo } from "@/types";

const { loadSliceBitmap, materials } = vi.hoisted(() => ({
  loadSliceBitmap: vi.fn(),
  materials: [] as Array<{ visible: boolean; map: unknown }>,
}));

vi.mock("three", async () => {
  const actual = await vi.importActual<typeof ThreeModule>("three");
  class WebGLRenderer {
    readonly domElement = document.createElement("canvas");
    outputColorSpace = actual.SRGBColorSpace;
    setPixelRatio() {}
    setClearColor() {}
    setSize() {}
    render() {}
    dispose() {}
  }
  class MeshBasicMaterial extends actual.MeshBasicMaterial {
    constructor(parameters?: ThreeModule.MeshBasicMaterialParameters) {
      super(parameters);
      materials.push(this);
    }
  }
  return { ...actual, MeshBasicMaterial, WebGLRenderer };
});

vi.mock("./sliceImageCache", () => ({
  loadSliceBitmap,
  loadScalarSliceBitmap: vi.fn(),
  sliceBitmapToTexture: (bitmap: unknown) => ({ bitmap, dispose: vi.fn() }),
}));

import { SlicePlaneCanvas } from "./SlicePlaneCanvas";

const descriptor = {
  axis: "z",
  label: "Axial",
  axes: ["Y", "X"],
  pixel_size: { width: 64, height: 64 },
  spacing: { row: 1, col: 1 },
  world_size: { width: 64, height: 64 },
  aspect_ratio: 1,
} as UploadViewerInfo["viewer"]["default_plane"];

const orientationLabels = { top: "A", bottom: "P", left: "R", right: "L" };

const plane = (imageUrl: string) => (
  <SlicePlaneCanvas
    imageUrl={imageUrl}
    descriptor={descriptor}
    title="z-plane"
    orientationLabels={orientationLabels}
  />
);

describe("a slice that is late or does not come", () => {
  beforeEach(() => {
    materials.length = 0;
    loadSliceBitmap.mockReset();
  });
  afterEach(() => vi.useRealTimers());

  it("draws nothing before there is a slice, and says so only when the wait is long enough to see", async () => {
    vi.useFakeTimers();
    let arrive: (bitmap: unknown) => void = () => {};
    loadSliceBitmap.mockReturnValue(new Promise((resolve) => (arrive = resolve)));
    render(plane("/slice?z=1"));

    expect(materials[0].visible).toBe(false);
    act(() => vi.advanceTimersByTime(299));
    expect(screen.queryByText("Loading slice…")).not.toBeInTheDocument();
    act(() => vi.advanceTimersByTime(1));
    expect(screen.getByRole("status")).toHaveTextContent("Loading slice…");

    await act(async () => arrive({ z: 1 }));
    expect(screen.queryByRole("status")).not.toBeInTheDocument();
    expect(materials[0].visible).toBe(true);
  });

  it("takes the slice before it away when one fails, says so, and tries again", async () => {
    loadSliceBitmap.mockResolvedValueOnce({ z: 1 });
    const stage = (src: string) => (
      <div tabIndex={-1} data-testid="stage">
        {plane(src)}
      </div>
    );
    const { rerender } = render(stage("/slice?z=1"));
    await waitFor(() => expect(materials[0].visible).toBe(true));
    expect(screen.getByText("A")).toBeInTheDocument();

    loadSliceBitmap.mockRejectedValueOnce(new Error("500"));
    rerender(stage("/slice?z=2"));
    expect(await screen.findByText("This slice couldn't be loaded")).toBeInTheDocument();
    expect(materials[0].visible).toBe(false);
    expect(screen.queryByText("A")).not.toBeInTheDocument();

    loadSliceBitmap.mockResolvedValueOnce({ z: 2 });
    screen.getByRole("button", { name: "Try again" }).focus();
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    // The button goes, and the keys go on from the picture it stood in.
    expect(screen.getByTestId("stage")).toHaveFocus();
    await waitFor(() => expect(materials[0].visible).toBe(true));
    expect(loadSliceBitmap.mock.calls.map(([url]) => url)).toEqual(["/slice?z=1", "/slice?z=2", "/slice?z=2"]);
    expect(screen.queryByText("This slice couldn't be loaded")).not.toBeInTheDocument();
    expect(materials).toHaveLength(1);
  });

  it("says nothing about a slice the reader has left", async () => {
    let fail: (error: Error) => void = () => {};
    loadSliceBitmap.mockReturnValueOnce(new Promise((_resolve, reject) => (fail = reject)));
    loadSliceBitmap.mockResolvedValueOnce({ z: 2 });
    const { rerender } = render(plane("/slice?z=1"));
    rerender(plane("/slice?z=2"));
    await waitFor(() => expect(materials[0].visible).toBe(true));

    await act(async () => fail(new Error("late")));
    expect(screen.queryByText("This slice couldn't be loaded")).not.toBeInTheDocument();
    expect(materials[0].visible).toBe(true);
  });
});
