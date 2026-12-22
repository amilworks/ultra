import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import type * as ThreeModule from "three";
import { beforeEach, describe, expect, it, vi } from "vitest";

import type { UploadViewerInfo } from "@/types";

const { drawn, loadSliceBitmap, meshes, webgl } = vi.hoisted(() => ({
  /** Whether the plane was visible each time the canvas was drawn. */
  drawn: [] as boolean[],
  loadSliceBitmap: vi.fn(),
  meshes: [] as Array<{ visible: boolean }>,
  webgl: { available: true },
}));

vi.mock("three", async () => {
  const actual = await vi.importActual<typeof ThreeModule>("three");
  class WebGLRenderer {
    readonly domElement = document.createElement("canvas");
    constructor() {
      if (!webgl.available) {
        throw new Error("no context");
      }
    }
    setPixelRatio() {}
    setClearColor() {}
    setSize() {}
    render() {
      drawn.push(meshes[0].visible);
    }
    dispose() {}
    forceContextLoss() {}
  }
  class Mesh extends actual.Mesh {
    constructor(geometry?: ThreeModule.BufferGeometry, material?: ThreeModule.Material) {
      super(geometry, material);
      meshes.push(this);
    }
  }
  return { ...actual, Mesh, WebGLRenderer };
});

vi.mock("./sliceImageCache", () => ({
  loadSliceBitmap,
  loadScalarSliceBitmap: vi.fn(),
  sliceBitmapToTexture: () => ({ image: { width: 64, height: 64 }, dispose: vi.fn() }),
}));

import { DirectPlaneImage } from "./DirectPlaneImage";

const descriptor = {
  axis: "z",
  label: "Axial",
  axes: ["Y", "X"],
  pixel_size: { width: 64, height: 64 },
  spacing: { row: 1, col: 1 },
  world_size: { width: 64, height: 64 },
  aspect_ratio: 1,
} as UploadViewerInfo["viewer"]["default_plane"];

const plane = (imageUrl: string) => (
  <DirectPlaneImage
    imageUrl={imageUrl}
    descriptor={descriptor}
    title="2d-plane"
    orientationLabels={{ top: "A", bottom: "P", left: "R", right: "L" }}
  />
);

const lastDrawn = () => drawn[drawn.length - 1];

describe("a 2D picture that does not come", () => {
  beforeEach(() => {
    drawn.length = 0;
    meshes.length = 0;
    webgl.available = true;
    loadSliceBitmap.mockReset();
  });

  it("takes the slice before it away, says so, and tries again", async () => {
    loadSliceBitmap.mockResolvedValueOnce({ z: 1 });
    const { rerender } = render(plane("/slice?z=1"));
    await waitFor(() => expect(lastDrawn()).toBe(true));
    expect(screen.getByText("A")).toBeInTheDocument();

    loadSliceBitmap.mockRejectedValueOnce(new Error("500"));
    rerender(plane("/slice?z=2"));
    expect(await screen.findByText("This image couldn't be loaded")).toBeInTheDocument();
    expect(lastDrawn()).toBe(false);
    expect(screen.queryByText("A")).not.toBeInTheDocument();

    loadSliceBitmap.mockResolvedValueOnce({ z: 2 });
    const again = screen.getByRole("button", { name: "Try again" });
    // A press there must not start a drag: the picture would take the pointer, and the click with it.
    const capture = vi.fn();
    screen.getByRole("group", { name: "2d-plane image viewer" }).setPointerCapture = capture;
    fireEvent.pointerDown(again);
    expect(capture).not.toHaveBeenCalled();
    fireEvent.click(again);
    await waitFor(() => expect(lastDrawn()).toBe(true));
    expect(loadSliceBitmap.mock.calls.map(([url]) => url)).toEqual(["/slice?z=1", "/slice?z=2", "/slice?z=2"]);
    expect(screen.queryByText("This image couldn't be loaded")).not.toBeInTheDocument();
    expect(screen.getByText("A")).toBeInTheDocument();
  });

  it("offers to try again when it is the first one, with no broken picture in its place", async () => {
    loadSliceBitmap.mockRejectedValueOnce(new Error("500"));
    render(plane("/slice?z=1"));
    expect(await screen.findByRole("button", { name: "Try again" })).toBeInTheDocument();
    expect(screen.queryByRole("img")).not.toBeInTheDocument();
  });

  it("shows the plain picture where nothing can be drawn", async () => {
    webgl.available = false;
    render(plane("/slice?z=1"));
    await act(async () => {});
    expect(screen.getByRole("img", { name: "2d-plane" })).toHaveAttribute("src", "/slice?z=1");
    expect(screen.getByText("A")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Try again" })).not.toBeInTheDocument();
  });
});
