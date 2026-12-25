import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { ReviewFrame } from "@/features/training/review";
import { nearestCorner, ReviewImage } from "./ReviewImage";

const box = { x: 100, y: 100, width: 40, height: 20 };
const frame = {
  frame_id: "frame-a",
  source_name: "survey.JPG",
  source_sha256: "a".repeat(64),
  width: 400,
  height: 300,
  revision: 1,
  proposals: [{ id: "p", class_name: "prairie_dog", box }],
  annotations: [],
} as unknown as ReviewFrame;

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("nearestCorner", () => {
  it("takes the closest corner within reach, and none beyond it", () => {
    expect(nearestCorner(box, { x: 95, y: 97 }, 10)).toBe("nw");
    expect(nearestCorner(box, { x: 138, y: 122 }, 10)).toBe("se");
    // Between two corners the closer one wins.
    expect(nearestCorner(box, { x: 122, y: 100 }, 30)).toBe("ne");
    expect(nearestCorner(box, { x: 120, y: 160 }, 10)).toBeUndefined();
  });
});

describe("ReviewImage", () => {
  it("keeps its controls under the picture, so nothing covers what has to be judged", () => {
    const { container } = render(
      <ReviewImage
        frame={frame}
        proposal={frame.proposals[0]}
        imageUrl="/a.jpg"
        context="frame"
        editing={null}
        locked={false}
        onEdit={() => {}}
        onLoad={() => {}}
        onError={() => {}}
      />,
    );
    const svg = container.querySelector("svg.training-review-image")!;
    const stage = svg.parentElement!;
    const controls = screen.getByRole("group", { name: /^Image navigation/ });
    expect(stage).not.toContainElement(controls);
    expect(stage.compareDocumentPosition(controls)).toBe(Node.DOCUMENT_POSITION_FOLLOWING);

    const before = svg.getAttribute("viewBox");
    const zoomIn = screen.getByRole("button", { name: "Zoom in" });
    // A plus means something new.
    expect(zoomIn.querySelector(".lucide-zoom-in")).toBeInTheDocument();
    fireEvent.click(zoomIn);
    const zoomed = svg.getAttribute("viewBox");
    expect(zoomed).not.toBe(before);
    fireEvent.keyDown(controls, { key: "ArrowRight" });
    expect(svg.getAttribute("viewBox")).not.toBe(zoomed);
    fireEvent.click(screen.getByRole("button", { name: "Reset zoom" }));
    expect(svg.getAttribute("viewBox")).toBe(before);
  });
  it("lets a finger take a corner it lands beside, while a mouse has to hit it", () => {
    const onEdit = vi.fn();
    const { container } = render(
      <ReviewImage
        frame={frame}
        proposal={frame.proposals[0]}
        imageUrl="/a.jpg"
        context="crop"
        editing={{ frameId: "frame-a", sha: "a", revision: 1, id: "p", class_name: "prairie_dog", box, added: false }}
        locked={false}
        onEdit={onEdit}
        onLoad={() => {}}
        onError={() => {}}
      />,
    );
    const svg = container.querySelector("svg.training-review-image") as unknown as SVGSVGElement;
    // jsdom draws nothing: one screen pixel is one image pixel here.
    const at = { x: 0, y: 0, matrixTransform: () => ({ x: at.x, y: at.y }) };
    Object.assign(svg, {
      createSVGPoint: () => at,
      getScreenCTM: () => ({ a: 1, inverse: () => ({}) }),
      setPointerCapture: () => {},
    });
    const press = (pointerType: string) => {
      const event = new MouseEvent("pointerdown", { bubbles: true, clientX: 90, clientY: 92 });
      Object.defineProperty(event, "pointerType", { value: pointerType });
      fireEvent(svg, event);
    };
    press("touch");
    // Taking a corner starts no new box.
    expect(onEdit).not.toHaveBeenCalled();
    press("mouse");
    expect(onEdit).toHaveBeenCalledWith(expect.objectContaining({ box: { x: 90, y: 92, width: 0, height: 0 } }));
  });
});
