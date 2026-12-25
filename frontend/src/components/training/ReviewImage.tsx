import { useMemo, useRef, useState, type ReactNode } from "react";
import { Maximize, Minus, Plus } from "lucide-react";
import { Readout, ReadoutButton } from "@/components/ui/readout";
import { Tip } from "@/components/ui/tooltip";
import type {
  ReviewAnnotation,
  ReviewBox,
  ReviewClass,
  ReviewFrame,
  ReviewProposal,
} from "@/features/training/review";
import { reviewClassName } from "@/features/training/review";
import { ClassName, classSeries } from "./ClassDot";

// Half of the 44 pixels a finger needs.
const TOUCH_REACH = 22;

export type ReviewEdit = {
  frameId: string;
  sha: string;
  revision: number;
  id: string;
  class_name: ReviewClass;
  box: ReviewBox | null;
  added: boolean;
};

/** The corner of a box closest to a point, if one lies within reach. All in image pixels. */
export function nearestCorner(box: ReviewBox, at: { x: number; y: number }, reach: number) {
  const corners = [
    ["nw", box.x, box.y],
    ["ne", box.x + box.width, box.y],
    ["sw", box.x, box.y + box.height],
    ["se", box.x + box.width, box.y + box.height],
  ] as const;
  const [near] = corners
    .map(([name, x, y]) => ({ name, distance: Math.hypot(x - at.x, y - at.y) }))
    .sort((a, b) => a.distance - b.distance);
  return near.distance <= reach ? near.name : undefined;
}

export function reviewViewBox(frame: ReviewFrame, box: ReviewBox | undefined, context: "crop" | "frame") {
  if (!box || context === "frame") return `0 0 ${frame.width} ${frame.height}`;
  const width = Math.min(frame.width, Math.max(170, box.width * 3.5));
  const height = Math.min(frame.height, Math.max(130, box.height * 3.5));
  // Leave breathing room at the raster edge so the outline and drag
  // handles of a clipped detection are still visible.
  const x = Math.max(-width * 0.1, Math.min(frame.width - width * 0.9, box.x + box.width / 2 - width / 2));
  const y = Math.max(-height * 0.1, Math.min(frame.height - height * 0.9, box.y + box.height / 2 - height / 2));
  return `${x} ${y} ${width} ${height}`;
}

export function ReviewImage({
  frame,
  proposal,
  imageUrl,
  context,
  editing,
  locked,
  onEdit,
  onLoad,
  onError,
  problem,
}: {
  frame: ReviewFrame;
  proposal: ReviewProposal | ReviewAnnotation | null;
  imageUrl: string;
  context: "crop" | "frame";
  editing: ReviewEdit | null;
  locked: boolean;
  onEdit: (next: ReviewEdit) => void;
  onLoad: () => void;
  onError: () => void;
  /** Stands where the picture would be when it cannot be shown. */
  problem?: ReactNode;
}) {
  const svg = useRef<SVGSVGElement>(null);
  const drag = useRef<{ x: number; y: number; fixed: { x: number; y: number } | null } | null>(null);
  const pan = useRef<{ x: number; y: number; scale: number; bounds: number[] } | null>(null);
  const [viewport, setViewport] = useState<{ key: string; bounds: number[] } | null>(null);
  const chosen = proposal && (frame.annotations.find((a) => a.id === proposal.id) ?? proposal);
  const shown = editing ?? chosen;
  const viewportKey = `${frame.frame_id}/${frame.revision}/${proposal?.id ?? "frame"}/${context}`;
  const baseView = reviewViewBox(frame, chosen?.box, context).split(" ").map(Number);
  const bounds = viewport?.key === viewportKey ? viewport.bounds : baseView;
  const setBounds = (value: number[]) => {
    const width = Math.min(frame.width, Math.max(Math.min(24, frame.width), value[2]));
    const height = Math.min(frame.height, Math.max(Math.min(24, frame.height), value[3]));
    setViewport({
      key: viewportKey,
      bounds: [
        Math.max(0, Math.min(frame.width - width, value[0])),
        Math.max(0, Math.min(frame.height - height, value[1])),
        width,
        height,
      ],
    });
  };
  const zoom = (factor: number) => {
    const width = Math.min(frame.width, Math.max(Math.min(24, frame.width), bounds[2] * factor));
    const height = Math.min(frame.height, Math.max(Math.min(24, frame.height), bounds[3] * factor));
    setBounds([bounds[0] + (bounds[2] - width) / 2, bounds[1] + (bounds[3] - height) / 2, width, height]);
  };
  const point = (event: React.PointerEvent) => {
    const element = svg.current!,
      p = element.createSVGPoint();
    p.x = event.clientX;
    p.y = event.clientY;
    const matrix = element.getScreenCTM();
    if (!matrix) return { x: 0, y: 0 };
    const next = p.matrixTransform(matrix.inverse());
    return { x: Math.max(0, Math.min(frame.width, next.x)), y: Math.max(0, Math.min(frame.height, next.y)) };
  };
  const start = (event: React.PointerEvent<SVGSVGElement>) => {
    if (locked || event.button !== 0) return;
    if (!editing) {
      if (bounds[2] >= frame.width && bounds[3] >= frame.height) return;
      pan.current = {
        x: event.clientX,
        y: event.clientY,
        scale: svg.current?.getScreenCTM()?.a ?? 1,
        bounds: [...bounds],
      };
      event.currentTarget.setPointerCapture(event.pointerId);
      event.preventDefault();
      return;
    }
    const p = point(event),
      b = editing.box,
      handle =
        (event.target as SVGElement).dataset.handle ??
        // A corner is drawn small, so a finger may land beside it.
        (event.pointerType === "touch" && b
          ? nearestCorner(b, p, TOUCH_REACH / (svg.current?.getScreenCTM()?.a ?? 1))
          : undefined);
    const fixed =
      handle && b
        ? { x: handle.includes("w") ? b.x + b.width : b.x, y: handle.includes("n") ? b.y + b.height : b.y }
        : null;
    drag.current = { ...p, fixed };
    event.currentTarget.setPointerCapture(event.pointerId);
    event.preventDefault();
    if (!fixed) onEdit({ ...editing, box: { ...p, width: 0, height: 0 } });
  };
  const move = (event: React.PointerEvent<SVGSVGElement>) => {
    if (pan.current && !locked) {
      const p = pan.current;
      setBounds([
        p.bounds[0] - (event.clientX - p.x) / p.scale,
        p.bounds[1] - (event.clientY - p.y) / p.scale,
        p.bounds[2],
        p.bounds[3],
      ]);
      return;
    }
    if (!drag.current || !editing || locked) return;
    const p = point(event),
      a = drag.current.fixed ?? drag.current;
    onEdit({
      ...editing,
      box: {
        x: Math.min(a.x, p.x),
        y: Math.min(a.y, p.y),
        width: Math.abs(a.x - p.x),
        height: Math.abs(a.y - p.y),
      },
    });
  };
  const viewBox = bounds.join(" ");
  const handleSize = Math.max(bounds[2] / 36, bounds[3] / 27);
  const drawBox = (box: ReviewBox, cls: ReviewClass, id: string, other: boolean) => (
    <rect
      key={id}
      x={box.x}
      y={box.y}
      width={box.width}
      height={box.height}
      data-class={cls}
      data-other={other}
      className="training-review-box"
      style={{ stroke: classSeries(cls) }}
      vectorEffect="non-scaling-stroke"
    />
  );
  // Pointer moves re-render while drawing; derive the other boxes once per
  // frame revision instead of scanning annotations for every proposal.
  const others = useMemo(() => {
    const decided = new Set(frame.annotations.map((a) => a.id));
    return [
      ...frame.proposals.filter((p) => !decided.has(p.id)),
      ...frame.annotations.filter((a) => a.decision === "accepted"),
    ];
  }, [frame]);
  const drawn = context === "frame" ? others.filter((a) => a.id !== shown?.id) : [];
  const classes = [...new Set([...(shown ? [shown.class_name] : []), ...drawn.map((a) => a.class_name)])];
  return (
    <>
      <div className="training-review-stage">
        <svg
          ref={svg}
          className="training-review-image"
          data-editing={!!editing}
          data-zoomed={bounds[2] < frame.width}
          viewBox={viewBox}
          role="img"
          aria-label={`${frame.source_name}: ${shown ? reviewClassName(shown.class_name) : "full source frame"}`}
          onPointerDown={start}
          onPointerMove={move}
          onPointerUp={() => {
            drag.current = null;
            pan.current = null;
          }}
          onPointerCancel={() => {
            drag.current = null;
            pan.current = null;
          }}
        >
          <image
            key={imageUrl}
            href={imageUrl}
            x={0}
            y={0}
            width={frame.width}
            height={frame.height}
            onLoad={onLoad}
            onError={onError}
          />
          {drawn.map((a) => drawBox(a.box, a.class_name, a.id, true))}
          {shown?.box && drawBox(shown.box, shown.class_name, "selected", false)}
          {editing?.box &&
            ["nw", "ne", "sw", "se"].map((handle) => {
              const box = editing.box!;
              return (
                <rect
                  key={handle}
                  data-handle={handle}
                  className="training-review-handle"
                  x={(handle.includes("w") ? box.x : box.x + box.width) - handleSize / 2}
                  y={(handle.includes("n") ? box.y : box.y + box.height) - handleSize / 2}
                  width={handleSize}
                  height={handleSize}
                  vectorEffect="non-scaling-stroke"
                />
              );
            })}
        </svg>
        {problem ? (
          <div className="absolute inset-0 grid place-items-center bg-(--viewer-bg) p-4">{problem}</div>
        ) : (
          <Readout
            className="absolute top-3 right-3"
            role="group"
            aria-label="Image navigation. Arrow keys pan the image."
            onKeyDown={(event) => {
              const direction = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[
                event.key
              ];
              if (!direction || locked) return;
              event.preventDefault();
              setBounds([
                bounds[0] + (direction[0] * bounds[2]) / 5,
                bounds[1] + (direction[1] * bounds[3]) / 5,
                bounds[2],
                bounds[3],
              ]);
            }}
          >
            <Tip label="Zoom out" side="bottom">
              <ReadoutButton
                className="max-md:w-(--control)"
                aria-label="Zoom out"
                disabled={locked}
                onClick={() => zoom(1.5)}
              >
                <Minus aria-hidden />
              </ReadoutButton>
            </Tip>
            <Tip label="Zoom in" side="bottom">
              <ReadoutButton
                className="max-md:w-(--control)"
                aria-label="Zoom in"
                disabled={locked}
                onClick={() => zoom(1 / 1.5)}
              >
                <Plus aria-hidden />
              </ReadoutButton>
            </Tip>
            <Tip label="Reset zoom" side="bottom">
              <ReadoutButton
                className="max-md:w-(--control)"
                aria-label="Reset zoom"
                disabled={locked}
                onClick={() => setViewport(null)}
              >
                <Maximize aria-hidden />
              </ReadoutButton>
            </Tip>
          </Readout>
        )}
      </div>
      <div className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-1 text-small text-foreground">
        {classes.length ? (
          classes.map((name) => <ClassName key={name} name={name} />)
        ) : (
          <span className="text-muted-foreground">No boxes yet</span>
        )}
      </div>
    </>
  );
}
