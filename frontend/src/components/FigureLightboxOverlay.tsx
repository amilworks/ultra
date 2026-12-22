import { useCallback, useEffect, useMemo, useRef, useState, type PointerEvent as ReactPointerEvent } from "react";
import { Dialog as DialogPrimitive } from "radix-ui";
import { ChevronLeft, ChevronRight, Columns2, Download, Layers, X } from "lucide-react";

import { usePhoneForm } from "@/components/layout/ScreenHeader";
import { Button } from "@/components/ui/button";
import { Dialog, DialogOverlay, DialogPortal, DialogTitle } from "@/components/ui/dialog";
import { Problem } from "@/components/ui/problem";
import { Readout, ReadoutButton } from "@/components/ui/readout";
import { Tip } from "@/components/ui/tooltip";
import { ViewerZoomToolbar } from "@/components/viewer/ViewerZoomToolbar";
import { classifyWheelGesture, wheelDeltaToZoomFactor } from "@/components/viewer/wheelGesture";
import { useReturnFocus } from "@/hooks/use-return-focus";
import { type LightboxFigure } from "@/lib/figureLightbox";
import { getLensOpener } from "@/lib/lensNavigation";

const MIN_SCALE = 1;
const MAX_SCALE = 8;

type Transform = { scale: number; x: number; y: number };
const IDENTITY: Transform = { scale: 1, x: 0, y: 0 };

const clamp = (value: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, value));

/** The controls on the picture take their own clicks: a drag or a double click there is not for the figure. */
const onControl = (target: EventTarget): boolean =>
  target instanceof Element && target.closest("[data-viewer-image-control]") !== null;

type Props = {
  figures: LightboxFigure[];
  initialIndex: number;
  onClose: () => void;
};

// The figures of a run, over the conversation: zoom and pan, previous and next, a strip of all of them, and
// two side by side.
export function FigureLightboxOverlay({ figures, initialIndex, onClose }: Props) {
  const [index, setIndex] = useState(initialIndex);
  const [pinIndex, setPinIndex] = useState(() => (initialIndex + 1) % Math.max(1, figures.length));
  const [compare, setCompare] = useState(false);
  const [transform, setTransform] = useState<Transform>(IDENTITY);

  const contentRef = useRef<HTMLDivElement>(null);
  const stripRef = useRef<HTMLDivElement>(null);
  // State, not a ref: the portal mounts the stage after the first effects have run.
  const [stage, setStage] = useState<HTMLDivElement | null>(null);
  const transformRef = useRef(transform);
  useEffect(() => {
    transformRef.current = transform;
  }, [transform]);

  const phone = usePhoneForm();
  const total = figures.length;
  const active = figures[index];
  const pinned = figures[pinIndex] ?? figures[(index + 1) % total];
  // Read at render time so the button only exists while App has an opener
  // registered — never a dead control (the same registry the chat pills use).
  const openInLens = getLensOpener();

  // Reset the zoom/pan whenever the focused figure or the mode changes (done in
  // the handlers below rather than an effect, to avoid a cascading-render reset).
  const goTo = useCallback(
    (next: number) => {
      setTransform(IDENTITY);
      setIndex((current) => {
        const wrapped = ((next % total) + total) % total;
        if (compare && wrapped !== current) {
          setPinIndex(current); // push the figure we were on into the compare slot
        }
        return wrapped;
      });
    },
    [total, compare]
  );

  const toggleCompare = useCallback(() => {
    setTransform(IDENTITY);
    setCompare((value) => !value);
  }, []);

  // `px` and `py` are the point that stays where it is, from the middle of the figure.
  const zoomBy = useCallback((factor: number, px = 0, py = 0) => {
    setTransform(({ scale, x, y }) => {
      const next = clamp(scale * factor, MIN_SCALE, MAX_SCALE);
      if (next === MIN_SCALE) {
        return IDENTITY;
      }
      const ratio = next / scale;
      return { scale: next, x: px - (px - x) * ratio, y: py - (py - y) * ratio };
    });
  }, []);

  const zoomAround = useCallback(
    (factor: number, clientX: number, clientY: number) => {
      if (!stage) {
        return;
      }
      // Side by side, each figure is in the middle of a pane of its own.
      const rect =
        Array.from(stage.querySelectorAll(".figure-lightbox-pane"), (pane) => pane.getBoundingClientRect()).find(
          (pane) =>
            clientX >= pane.left && clientX <= pane.right && clientY >= pane.top && clientY <= pane.bottom
        ) ?? stage.getBoundingClientRect();
      zoomBy(factor, clientX - rect.left - rect.width / 2, clientY - rect.top - rect.height / 2);
    },
    [stage, zoomBy]
  );

  // Wheel + iOS pinch (gesture*) zoom — attached non-passive so preventDefault works.
  useEffect(() => {
    if (!stage) {
      return;
    }
    const onWheel = (event: WheelEvent) => {
      event.preventDefault();
      if (classifyWheelGesture(event) === "pan") {
        setTransform((current) =>
          current.scale > MIN_SCALE
            ? { ...current, x: current.x - event.deltaX, y: current.y - event.deltaY }
            : current
        );
        return;
      }
      zoomAround(
        wheelDeltaToZoomFactor(event.deltaY, event.deltaMode, event.ctrlKey, stage.clientHeight),
        event.clientX,
        event.clientY
      );
    };
    let gestureBase = 1;
    const onGestureStart = (event: Event) => {
      event.preventDefault();
      gestureBase = transformRef.current.scale;
    };
    const onGestureChange = (event: Event) => {
      event.preventDefault();
      const scale = clamp(gestureBase * (event as unknown as { scale: number }).scale, MIN_SCALE, MAX_SCALE);
      zoomBy(scale / transformRef.current.scale);
    };
    const prevent = (event: Event) => event.preventDefault();
    stage.addEventListener("wheel", onWheel, { passive: false });
    stage.addEventListener("gesturestart", onGestureStart, { passive: false });
    stage.addEventListener("gesturechange", onGestureChange, { passive: false });
    stage.addEventListener("gestureend", prevent, { passive: false });
    return () => {
      stage.removeEventListener("wheel", onWheel);
      stage.removeEventListener("gesturestart", onGestureStart);
      stage.removeEventListener("gesturechange", onGestureChange);
      stage.removeEventListener("gestureend", prevent);
    };
  }, [stage, zoomAround, zoomBy]);

  // The strip is wider than a phone, so it follows the figure in view.
  useEffect(() => {
    stripRef.current
      ?.querySelector('[aria-current="true"]')
      ?.scrollIntoView({ block: "nearest", inline: "nearest" });
  }, [index, stage]);

  // Keyboard: arrows navigate, +/- zoom, c toggles compare.
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "ArrowLeft") {
        goTo(index - 1);
      } else if (event.key === "ArrowRight") {
        goTo(index + 1);
      } else if (event.key === "+" || event.key === "=") {
        zoomBy(1.25);
      } else if (event.key === "-") {
        zoomBy(1 / 1.25);
      } else if (event.key.toLowerCase() === "c" && total > 1) {
        toggleCompare();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [index, total, goTo, zoomBy, toggleCompare]);

  // Pointer drag to pan when zoomed in.
  const dragRef = useRef<{ startX: number; startY: number; origin: Transform } | null>(null);
  const onPointerDown = useCallback((event: ReactPointerEvent<HTMLDivElement>) => {
    if (transformRef.current.scale <= MIN_SCALE || onControl(event.target)) {
      return;
    }
    event.currentTarget.setPointerCapture(event.pointerId);
    dragRef.current = { startX: event.clientX, startY: event.clientY, origin: transformRef.current };
  }, []);
  const onPointerMove = useCallback((event: ReactPointerEvent<HTMLDivElement>) => {
    const drag = dragRef.current;
    if (!drag) {
      return;
    }
    setTransform({
      scale: drag.origin.scale,
      x: drag.origin.x + (event.clientX - drag.startX),
      y: drag.origin.y + (event.clientY - drag.startY),
    });
  }, []);
  const endPointer = useCallback(() => {
    dragRef.current = null;
  }, []);

  const onDoubleClick = useCallback(
    (event: ReactPointerEvent<HTMLDivElement>) => {
      if (onControl(event.target)) {
        return;
      }
      if (transformRef.current.scale > MIN_SCALE) {
        setTransform(IDENTITY);
      } else {
        zoomAround(2.4, event.clientX, event.clientY);
      }
    },
    [zoomAround]
  );

  const transformStyle = useMemo(
    () => ({ transform: `translate(${transform.x}px, ${transform.y}px) scale(${transform.scale})` }),
    [transform]
  );

  const zoomPct = Math.round(transform.scale * 100);
  const returnFocus = useReturnFocus({
    onOpenAutoFocus: (event) => {
      // The figure is what was asked for: the arrows work at once, and no button opens its tip.
      event.preventDefault();
      contentRef.current?.focus({ preventScroll: true });
    },
  });

  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogPortal>
        <DialogOverlay />
        <DialogPrimitive.Content
          ref={contentRef}
          className="figure-lightbox"
          aria-describedby={undefined}
          {...returnFocus}
        >
          <div className="figure-lightbox-bar">
            <div className="flex min-w-0 items-baseline gap-3 max-md:flex-col max-md:gap-0">
              <DialogTitle className="max-w-full min-w-0 truncate text-heading">
                {compare ? "Compare figures" : active?.title ?? "Figure"}
              </DialogTitle>
              {total > 1 && !compare ? (
                <span className="shrink-0 text-small text-muted-foreground tabular-nums">
                  {index + 1} of {total}
                </span>
              ) : null}
            </div>
            <div className="figure-lightbox-actions">
              {total > 1 ? (
                phone ? (
                  <Button
                    type="button"
                    variant="ghost"
                    size="icon"
                    aria-label="Compare"
                    aria-pressed={compare}
                    onClick={toggleCompare}
                  >
                    <Columns2 aria-hidden="true" />
                  </Button>
                ) : (
                  <Button type="button" variant="ghost" aria-pressed={compare} onClick={toggleCompare}>
                    <Columns2 aria-hidden="true" />
                    Compare
                  </Button>
                )
              ) : null}
              {active?.fileId && openInLens ? (
                <Tip label="Open in Lens" side="bottom">
                  <Button
                    type="button"
                    variant="ghost"
                    size="icon"
                    aria-label="Open in Lens"
                    onClick={() => {
                      openInLens([active.fileId as string]);
                      onClose();
                    }}
                  >
                    <Layers aria-hidden="true" />
                  </Button>
                </Tip>
              ) : null}
              <Tip label="Download figure" side="bottom">
                <Button asChild variant="ghost" size="icon">
                  <a href={active?.downloadUrl ?? active?.url} download aria-label="Download figure">
                    <Download aria-hidden="true" />
                  </a>
                </Button>
              </Tip>
              <Tip label="Close" side="bottom" align="end">
                <Button type="button" variant="ghost" size="icon" aria-label="Close" onClick={onClose}>
                  <X aria-hidden="true" />
                </Button>
              </Tip>
            </div>
          </div>

          <div
            className="figure-lightbox-stage"
            ref={setStage}
            onPointerDown={onPointerDown}
            onPointerMove={onPointerMove}
            onPointerUp={endPointer}
            onPointerCancel={endPointer}
            onDoubleClick={onDoubleClick}
            data-grabbable={transform.scale > MIN_SCALE ? "true" : undefined}
          >
            {compare ? (
              <>
                <FigurePane key={`pinned-${pinned?.url}`} figure={pinned} transformStyle={transformStyle} named />
                <FigurePane key={`active-${active?.url}`} figure={active} transformStyle={transformStyle} named />
              </>
            ) : (
              <FigurePane key={active?.url} figure={active} transformStyle={transformStyle} />
            )}

            {total > 1 ? (
              <>
                <Readout className="figure-lightbox-prev" data-viewer-image-control="true">
                  <Tip label="Previous figure" side="right">
                    <ReadoutButton aria-label="Previous figure" onClick={() => goTo(index - 1)}>
                      <ChevronLeft aria-hidden="true" />
                    </ReadoutButton>
                  </Tip>
                </Readout>
                <Readout className="figure-lightbox-next" data-viewer-image-control="true">
                  <Tip label="Next figure" side="left">
                    <ReadoutButton aria-label="Next figure" onClick={() => goTo(index + 1)}>
                      <ChevronRight aria-hidden="true" />
                    </ReadoutButton>
                  </Tip>
                </Readout>
              </>
            ) : null}
            <ViewerZoomToolbar
              readout={`${zoomPct}%`}
              onZoomOut={() => zoomBy(1 / 1.25)}
              onZoomIn={() => zoomBy(1.25)}
              onFit={() => setTransform(IDENTITY)}
            />
          </div>

          {total > 1 ? (
            <div ref={stripRef} className="figure-lightbox-strip" role="group" aria-label="Figures">
              {figures.map((figure, figureIndex) => (
                <Tip key={`${figure.url}-${figureIndex}`} label={figure.title}>
                  <button
                    type="button"
                    className="figure-lightbox-thumb"
                    aria-current={figureIndex === index ? "true" : undefined}
                    data-pinned={compare && figureIndex === pinIndex ? "true" : undefined}
                    aria-label={figure.title}
                    onClick={() => goTo(figureIndex)}
                  >
                    {figure.url ? (
                      <img
                        src={figure.url}
                        alt=""
                        loading="lazy"
                        onError={(event) => {
                          event.currentTarget.hidden = true;
                        }}
                      />
                    ) : null}
                  </button>
                </Tip>
              ))}
            </div>
          ) : null}
        </DialogPrimitive.Content>
      </DialogPortal>
    </Dialog>
  );
}

function FigurePane({
  figure,
  transformStyle,
  named = false,
}: {
  figure: LightboxFigure | undefined;
  transformStyle: { transform: string };
  /** Two figures side by side each carry their name; one alone has it in the title. */
  named?: boolean;
}) {
  const [failed, setFailed] = useState(false);
  if (!figure) {
    return null;
  }
  return (
    <div className="figure-lightbox-pane">
      {failed ? (
        <Problem className="mx-12" title="This figure couldn't be loaded">
          Close it and open it again, or download the file.
        </Problem>
      ) : (
        <img
          className="figure-lightbox-img"
          src={figure.url}
          alt={figure.title}
          style={transformStyle}
          draggable={false}
          onError={() => setFailed(true)}
        />
      )}
      {named ? <span className="figure-lightbox-name">{figure.title}</span> : null}
    </div>
  );
}
