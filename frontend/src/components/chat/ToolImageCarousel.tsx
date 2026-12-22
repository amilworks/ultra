import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type CSSProperties,
} from "react";
import { ChevronLeft, ChevronRight, ImageIcon } from "lucide-react";

import { Button } from "@/components/ui/button";
import {
  ContextMenu,
  ContextMenuCheckboxItem,
  ContextMenuContent,
  ContextMenuLabel,
  ContextMenuTrigger,
} from "@/components/ui/context-menu";
import { Tip } from "@/components/ui/tooltip";
import { cn } from "@/lib/utils";
import { openFigureLightbox } from "@/lib/figureLightbox";

type PrairieImageAnalysis = {
  prairieDogCount?: number | null;
  burrowCount?: number | null;
  nearestBurrowDistancePxMean?: number | null;
  capturedAt?: string | null;
  latitude?: number | null;
  longitude?: number | null;
};

type ToolDetectionBox = {
  className: string;
  confidence?: number | null;
  xMin: number;
  yMin: number;
  xMax: number;
  yMax: number;
};

type ToolImageHoverDetails = {
  fileLabel?: string;
  masksGenerated?: number | null;
  avgPointsPerWindow?: number | null;
  minPoints?: number | null;
  maxPoints?: number | null;
  detectionBoxes?: ToolDetectionBox[];
  prairieImageAnalysis?: PrairieImageAnalysis;
};

export type ToolImageCarouselImage = {
  path: string;
  url: string;
  title: string;
  previewable: boolean;
  downloadUrl?: string;
  hoverDetails?: ToolImageHoverDetails;
};

export type ToolImageCarouselProps = {
  images: ToolImageCarouselImage[];
  variant?: "default" | "prairie";
};

const yoloOverlayPalette = [
  "#8b9a6d",
  "#bb8263",
  "#d2aa67",
  "#6f8f9f",
  "#b08ba0",
  "#7f745f",
  "#769c90",
  "#cc9278",
];

const clampToRange = (value: number, minimum: number, maximum: number): number =>
  Math.min(maximum, Math.max(minimum, value));

const hashText = (value: string): number => {
  let hash = 0;
  for (let idx = 0; idx < value.length; idx += 1) {
    hash = (hash * 31 + value.charCodeAt(idx)) >>> 0;
  }
  return hash;
};

const yoloClassColor = (className: string): string => {
  const normalized = String(className || "class").trim().toLowerCase();
  if (normalized === "prairie_dog") {
    return "#bb8263";
  }
  if (normalized === "burrow") {
    return "#8b9a6d";
  }
  const bucket = hashText(normalized || "class") % yoloOverlayPalette.length;
  return yoloOverlayPalette[bucket];
};

const detectionBoxStyle = (
  detection: ToolDetectionBox,
  imageSize: { width: number; height: number },
  classColor: string
): CSSProperties | null => {
  const width = Number(imageSize.width);
  const height = Number(imageSize.height);
  if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) {
    return null;
  }
  const xMin = clampToRange(detection.xMin, 0, width);
  const yMin = clampToRange(detection.yMin, 0, height);
  const xMax = clampToRange(detection.xMax, 0, width);
  const yMax = clampToRange(detection.yMax, 0, height);
  const left = (Math.min(xMin, xMax) / width) * 100;
  const top = (Math.min(yMin, yMax) / height) * 100;
  const boxWidth = ((Math.max(xMin, xMax) - Math.min(xMin, xMax)) / width) * 100;
  const boxHeight = ((Math.max(yMin, yMax) - Math.min(yMin, yMax)) / height) * 100;
  if (boxWidth <= 0 || boxHeight <= 0) {
    return null;
  }
  return {
    left: `${left}%`,
    top: `${top}%`,
    width: `${boxWidth}%`,
    height: `${boxHeight}%`,
    borderColor: classColor,
  };
};

export function ToolImageCarousel({
  images,
  variant = "default",
}: ToolImageCarouselProps) {
  const [activeIndex, setActiveIndex] = useState(0);
  const [showDetectionOverlay, setShowDetectionOverlay] = useState(variant === "prairie");
  const [showImageInfo, setShowImageInfo] = useState(variant === "prairie");
  const [naturalSizeByPath, setNaturalSizeByPath] = useState<
    Record<string, { width: number; height: number }>
  >({});
  const stageRef = useRef<HTMLDivElement | null>(null);
  const longPressTimerRef = useRef<number | null>(null);
  const prefersPersistentControls = variant === "prairie";

  const clearLongPress = useCallback(() => {
    if (longPressTimerRef.current !== null) {
      window.clearTimeout(longPressTimerRef.current);
      longPressTimerRef.current = null;
    }
  }, []);

  const triggerContextMenuAtPoint = useCallback((clientX: number, clientY: number) => {
    if (!stageRef.current) {
      return;
    }
    stageRef.current.dispatchEvent(
      new MouseEvent("contextmenu", {
        bubbles: true,
        cancelable: true,
        clientX,
        clientY,
        view: window,
      })
    );
  }, []);

  useEffect(() => clearLongPress, [clearLongPress]);

  if (images.length === 0) {
    return null;
  }

  const boundedIndex = Math.min(Math.max(activeIndex, 0), images.length - 1);
  const activeImage = images[boundedIndex];
  const activeDetections = activeImage.hoverDetails?.detectionBoxes ?? [];
  const activePrairieAnalysis = activeImage.hoverDetails?.prairieImageAnalysis;
  const hasDetectionData = activeImage.previewable && activeDetections.length > 0;
  const activeNaturalSize = naturalSizeByPath[activeImage.path];
  const hasDetectionOverlay = Boolean(hasDetectionData && activeNaturalSize);
  const showsPointHint = images.some(
    (image) => image.hoverDetails?.maxPoints !== null && image.hoverDetails?.maxPoints !== undefined
  );
  const hasMultipleImages = images.length > 1;
  const showDetectionLayer = Boolean(
    hasDetectionOverlay && prefersPersistentControls && showDetectionOverlay
  );
  const showInfoPanel = Boolean(
    activeImage.hoverDetails && (!prefersPersistentControls || showImageInfo)
  );

  const openLightbox = () => {
    const figures = images.filter((image) => image.previewable);
    openFigureLightbox(
      figures.map((image) => ({ url: image.url, downloadUrl: image.downloadUrl, title: image.title })),
      figures.indexOf(activeImage)
    );
  };

  const media = activeImage.previewable ? (
    <div className="relative mx-auto w-fit max-w-full">
      <button
        type="button"
        className="chat-figure-button"
        aria-label={`View ${activeImage.title}`}
        onClick={openLightbox}
      >
        <img
          src={activeImage.url}
          alt={activeImage.title}
          loading="lazy"
          className="max-h-[52vh] max-w-full"
          onLoad={(event) => {
            const width = event.currentTarget.naturalWidth;
            const height = event.currentTarget.naturalHeight;
            if (!width || !height) {
              return;
            }
            setNaturalSizeByPath((prev) => {
              const existing = prev[activeImage.path];
              if (existing && existing.width === width && existing.height === height) {
                return prev;
              }
              return { ...prev, [activeImage.path]: { width, height } };
            });
          }}
        />
      </button>
      {hasDetectionOverlay ? (
        <div
          className={cn(
            "pointer-events-none absolute inset-0 transition-opacity group-hover/stage:opacity-100 group-focus-within/stage:opacity-100",
            showDetectionLayer ? "opacity-100" : "opacity-0"
          )}
          data-testid={prefersPersistentControls ? "prairie-detection-overlay" : undefined}
        >
          {activeDetections.map((detection, detectionIndex) => {
            const style = detectionBoxStyle(
              detection,
              activeNaturalSize,
              yoloClassColor(detection.className)
            );
            if (!style) {
              return null;
            }
            return (
              <div
                key={`${activeImage.path}-${detection.className}-${detectionIndex}`}
                className="absolute rounded-mark border-2"
                style={style}
              >
                <span className="absolute bottom-full left-0 mb-0.5 max-w-44 truncate rounded-mark bg-glass px-1 text-micro text-on-glass tabular-nums">
                  {detection.className}
                  {detection.confidence !== null && detection.confidence !== undefined
                    ? ` ${(detection.confidence * 100).toFixed(0)}%`
                    : ""}
                </span>
              </div>
            );
          })}
        </div>
      ) : null}
    </div>
  ) : (
    <div className="flex h-40 flex-col items-center justify-center gap-2 text-caption text-muted-foreground">
      <ImageIcon className="size-5" aria-hidden="true" />
      No preview
    </div>
  );

  const stage = (
    <div
      ref={stageRef}
      className="group/stage relative overflow-hidden rounded-card bg-sunk"
      data-variant={variant}
      onTouchStart={(event) => {
        if (!prefersPersistentControls) {
          return;
        }
        const touch = event.touches[0];
        if (!touch) {
          return;
        }
        clearLongPress();
        const { clientX, clientY } = touch;
        longPressTimerRef.current = window.setTimeout(() => {
          triggerContextMenuAtPoint(clientX, clientY);
        }, 550);
      }}
      onTouchMove={clearLongPress}
      onTouchEnd={clearLongPress}
      onTouchCancel={clearLongPress}
      data-testid={prefersPersistentControls ? "prairie-detection-stage" : undefined}
    >
      {media}
      {showInfoPanel ? (
        <div
          className={cn(
            "pointer-events-none absolute bottom-2 left-2 max-w-80 rounded-row bg-glass px-2 py-1 text-caption text-on-glass tabular-nums transition-opacity",
            !prefersPersistentControls && "opacity-0 group-hover/stage:opacity-100 group-focus-within/stage:opacity-100"
          )}
        >
          {activeImage.hoverDetails?.fileLabel ? <p>{activeImage.hoverDetails.fileLabel}</p> : null}
          {activeImage.hoverDetails?.detectionBoxes &&
          activeImage.hoverDetails.detectionBoxes.length > 0 ? (
            <p>Detections: {activeImage.hoverDetails.detectionBoxes.length}</p>
          ) : null}
          {activePrairieAnalysis?.prairieDogCount !== null &&
          activePrairieAnalysis?.prairieDogCount !== undefined ? (
            <p>Prairie dogs: {Math.round(activePrairieAnalysis.prairieDogCount)}</p>
          ) : null}
          {activePrairieAnalysis?.burrowCount !== null &&
          activePrairieAnalysis?.burrowCount !== undefined ? (
            <p>Burrows: {Math.round(activePrairieAnalysis.burrowCount)}</p>
          ) : null}
          {activePrairieAnalysis?.nearestBurrowDistancePxMean !== null &&
          activePrairieAnalysis?.nearestBurrowDistancePxMean !== undefined ? (
            <p>
              Mean nearest burrow: {activePrairieAnalysis.nearestBurrowDistancePxMean.toFixed(1)} px
            </p>
          ) : null}
          {activePrairieAnalysis?.capturedAt ? <p>Captured: {activePrairieAnalysis.capturedAt}</p> : null}
          {activePrairieAnalysis?.latitude !== null &&
          activePrairieAnalysis?.latitude !== undefined &&
          activePrairieAnalysis?.longitude !== null &&
          activePrairieAnalysis?.longitude !== undefined ? (
            <p>
              GPS: {activePrairieAnalysis.latitude.toFixed(5)}, {activePrairieAnalysis.longitude.toFixed(5)}
            </p>
          ) : null}
          {activeImage.hoverDetails?.masksGenerated !== null &&
          activeImage.hoverDetails?.masksGenerated !== undefined ? (
            <p>Masks: {Math.round(activeImage.hoverDetails.masksGenerated)}</p>
          ) : null}
          {activeImage.hoverDetails?.avgPointsPerWindow !== null &&
          activeImage.hoverDetails?.avgPointsPerWindow !== undefined ? (
            <p>Avg points/window: {activeImage.hoverDetails.avgPointsPerWindow.toFixed(1)}</p>
          ) : null}
          {activeImage.hoverDetails?.minPoints !== null &&
          activeImage.hoverDetails?.maxPoints !== null &&
          activeImage.hoverDetails?.minPoints !== undefined &&
          activeImage.hoverDetails?.maxPoints !== undefined ? (
            <p>
              Point range: {Math.round(activeImage.hoverDetails.minPoints)}-
              {Math.round(activeImage.hoverDetails.maxPoints)}
            </p>
          ) : null}
        </div>
      ) : null}
    </div>
  );

  return (
    <div className="flex flex-col gap-3">
      {prefersPersistentControls ? (
        <ContextMenu>
          <ContextMenuTrigger asChild>{stage}</ContextMenuTrigger>
          <ContextMenuContent className="w-56">
            <ContextMenuLabel>On this image</ContextMenuLabel>
            <ContextMenuCheckboxItem
              checked={showDetectionOverlay}
              onCheckedChange={(checked) => {
                setShowDetectionOverlay(Boolean(checked));
              }}
              disabled={!hasDetectionData}
            >
              Boxes
            </ContextMenuCheckboxItem>
            <ContextMenuCheckboxItem
              checked={showImageInfo}
              onCheckedChange={(checked) => {
                setShowImageInfo(Boolean(checked));
              }}
              disabled={!activeImage.hoverDetails}
            >
              Details
            </ContextMenuCheckboxItem>
          </ContextMenuContent>
        </ContextMenu>
      ) : (
        stage
      )}
      {hasMultipleImages ? (
        <>
          <div className="flex items-center justify-between gap-2">
            <div className="-ml-2.5 flex items-center gap-1">
              <Tip label="Previous image">
                <Button
                  type="button"
                  variant="ghost"
                  size="icon"
                  onClick={() => setActiveIndex((prev) => (prev - 1 + images.length) % images.length)}
                  aria-label="Previous image"
                >
                  <ChevronLeft aria-hidden="true" />
                </Button>
              </Tip>
              <span className="text-small text-muted-foreground tabular-nums">
                {boundedIndex + 1} of {images.length}
              </span>
              <Tip label="Next image">
                <Button
                  type="button"
                  variant="ghost"
                  size="icon"
                  onClick={() => setActiveIndex((prev) => (prev + 1) % images.length)}
                  aria-label="Next image"
                >
                  <ChevronRight aria-hidden="true" />
                </Button>
              </Tip>
            </div>
            <Button asChild variant="ghost" size="sm">
              <a
                href={activeImage.downloadUrl ?? activeImage.url}
                download
                target="_blank"
                rel="noreferrer"
              >
                Download
              </a>
            </Button>
          </div>
          <div className="flex gap-2 overflow-x-auto p-0.5">
            {images.map((image, imageIndex) => (
              <button
                key={image.path}
                type="button"
                className="flex size-11 shrink-0 items-center justify-center overflow-hidden rounded-row border-2 border-transparent bg-sunk text-muted-foreground transition-colors hover:border-line-strong focus-visible:outline-2 focus-visible:outline-solid focus-visible:-outline-offset-2 aria-[current=true]:border-foreground"
                aria-current={imageIndex === boundedIndex ? "true" : undefined}
                onClick={() => setActiveIndex(imageIndex)}
                aria-label={`Select ${image.title}`}
              >
                {image.previewable ? (
                  <img src={image.url} alt="" loading="lazy" className="size-full object-cover" />
                ) : (
                  <ImageIcon className="size-4" aria-hidden="true" />
                )}
              </button>
            ))}
          </div>
        </>
      ) : null}
      {prefersPersistentControls ? (
        <p className="text-caption text-muted-foreground">
          Right-click or press and hold the image to hide the boxes or the details.
        </p>
      ) : null}
      {showsPointHint ? (
        <p className="text-caption text-muted-foreground">
          Ask “rerun with 256 points” for denser prompts.
        </p>
      ) : null}
    </div>
  );
}
