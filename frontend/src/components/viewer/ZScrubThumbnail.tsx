import {
  useCallback,
  useEffect,
  useEffectEvent,
  useRef,
  useState,
  type MouseEvent,
  type WheelEvent,
} from "react";

import { isScrubbable, neighborSliceUrls, nextZFromWheel, zFromPointerY } from "./zScrub";

export type ZScrubThumbnailProps = {
  fileId: string;
  alt: string;
  /** The default (static) thumbnail shown when not scrubbing. */
  staticThumbnailUrl: string;
  /** Builds the image URL for a given z plane (e.g. apiClient.uploadSliceUrl). */
  sliceUrlFor: (z: number) => string;
  /** Lazily resolves the number of z planes (e.g. via getUploadViewer). */
  loadZCount: (fileId: string) => Promise<number>;
  className?: string;
  /** How many neighbor planes to prefetch on each step. */
  prefetchRadius?: number;
  /** Injectable prefetch (defaults to the shared slice cache); overridable in tests. */
  prefetch?: (urls: string[]) => void;
  /** Called if the displayed image fails to load (e.g. to mark a failed thumbnail). */
  onError?: () => void;
};

/** So many slices in a row have to fail until the picture stands still for good. One alone may be chance. */
const MOST_FAILURES = 3;

type SliceImageCacheModule = {
  prefetchSliceBitmaps: (urls: Iterable<string>) => void;
  cancelPendingSlicePrefetches: () => void;
};

let sliceImageCacheModulePromise: Promise<SliceImageCacheModule> | null = null;

const loadSliceImageCacheModule = (): Promise<SliceImageCacheModule> => {
  sliceImageCacheModulePromise ??= import("./sliceImageCache").catch((error: unknown) => {
    sliceImageCacheModulePromise = null;
    throw error;
  });
  return sliceImageCacheModulePromise;
};

const prefetchSliceBitmapsLazily = (urls: string[]): void => {
  if (urls.length === 0) {
    return;
  }
  void loadSliceImageCacheModule()
    .then(({ prefetchSliceBitmaps }) => {
      prefetchSliceBitmaps(urls);
    })
    .catch(() => undefined);
};

const cancelPendingPrefetchesLazily = (): void => {
  if (sliceImageCacheModulePromise === null) {
    return; // cache module never loaded → nothing queued
  }
  void loadSliceImageCacheModule()
    .then(({ cancelPendingSlicePrefetches }) => cancelPendingSlicePrefetches())
    .catch(() => undefined);
};

/**
 * A thumbnail that becomes a live z-scrubber on hover: the first hover lazily
 * loads the z-plane count, then moving the cursor up/down over the thumbnail
 * scrubs through planes (top = first plane, bottom = last) — and the scroll wheel
 * steps too. Each plane is fetched from the server. Flat
 * (single-plane) images render as an ordinary thumbnail. The component is purely
 * additive — drop it into a card in place of a plain `<img>`.
 */
export function ZScrubThumbnail(props: ZScrubThumbnailProps) {
  return (
    <ZScrubThumbnailSession
      key={JSON.stringify([props.fileId, props.staticThumbnailUrl])}
      {...props}
    />
  );
}

function ZScrubThumbnailSession({
  fileId,
  alt,
  staticThumbnailUrl,
  sliceUrlFor,
  loadZCount,
  className,
  prefetchRadius = 2,
  prefetch = prefetchSliceBitmapsLazily,
  onError,
}: ZScrubThumbnailProps) {
  const [zCount, setZCount] = useState<number | null>(null);
  const [z, setZ] = useState(0);
  const [src, setSrc] = useState(staticThumbnailUrl);
  const [dynamicDisabled, setDynamicDisabled] = useState(false);
  const loadingRef = useRef(false);
  const dynamicFailedRef = useRef(false);
  const failuresRef = useRef(0);

  const ensureZCount = useCallback(async () => {
    if (dynamicFailedRef.current || zCount !== null || loadingRef.current) {
      return;
    }
    loadingRef.current = true;
    try {
      setZCount(await loadZCount(fileId));
    } catch {
      // The picture stands still, and the pointer asks again when it comes back.
    } finally {
      loadingRef.current = false;
    }
  }, [zCount, loadZCount, fileId]);

  // Current plane mirrored in a ref so the move/wheel handlers read it without a
  // stale closure and without putting side effects inside a state updater.
  const zRef = useRef(0);
  // Coalesce mousemove → at most ONE slice apply per animation frame ("latest
  // position wins"). A fast drag over a deep stack otherwise fires one decode
  // request per pixel and floods the (small, serialized) image-service pool.
  const pendingZRef = useRef<{ z: number; count: number } | null>(null);
  const rafRef = useRef<number | null>(null);
  const hoveredRef = useRef(false);
  const activeScrubRef = useRef(false);
  const pointerPositionRef = useRef<{ offsetY: number; height: number } | null>(null);

  const handleMouseLeave = useCallback(() => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    pendingZRef.current = null;
    hoveredRef.current = false;
    activeScrubRef.current = false;
    pointerPositionRef.current = null;
    cancelPendingPrefetchesLazily();
    zRef.current = 0;
    setZ(0);
    setSrc(staticThumbnailUrl);
  }, [staticThumbnailUrl]);

  const applyZ = useCallback(
    (next: number, count: number) => {
      if (dynamicFailedRef.current) {
        return;
      }
      if (activeScrubRef.current && next === zRef.current) {
        return;
      }
      activeScrubRef.current = true;
      zRef.current = next;
      setZ(next);
      setSrc(sliceUrlFor(next));
      prefetch(neighborSliceUrls(next, count, prefetchRadius, sliceUrlFor));
    },
    [sliceUrlFor, prefetch, prefetchRadius],
  );

  const flushScheduledZ = useCallback(() => {
    rafRef.current = null;
    const pending = pendingZRef.current;
    pendingZRef.current = null;
    if (pending) {
      applyZ(pending.z, pending.count);
    }
  }, [applyZ]);

  const scheduleZ = useCallback(
    (next: number, count: number) => {
      if (dynamicFailedRef.current) {
        return;
      }
      pendingZRef.current = { z: next, count };
      if (rafRef.current === null) {
        rafRef.current = requestAnimationFrame(flushScheduledZ);
      }
    },
    [flushScheduledZ],
  );

  const rememberPointerPosition = useCallback((event: MouseEvent<HTMLImageElement>) => {
    const rect = event.currentTarget.getBoundingClientRect();
    pointerPositionRef.current = {
      offsetY: event.clientY - rect.top,
      height: rect.height,
    };
  }, []);

  const handleMouseEnter = useCallback(
    (event: MouseEvent<HTMLImageElement>) => {
      if (failuresRef.current >= MOST_FAILURES) {
        return;
      }
      dynamicFailedRef.current = false;
      setDynamicDisabled(false);
      hoveredRef.current = true;
      rememberPointerPosition(event);
      const pointer = pointerPositionRef.current;
      if (pointer && zCount !== null && isScrubbable(zCount)) {
        scheduleZ(zFromPointerY(pointer.offsetY, pointer.height, zCount), zCount);
      }
      void ensureZCount();
    },
    [ensureZCount, rememberPointerPosition, scheduleZ, zCount],
  );

  // Mouse entry and viewerinfo resolution are two independent events. Re-apply
  // the last pointer position when the plane count arrives so a user does not
  // need to leave and re-enter (or keep moving) to begin scrubbing. Later the wheel
  // may have chosen another plane, and the list is drawn again whenever it likes.
  const onZCount = useEffectEvent(() => {
    const pointer = pointerPositionRef.current;
    if (
      dynamicFailedRef.current ||
      !hoveredRef.current ||
      !pointer ||
      zCount === null ||
      !isScrubbable(zCount)
    ) {
      return;
    }
    scheduleZ(zFromPointerY(pointer.offsetY, pointer.height, zCount), zCount);
  });
  useEffect(() => onZCount(), [zCount]);

  // Cancel any pending frame on unmount so the callback never fires after teardown.
  useEffect(() => {
    return () => {
      if (rafRef.current !== null) {
        cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
    };
  }, []);

  const handleMouseMove = useCallback(
    (event: MouseEvent<HTMLImageElement>) => {
      if (dynamicFailedRef.current) {
        return;
      }
      rememberPointerPosition(event);
      const count = zCount ?? 0;
      if (!isScrubbable(count)) {
        return;
      }
      const pointer = pointerPositionRef.current;
      if (pointer) {
        scheduleZ(zFromPointerY(pointer.offsetY, pointer.height, count), count);
      }
    },
    [zCount, scheduleZ, rememberPointerPosition],
  );

  const handleWheel = useCallback(
    (event: WheelEvent<HTMLImageElement>) => {
      if (dynamicFailedRef.current) {
        return;
      }
      const count = zCount ?? 0;
      if (!isScrubbable(count)) {
        return;
      }
      event.preventDefault();
      applyZ(nextZFromWheel(zRef.current, event.deltaY, event.deltaMode, count), count);
    },
    [zCount, applyZ],
  );

  const handleImageError = useCallback(() => {
    if (src !== staticThumbnailUrl) {
      failuresRef.current += 1;
      dynamicFailedRef.current = true;
      setDynamicDisabled(true);
      if (rafRef.current !== null) {
        cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
      activeScrubRef.current = false;
      pendingZRef.current = null;
      hoveredRef.current = false;
      pointerPositionRef.current = null;
      cancelPendingPrefetchesLazily();
      zRef.current = 0;
      setZ(0);
      setSrc(staticThumbnailUrl);
      return;
    }
    onError?.();
  }, [onError, src, staticThumbnailUrl]);

  const handleImageLoad = () => {
    if (src !== staticThumbnailUrl) {
      failuresRef.current = 0;
    }
  };

  const scrubbable = !dynamicDisabled && zCount !== null && isScrubbable(zCount);

  return (
    <img
      className={className}
      alt={alt}
      src={src}
      // A page has many of them, and only those in sight are needed. What somebody moves through is.
      loading={zCount === null ? "lazy" : "eager"}
      draggable={false}
      onLoad={handleImageLoad}
      onError={handleImageError}
      onMouseEnter={handleMouseEnter}
      onMouseLeave={handleMouseLeave}
      onMouseMove={handleMouseMove}
      onWheel={handleWheel}
      data-zscrub={scrubbable ? "true" : "false"}
      data-z={z}
    />
  );
}
