/* A browser cuts text on whole letters, so a name cut in the middle has up to a letter of nothing between
   its “…” and its end. This moves that space behind the end, where it cannot be seen. CSS cannot: the space
   is inside the box that is cut. One observer serves every name on the page, and each frame reads all of
   them before it writes to any. */

type Cut = { head: HTMLElement; end: HTMLElement };

/** Layout rounds up where a canvas does not. A hair too little room would cost the name one more letter. */
const HAIR = 0.1;

const watched = new Set<Element>();
const ellipsisWidths = new Map<string, number>();
let observer: ResizeObserver | null = null;
let measuring: CanvasRenderingContext2D | null = null;

const ellipsisWidth = (element: Element): number => {
  // The `font` shorthand is empty while any part of the font that it cannot say is set, as our features are.
  const { fontStyle, fontWeight, fontSize, fontFamily } = getComputedStyle(element);
  const font = `${fontStyle} ${fontWeight} ${fontSize} ${fontFamily}`;
  const known = ellipsisWidths.get(font);
  if (known !== undefined) {
    return known;
  }
  measuring ??= document.createElement("canvas").getContext("2d");
  if (!measuring) {
    return 0;
  }
  measuring.font = font;
  const width = measuring.measureText("…").width + HAIR;
  ellipsisWidths.set(font, width);
  return width;
};

/** How wide the longest beginning of `head` is that fits in `room`. */
const widthThatFits = (head: HTMLElement, room: number): number => {
  const left = head.getBoundingClientRect().left;
  const range = document.createRange();
  const texts = document.createTreeWalker(head, NodeFilter.SHOW_TEXT);
  let fits = 0;
  for (let text = texts.nextNode(); text; text = texts.nextNode()) {
    const { length } = text.nodeValue ?? "";
    const widthTo = (offset: number): number => {
      range.setStart(text, 0);
      range.setEnd(text, offset);
      return range.getBoundingClientRect().right - left;
    };
    if (widthTo(length) <= room) {
      fits = widthTo(length);
      continue;
    }
    let low = 0;
    let high = length;
    while (high - low > 1) {
      const middle = (low + high) >> 1;
      if (widthTo(middle) <= room) {
        low = middle;
      } else {
        high = middle;
      }
    }
    return low > 0 ? widthTo(low) : fits;
  }
  return fits;
};

const close = (names: Iterable<Element>): void => {
  const cuts: Cut[] = [];
  for (const name of names) {
    const { firstElementChild: head, lastElementChild: end } = name;
    if (head instanceof HTMLElement && end instanceof HTMLElement && head !== end) {
      head.style.maxWidth = "";
      end.style.marginRight = "";
      cuts.push({ head, end });
    }
  }
  const spaces = cuts.map(({ head }) => {
    if (head.scrollWidth <= head.clientWidth) {
      return null;
    }
    const { width } = head.getBoundingClientRect();
    const dots = ellipsisWidth(head);
    const used = widthThatFits(head, width - dots) + dots;
    return dots > 0 && used < width ? { used, space: width - used } : null;
  });
  spaces.forEach((found, index) => {
    if (found) {
      // The margin takes up what the head gives back, so the name is as wide as before and nothing around
      // it moves.
      cuts[index].head.style.maxWidth = `${found.used}px`;
      cuts[index].end.style.marginRight = `${found.space}px`;
    }
  });
};

/** Keeps the cut of one name closed while its width, its words or its font change. */
export const watchNameCut = (name: Element): (() => void) => {
  if (typeof ResizeObserver === "undefined") {
    return () => {};
  }
  if (!observer) {
    observer = new ResizeObserver((entries) => close(entries.map((entry) => entry.target)));
    document.fonts?.addEventListener?.("loadingdone", () => {
      ellipsisWidths.clear();
      close(watched);
    });
  }
  watched.add(name);
  observer.observe(name);
  return () => {
    watched.delete(name);
    observer?.unobserve(name);
  };
};
