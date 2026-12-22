/* A browser cuts text on whole letters, so a name cut in the middle has up to a letter of nothing between
   its “…” and its end. This moves that space to the right of the name, where it cannot be seen. CSS cannot: the space
   is inside the box that is cut. One observer serves every name on the page, and each frame reads all of
   them before it writes to any. */

type Cut = { head: HTMLElement; end: HTMLElement };

/** Layout rounds up where a canvas does not. A hair too little room would cost the name one more letter. */
const HAIR = 0.1;

/** Layout counts in parts of a pixel this size, on a page zoomed out to half. Less than one is not a cut. */
const LAYOUT_STEP = 1 / 32;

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

/** Whether the letters of `range` stand in the order they are read. A name in two directions is in pieces. */
const inOnePiece = (range: Range): boolean => {
  const { width } = range.getBoundingClientRect();
  // Not a count: the browser may also name the part of a cut text that shows.
  return Array.from(range.getClientRects()).some((piece) => width - piece.width < LAYOUT_STEP);
};

/** How far the letters of `head` that fit in `room` reach from the side the name starts on. */
const reachThatFits = (head: HTMLElement, room: number, startsRight: boolean): number => {
  const { left, right } = head.getBoundingClientRect();
  const range = document.createRange();
  const texts = document.createTreeWalker(head, NodeFilter.SHOW_TEXT);
  let fits = 0;
  for (let text = texts.nextNode(); text; text = texts.nextNode()) {
    const { length } = text.nodeValue ?? "";
    /** Where the letters from one offset to another end, or nothing when that is too far. */
    const reach = (from: number, to: number): number => {
      range.setStart(text, from);
      range.setEnd(text, to);
      const letters = range.getBoundingClientRect();
      const found = startsRight ? right - letters.left : letters.right - left;
      return found <= room ? found : 0;
    };
    const whole = reach(0, length);
    if (whole > 0) {
      fits = Math.max(fits, whole);
      continue;
    }
    if (!inOnePiece(range) || !reach(0, 1)) {
      // The browser cuts letters in the order they stand, so where that is not the order they are read,
      // each one is asked.
      for (let letter = 0; letter < length; letter += 1) {
        fits = Math.max(fits, reach(letter, letter + 1));
      }
      continue;
    }
    let low = 1;
    let high = length;
    while (high - low > 1) {
      const middle = (low + high) >> 1;
      if (reach(0, middle)) {
        low = middle;
      } else {
        high = middle;
      }
    }
    fits = Math.max(fits, reach(0, low));
  }
  return fits;
};

const close = (names: Iterable<Element>): void => {
  const cuts: Cut[] = [];
  for (const name of names) {
    const { firstElementChild: head, lastElementChild: end } = name;
    if (head instanceof HTMLElement && end instanceof HTMLElement && head !== end) {
      head.style.maxWidth = "";
      head.style.flexShrink = "";
      head.style.marginRight = "";
      end.style.marginRight = "";
      cuts.push({ head, end });
    }
  }
  const all = document.createRange();
  const spaces = cuts.map(({ head, end }) => {
    // Not `scrollWidth`: in whole pixels, a name that misses by less than one looks as if it fits.
    all.selectNodeContents(head);
    const { width } = head.getBoundingClientRect();
    if (all.getBoundingClientRect().width - width < LAYOUT_STEP) {
      return null;
    }
    const dots = ellipsisWidth(head);
    const startsRight = getComputedStyle(head).direction === "rtl";
    const used = reachThatFits(head, width - dots, startsRight) + dots;
    return dots > 0 && used < width
      ? { used, space: width - used, rightmost: startsRight ? head : end }
      : null;
  });
  spaces.forEach((found, index) => {
    if (found) {
      // The margin takes up what the head gives back, so the name is as wide as before and nothing around
      // it moves. Beside other things in a row the name can still lose a hair of its width to them, and
      // the head must not: a hair is one more letter.
      cuts[index].head.style.maxWidth = `${found.used}px`;
      cuts[index].head.style.flexShrink = "0";
      found.rightmost.style.marginRight = `${found.space}px`;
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
