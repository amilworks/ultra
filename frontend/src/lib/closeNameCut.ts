/* A name is one line of text until it is longer than its room. Then its two parts become two boxes, and the
   first is cut. In two boxes letters no longer join, and a name in two directions reads in another order, so
   a name that fits never is.

   A browser cuts text on whole letters, so a name cut in the middle has up to a letter of nothing between
   its “…” and its end. This takes that space from the first box, and it is left over beside the name, where
   it cannot be seen. CSS cannot: the space is inside the box that is cut. One observer serves every name on
   the page, and each step reads all of them before it writes to any. */

type Name = { name: HTMLElement; head: HTMLElement; end: HTMLElement };
/** `natural` is how wide the name is where nothing cuts it. */
type Cut = Name & { natural: number };

/** Layout rounds up where a canvas does not. A hair too little room would cost the name one more letter. */
const HAIR = 0.1;

/** Layout counts in parts of a pixel this size, on a page zoomed out to half. Less than one is not a cut. */
const LAYOUT_STEP = 1 / 32;

/** A name that is this much longer than its room stays in two boxes without a look at it as one line, which
 *  would be one more layout for each step of a window that is being resized. */
const SURELY_CUT = 24;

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
    // “fi” is drawn as one letter, and a cut that falls inside it takes all of it.
    while (low > 1 && /^f[fil]/.test((text.nodeValue ?? "").slice(low - 1, low + 1))) {
      low -= 1;
    }
    fits = Math.max(fits, reach(0, low));
  }
  return fits;
};

/** How wide the words in `box` are, whatever its own width. Not `scrollWidth`: in whole pixels, a name that
 *  misses by less than one looks as if it fits. */
const widthOfWords = (box: HTMLElement): number => {
  const words = document.createRange();
  words.selectNodeContents(box);
  return words.getBoundingClientRect().width;
};

const widthOf = (box: HTMLElement): number => box.getBoundingClientRect().width;

const close = (names: Iterable<Element>): void => {
  const cuts: Cut[] = [];
  const others: Name[] = [];
  for (const name of names) {
    const { firstElementChild: head, lastElementChild: end } = name;
    if (
      name instanceof HTMLElement &&
      head instanceof HTMLElement &&
      end instanceof HTMLElement &&
      head !== end
    ) {
      const natural = name.style.display === "flex" ? widthOfWords(head) + widthOf(end) : 0;
      if (natural - widthOf(name) > SURELY_CUT) {
        cuts.push({ name, head, end, natural });
      } else {
        others.push({ name, head, end });
      }
    }
  }
  others.forEach(({ name, head }) => {
    name.style.display = "";
    name.style.width = "";
    head.style.maxWidth = "";
    head.style.flexShrink = "";
  });
  others.forEach((other) => {
    const natural = widthOfWords(other.name);
    if (natural - widthOf(other.name) >= LAYOUT_STEP) {
      cuts.push({ ...other, natural });
    }
  });
  cuts.forEach(({ name, natural }) => {
    name.style.display = "flex";
    // It still asks for the room it has as one line, so it grows, and is measured again, when there is more.
    name.style.width = `${natural}px`;
  });
  const reaches = cuts.map(({ name, head, end }) => {
    const room = widthOf(name) - widthOf(end);
    const dots = ellipsisWidth(head);
    if (dots === 0 || widthOfWords(head) - room < LAYOUT_STEP) {
      return null;
    }
    const startsRight = getComputedStyle(head).direction === "rtl";
    return reachThatFits(head, room - dots, startsRight) + dots;
  });
  reaches.forEach((reach, index) => {
    if (reach !== null) {
      const { style } = cuts[index].head;
      style.maxWidth = `${reach}px`;
      // Beside other things in a row the name can lose a hair of its width to them, and the head must not: a
      // hair is one more letter.
      style.flexShrink = "0";
    }
  });
};

/** Keeps the cut of one name closed while its width, its words or its font change. */
export const watchNameCut = (name: HTMLElement): (() => void) => {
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
    // The same box can hold a short name next, which has no use for the room of this one.
    name.style.display = "";
    name.style.width = "";
  };
};
