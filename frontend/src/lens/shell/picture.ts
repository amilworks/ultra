/** The stage as a picture: what the engine has drawn, and over it what is written on it. */
import type { CapturedPixels } from "../engine/protocol";
import { pictureName } from "../model/position";
import type { LensSession } from "../session/session";

type Pen = CanvasRenderingContext2D;

/** Parts of the stage that carry this mark are part of the picture, with all that is in them. */
const MARK = "[data-in-picture]";

/** What can be pressed is of no use in a picture. */
const CONTROL = "button, a";

/** Words, but digits one by one: on the screen they may all have the same width, which a canvas
 * cannot be told. Then a narrow one stands in the middle of its place. */
const PIECES = /\d\p{M}*|[^\d\s]+/gu;

/** Words that run from right to left, and what stands between them, are put in order by the canvas
 * itself. For that it needs the whole line. */
const RIGHT_TO_LEFT =
  /[\u0590-\u08ff\ufb1d-\ufdff\ufe70-\ufeff\u{10800}-\u{10fff}\u{1e800}-\u{1efff}]/u;
const WHOLE = /\S.*/gsu;

/** Of these scripts, the ones that turn a date or a percentage in another way: Arabic, Syriac and
 * Thaana. */
const ARABIC = /[\u0600-\u07bf\u0860-\u08ff\ufb50-\ufdff\ufe70-\ufeff]/;

/** An unseen mark that has the direction of a letter from right to left. */
const markFor = (letter = ""): string => {
  if (!RIGHT_TO_LEFT.test(letter)) return "";
  return ARABIC.test(letter) ? "\u061c" : "\u200f";
};

/** A line of such a text as the canvas needs it. On which side the numbers and marks at its ends
 * stand depends on the letters before and behind it, which the canvas does not see. */
const inContext = (text: string, start: number, end: number): string => {
  const letterBefore = (at: number) => /\p{L}(?=\P{L}*$)/u.exec(text.slice(0, at))?.[0];
  const next = /[\p{L}\p{N}]/u.exec(text.slice(end))?.[0] ?? "";
  // A number goes with the letter before it.
  const behind = /\p{N}/u.test(next) ? letterBefore(end) : next;
  // The page makes one space of several.
  const line = text.slice(start, end).replace(/[ \t\n\r\f]+/g, " ");
  return markFor(letterBefore(start)) + line + markFor(behind);
};

/** More than any page is long and wide. */
const NO_LIMIT = [-1e6, 2e6];

/** Draws the box of an element. It ends before the first control in it, which stands behind the
 * words or, where there is no room for that, below them. */
const drawBox = (pen: Pen, element: Element, style: CSSStyleDeclaration) => {
  const box = element.getBoundingClientRect();
  let { width, height } = box;
  const control = element.querySelector(`:scope > :is(${CONTROL})`);
  if (control) {
    const { left, top } = control.getBoundingClientRect();
    const words = control.previousElementSibling?.getBoundingClientRect();
    if (words && words.bottom <= top) {
      height = words.bottom + parseFloat(style.paddingBottom) - box.top;
    } else {
      width = left - box.left;
    }
  }
  pen.fillStyle = style.backgroundColor;
  pen.beginPath();
  pen.roundRect(box.left, box.top, width, height, parseFloat(style.borderTopLeftRadius) || 0);
  pen.fill();
};

/** Writes a text where the page has put it, line by line and mostly word by word. */
const drawText = (pen: Pen, node: Text, style: CSSStyleDeclaration) => {
  pen.font = `${style.fontStyle} ${style.fontWeight} ${style.fontSize} ${style.fontFamily}`;
  pen.fillStyle = style.color;
  const range = document.createRange();
  const boxOf = (piece: string, index: number) => {
    range.setStart(node, index);
    range.setEnd(node, index + piece.length);
    return range.getBoundingClientRect();
  };
  const { fontBoundingBoxAscent: ascent, fontBoundingBoxDescent: descent } = pen.measureText("");
  const isInOneLine = (piece: string, index: number) =>
    boxOf(piece, index).height < 1.5 * (ascent + descent);
  const isMixed = RIGHT_TO_LEFT.test(node.data);
  const write = (line: string, index: number) => {
    const piece = line.trimEnd();
    const { left, top, width: room } = boxOf(piece, index);
    const text = isMixed ? inContext(node.data, index, index + piece.length) : piece;
    pen.fillText(text, left + (room - pen.measureText(text).width) / 2, top + ascent);
  };
  for (const { 0: piece, index } of node.data.matchAll(isMixed ? WHOLE : PIECES)) {
    // A long name goes on in the next line. What is in one line is written as a whole, because
    // some letters look different beside others, or are made from several signs.
    let [line, start] = ["", index];
    for (const sign of isInOneLine(piece, index) ? [piece] : piece) {
      if (line && !isInOneLine(line + sign, start)) {
        write(line, start);
        start += line.length;
        line = "";
      }
      line += sign;
    }
    write(line, start);
  }
};

/** `null` if it is neither a path nor a line. */
const outlineOf = (shape: SVGElement): Path2D | null => {
  const at = (name: string) => Number(shape.getAttribute(name));
  if (shape.tagName === "path") return new Path2D(shape.getAttribute("d") ?? "");
  if (shape.tagName !== "line") return null;
  const outline = new Path2D();
  outline.moveTo(at("x1"), at("y1"));
  outline.lineTo(at("x2"), at("y2"));
  return outline;
};

const drawLine = (pen: Pen, shape: SVGGraphicsElement, style: CSSStyleDeclaration) => {
  const outline = outlineOf(shape);
  const place = shape.getScreenCTM();
  if (!outline || !place) return;
  pen.save();
  pen.transform(place.a, place.b, place.c, place.d, place.e, place.f);
  pen.strokeStyle = style.stroke;
  pen.lineWidth = parseFloat(style.strokeWidth);
  pen.lineCap = style.strokeLinecap as CanvasLineCap;
  pen.stroke(outline);
  pen.restore();
};

/** Draws an element and all that is in it as the page shows them. */
const draw = (pen: Pen, element: Element, isInPicture: boolean) => {
  const style = getComputedStyle(element);
  if (style.display === "none" || element.matches(CONTROL)) return;
  const isDrawn = isInPicture || element.matches(MARK);
  pen.save();
  pen.globalAlpha *= Number(style.opacity);
  if (isDrawn && style.visibility === "visible") {
    if (element instanceof SVGElement) drawLine(pen, element as SVGGraphicsElement, style);
    else drawBox(pen, element, style);
  }
  const { overflowX, overflowY } = style;
  if (overflowX !== "visible" || overflowY !== "visible") {
    const { left, top, width, height } = element.getBoundingClientRect();
    // An element may cut off along one axis alone.
    const [x, wide] = overflowX === "visible" ? NO_LIMIT : [left, width];
    const [y, high] = overflowY === "visible" ? NO_LIMIT : [top, height];
    pen.beginPath();
    pen.rect(x, y, wide, high);
    pen.clip();
  }
  for (const child of element.childNodes) {
    if (child instanceof Element) draw(pen, child, isDrawn);
    else if (child instanceof Text && isDrawn && style.visibility === "visible") {
      drawText(pen, child, style);
    }
  }
  pen.restore();
};

/** Draws the stage as the page shows it at this moment, one pixel for each pixel of the screen. */
export const drawStage = (
  canvas: HTMLCanvasElement,
  stage: Element,
  { width, height, pixels }: CapturedPixels,
): CanvasRenderingContext2D => {
  canvas.width = width;
  canvas.height = height;
  // Everything is read back, so the GPU would be a detour.
  const pen = canvas.getContext("2d", { willReadFrequently: true });
  if (!pen) throw new Error("there is no canvas for the picture");
  const { buffer, byteOffset, byteLength } = pixels;
  const colors = new Uint8ClampedArray(buffer, byteOffset, byteLength);
  pen.putImageData(new ImageData(colors, width, height), 0, 0);
  // What follows is measured on the page.
  const page = stage.getBoundingClientRect();
  pen.scale(width / page.width, height / page.height);
  pen.translate(-page.left, -page.top);
  draw(pen, stage, false);
  return pen;
};

export interface StagePicture {
  /** A PNG with one pixel for each pixel of the screen. */
  blob: Blob;
  /** Which slice and which time it shows, and of which picture in the file. */
  name: string;
  /** Whether something was still on its way: the engine does not wait for ever. */
  isUnfinished: boolean;
}

/** The picture as it is on the stage, once it is at rest. `image` is the path of the open one in a
 * store that holds several. */
export const pictureOf = async (
  session: LensSession,
  stage: Element,
  image: string,
): Promise<StagePicture> => {
  const pixels = await session.capture();
  const canvas = document.createElement("canvas");
  drawStage(canvas, stage, pixels);
  // Now, because somebody may go on while it is packed.
  const name = pictureName(session.file, session.state.get(), image);
  const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, "image/png"));
  if (!blob) throw new Error("it is empty");
  return { blob, name, isUnfinished: pixels.isUnfinished };
};
