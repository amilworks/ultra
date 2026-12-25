/** The stage as a picture: what the engine has drawn, and over it what is written on it. */
import { pictureName } from "../model/position";
import type { LensSession } from "../session/session";

type Pen = CanvasRenderingContext2D;

/** Parts of the stage that carry this mark are part of the picture, with all that is in them. */
const MARK = "[data-in-picture]";

/** What can be pressed is of no use in a picture. */
const CONTROL = "button, a";

/** Words, but digits one by one: on the screen they may all have the same width, which a canvas
 * cannot be told. Then a narrow one stands in the middle of its place. Quotation marks are apart,
 * too, because around words that run from right to left they stand at the far ends of them all. */
const PIECES = /\d\p{M}*|[“”]|[^\d\s“”]+/gu;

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

/** Writes a text where the page has put it, line by line and word by word. */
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
  const write = (piece: string, index: number) => {
    const { left, top, width: room } = boxOf(piece, index);
    pen.fillText(piece, left + (room - pen.measureText(piece).width) / 2, top + ascent);
  };
  for (const { 0: piece, index } of node.data.matchAll(PIECES)) {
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
  if (style.overflow !== "visible") {
    const { left, top, width, height } = element.getBoundingClientRect();
    pen.beginPath();
    pen.rect(left, top, width, height);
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
  const { width, height, pixels, isUnfinished } = await session.capture();
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const pen = canvas.getContext("2d");
  if (!pen) throw new Error("there is no canvas for the picture");
  const { buffer, byteOffset, byteLength } = pixels;
  const colors = new Uint8ClampedArray(buffer, byteOffset, byteLength);
  pen.putImageData(new ImageData(colors, width, height), 0, 0);
  // What follows is measured on the page.
  const page = stage.getBoundingClientRect();
  pen.scale(width / page.width, height / page.height);
  pen.translate(-page.left, -page.top);
  draw(pen, stage, false);
  // Now, because somebody may go on while it is packed.
  const name = pictureName(session.file, session.state.get(), image);
  const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, "image/png"));
  if (!blob) throw new Error("it is empty");
  return { blob, name, isUnfinished };
};
