/** Pictures as files, for people to look at, and back again. */
import assert from "node:assert/strict";
import { crc32, deflateSync, inflateSync } from "node:zlib";

const SIGNATURE = Buffer.from("89504e470d0a1a0a", "hex");

const chunkOf = (type, body) => {
  const named = Buffer.concat([Buffer.from(type), body]);
  const [length, sum] = [Buffer.alloc(4), Buffer.alloc(4)];
  length.writeUInt32BE(body.length);
  sum.writeUInt32BE(crc32(named));
  return Buffer.concat([length, named, sum]);
};

/** `pixels` has four bytes for each pixel, line by line. */
export const toPng = (pixels, width) => {
  const [row, height] = [4 * width, pixels.length / 4 / width];
  const header = Buffer.alloc(13);
  header.writeUInt32BE(width, 0);
  header.writeUInt32BE(height, 4);
  // 8 bits, with a colour and an opacity.
  header.set([8, 6], 8);
  // Every line begins with a 0: it is stored as it is.
  const lines = Buffer.alloc((row + 1) * height);
  for (let y = 0; y < height; y += 1) {
    lines.set(pixels.subarray(y * row, (y + 1) * row), y * (row + 1) + 1);
  }
  const body = [chunkOf("IHDR", header), chunkOf("IDAT", deflateSync(lines))];
  return Buffer.concat([SIGNATURE, ...body, chunkOf("IEND", Buffer.alloc(0))]);
};

/** A byte is counted from the one before (1), the one above (2), their average (3), or the one of
 * the three around it that the other two point to (4). */
const foretold = (kind, left, above, corner) => {
  if (kind === 1) return left;
  if (kind === 2) return above;
  if (kind === 3) return (left + above) >> 1;
  const toLeft = Math.abs(above - corner);
  const toAbove = Math.abs(left - corner);
  const toCorner = Math.abs(left + above - 2 * corner);
  if (toLeft <= toAbove && toLeft <= toCorner) return left;
  return toAbove <= toCorner ? above : corner;
};

/** The pixels of a file as a browser writes it. */
export const fromPng = (file) => {
  assert.ok(file.subarray(0, 8).equals(SIGNATURE), "it is no PNG");
  const parts = [];
  for (let at = 8; at < file.length; at += 12 + file.readUInt32BE(at)) {
    const type = file.toString("latin1", at + 4, at + 8);
    parts.push({ type, body: file.subarray(at + 8, at + 8 + file.readUInt32BE(at)) });
  }
  const [header] = parts.map(({ body }) => body);
  const [width, height] = [header.readUInt32BE(0), header.readUInt32BE(4)];
  const [depth, kind, , , isWoven] = header.subarray(8);
  assert.ok(depth === 8 && (kind === 2 || kind === 6) && !isWoven, "a PNG of another kind");
  const step = kind === 6 ? 4 : 3;
  const row = width * step;
  const packed = parts.filter(({ type }) => type === "IDAT").map(({ body }) => body);
  const lines = inflateSync(Buffer.concat(packed));
  const pixels = new Uint8Array(4 * width * height).fill(255);
  let above = new Uint8Array(row);
  for (let y = 0; y < height; y += 1) {
    const from = y * (row + 1) + 1;
    const line = lines.subarray(from, from + row);
    const filter = lines[from - 1];
    for (let i = 0; filter > 0 && i < row; i += 1) {
      const left = i < step ? 0 : line[i - step];
      const corner = i < step ? 0 : above[i - step];
      line[i] += foretold(filter, left, above[i], corner);
    }
    for (let i = 0, to = 4 * y * width; i < row; i += step, to += 4) {
      for (let part = 0; part < step; part += 1) pixels[to + part] = line[i + part];
    }
    above = line;
  }
  return { width, height, pixels };
};
