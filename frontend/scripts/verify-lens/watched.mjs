/** Small videos of which every picture is known, as the server hands them out. */
import fs from "node:fs/promises";
import path from "node:path";

import { documentOf } from "./made.mjs";
import { FRONTEND } from "./places.mjs";

/** The videos that the server's reader is tested with, and what ffprobe says of them. */
const VIDEOS = path.resolve(FRONTEND, "../backend/controlplane/internal/video/testdata");
/** Short, so that pictures reach from one part into the next. */
const PART_BYTES = 1000;
const MATRICES = { bt709: { red: 0.2126, blue: 0.0722 } };
const OLD_MATRIX = { red: 0.299, blue: 0.114 };
/** An index has so many bytes for each picture. */
const ENTRY = 16;

/** All show the same: a colour that goes around the circle, a white box that moves to the right and a
 * black one that moves down. */
export const WATCHED = [
  { name: "vp8.webm", codec: "vp8" },
  { name: "vp9.webm", codec: "vp09.00.62.08" },
  // Many of its pictures need a later one, it is turned, and its decoder has to be told more.
  { name: "painted.mov", codec: "avc1.64000d", turned: 3 },
];
export const TIMES = 24;
const SIZE = [90, 62];

/** What the box of an MP4 file with this name holds. */
const boxIn = (file, name) => {
  const at = file.indexOf(name);
  return at < 0 ? undefined : file.subarray(at + 4, at - 4 + file.readUInt32BE(at - 4));
};

/** The video as a file of the checks. `harm` changes its bytes, and `answer` its server. */
export const watched = async ({ name, codec, turned = 0 }, { harm, answer } = {}) => {
  const bytes = await fs.readFile(path.join(VIDEOS, name));
  const probed = JSON.parse(await fs.readFile(path.join(VIDEOS, "ffprobe.json"), "utf8"));
  const { frames, matrix } = probed.find((one) => one.name === name);
  // There a block begins with four bytes of its own.
  const before = name.endsWith(".webm") ? 4 : 0;
  const moments = frames.map(([, , ms]) => ms).sort((a, b) => a - b);
  const index = Buffer.alloc(ENTRY * frames.length);
  for (const [i, [place, size, ms, isKey]] of frames.entries()) {
    index.writeBigUInt64LE(BigInt(place + before), ENTRY * i);
    index.writeUInt32LE((size | (isKey << 31)) >>> 0, ENTRY * i + 8);
    index.writeInt32LE(moments.indexOf(ms), ENTRY * i + 12);
  }
  harm?.(bytes, frames);
  const config = boxIn(bytes, "avcC")?.toString("base64");
  const [width, height] = SIZE;
  const video = {
    ...{ codec, config, width, height, turned, ...(MATRICES[matrix] ?? OLD_MATRIX) },
    ...{ index: "video/index", parts: "video/parts/", part_bytes: PART_BYTES, bytes: bytes.length },
  };
  const size = [...(turned % 2 ? [height, width] : SIZE), 1];
  const ultra = { semantics: "rgb", time: { step: 0.1, unit: "second" }, video };
  const grid = { size, chunk: [512, 512, 1], type: "uint8", times: TIMES, channels: 3, together: 3 };
  return {
    document: async () => documentOf({ ...grid, ultra }),
    chunk: async (inStore) => {
      if (inStore === "video/index") return index;
      const [, number] = /^video\/parts\/(\d+)$/.exec(inStore) ?? [];
      if (number === undefined) return null;
      return bytes.subarray(PART_BYTES * number, PART_BYTES * (Number(number) + 1));
    },
    /** The file as somebody has uploaded it. */
    whole: bytes,
    answer,
  };
};

const hue = (turn) => {
  const part = (shift) => {
    const at = (((turn + shift) % 1) + 1) % 1;
    const share = Math.min(Math.max(Math.abs(at * 6 - 3) - 1, 0), 1);
    // As `hsl(… 80% 50%)`.
    return 255 * (0.1 + 0.8 * share);
  };
  return [part(0), part(2 / 3), part(1 / 3)];
};

/** The colour of a pixel of the upright picture at a time point. Nothing where an edge is near: a
 * video has fewer colours than pixels. */
export const colorAt = ({ turned = 0 }, time, [x, y]) => {
  // Three turns to the right are one to the left: what was on the right is above.
  const [column, row] = turned === 3 ? [SIZE[0] - 1 - y, x] : [x, y];
  const near = ([left, top, width, height], margin) =>
    column >= left - margin &&
    column < left + width + margin &&
    row >= top - margin &&
    row < top + height + margin;
  const boxes = [
    { box: [60, 2 * time, 20, 6], color: [0, 0, 0] },
    { box: [3 * time, 20, 12, 12], color: [255, 255, 255] },
  ];
  const present = boxes.filter(({ box }) => near(box, 3));
  if (present.length === 0) return hue(time / TIMES);
  const [{ box, color }] = present;
  return present.length === 1 && near(box, -2) ? color : null;
};
