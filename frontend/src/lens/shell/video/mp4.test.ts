import { describe, expect, it } from "vitest";
import { mp4Head, type Index, type Track } from "./mp4";

/** Boxes with others in them, and how many bytes stand before these. */
const HOLDS: Record<string, number> = {
  moov: 0,
  trak: 0,
  mdia: 0,
  minf: 0,
  dinf: 0,
  stbl: 0,
  dref: 8,
  stsd: 8,
  avc1: 78,
  vp09: 78,
};

/** The boxes of a file by their path, each with its content. */
const boxesOf = (bytes: Uint8Array, path = "", all = new Map<string, DataView>()) => {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  for (let at = 0; at < bytes.length; ) {
    const size = view.getUint32(at);
    const kind = String.fromCharCode(...bytes.subarray(at + 4, at + 8));
    const end = kind === "mdat" ? bytes.length : at + size;
    const content = bytes.subarray(at + 8, end);
    const name = `${path}${kind}`;
    all.set(name, new DataView(content.buffer, content.byteOffset, content.byteLength));
    if (kind in HOLDS) boxesOf(content.subarray(HOLDS[kind]), `${name}/`, all);
    at = end;
  }
  return all;
};
/** Numbers of 32 bits, from some byte on. */
const numbers = (view: DataView | undefined, from = 0): number[] =>
  view
    ? Array.from({ length: (view.byteLength - from) / 4 }, (_, n) => view.getUint32(from + 4 * n))
    : [];

const TABLES = "moov/trak/mdia/minf/stbl/";
const H264: Track = {
  width: 640,
  height: 360,
  rate: 10,
  codec: { kind: "avc1", description: Uint8Array.of(1, 100, 0, 40, 255) },
};
const VP9: Track = { ...H264, codec: { kind: "vp09", level: 51 } };
const INDEX: Index = { sizes: [900, 20, 30, 800], keys: [0, 3] };

describe("the beginning of a video", () => {
  const head = mp4Head(H264, INDEX);
  const boxes = boxesOf(head);

  it("says everything before the first picture, so that a player can begin at once", () => {
    const outer = [...boxes.keys()].filter((path) => !path.includes("/"));
    expect(outer).toEqual(["ftyp", "moov", "mdat"]);
    expect(numbers(boxes.get(`${TABLES}stco`))).toEqual([0, 1, head.length]);
    // The last box is as long as its name and all pictures.
    expect(new DataView(head.buffer).getUint32(head.length - 8)).toBe(8 + 1750);
  });

  it("says how large each picture is, how long it is seen, and which ones stand alone", () => {
    expect(numbers(boxes.get(`${TABLES}stsz`))).toEqual([0, 0, 4, 900, 20, 30, 800]);
    expect(numbers(boxes.get(`${TABLES}stss`))).toEqual([0, 2, 1, 4]);
    // Four that last 1000 of 10,000 parts of a second.
    expect(numbers(boxes.get(`${TABLES}stts`))).toEqual([0, 1, 4, 1000]);
    expect(numbers(boxes.get("moov/trak/mdia/mdhd")).slice(3, 5)).toEqual([10_000, 4000]);
    expect(numbers(boxes.get("moov/mvhd")).slice(3, 5)).toEqual([10_000, 4000]);
  });

  it("says how wide and high it is", () => {
    const track = numbers(boxes.get("moov/trak/tkhd"));
    expect(track.slice(-2)).toEqual([640 * 65_536, 360 * 65_536]);
    expect(boxes.get(`${TABLES}stsd`)?.getUint16(8 + 8 + 24)).toBe(640);
    expect(boxes.get(`${TABLES}stsd`)?.getUint16(8 + 8 + 26)).toBe(360);
  });

  it("says that the colors are those of BT.709 with the curve of sRGB, in the limited range", () => {
    const color = boxes.get(`${TABLES}stsd/avc1/colr`);
    expect([4, 6, 8].map((at) => color?.getUint16(at))).toEqual([1, 13, 1]);
    expect(color?.getUint8(10)).toBe(0);
  });

  it("describes the packing: H.264 as the encoder says, VP9 by its profile and level", () => {
    const { buffer, byteOffset, byteLength } = boxes.get(`${TABLES}stsd/avc1/avcC`)!;
    expect([...new Uint8Array(buffer, byteOffset, byteLength)]).toEqual([1, 100, 0, 40, 255]);
    const described = boxesOf(mp4Head(VP9, INDEX)).get(`${TABLES}stsd/vp09/vpcC`)!;
    // Version 1, profile 0, level 5.1, 8 bits, and the same colors.
    expect([0, 4, 5, 6, 7, 8, 9].map((at) => described.getUint8(at))).toEqual([
      1, 0, 51, 0x82, 1, 13, 1,
    ]);
  });
});

it("has room for more than 4 GB, and for very many pictures", () => {
  const large = mp4Head(H264, { ...INDEX, sizes: [3e9, 2e9, 1, 1] });
  const end = new DataView(large.buffer, large.length - 16);
  expect([0, 1, 2, 3].map((n) => end.getUint32(4 * n))).toEqual([1, 0x6d646174, 1, 705_032_722]);
  expect(numbers(boxesOf(large).get(`${TABLES}stco`))[2]).toBe(large.length);
  const sizes = Array.from({ length: 200_000 }, () => 50_000);
  const all = sizes.map((_, place) => place);
  const many = mp4Head(H264, { sizes, keys: all });
  expect(numbers(boxesOf(many).get(`${TABLES}stsz`))).toHaveLength(200_003);
});
