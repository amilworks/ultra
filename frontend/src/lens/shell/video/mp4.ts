/** Writes an MP4 file: one track of pictures that are all shown equally long. What the player needs
 * to know stands before the pictures, so that it can begin while the file is still loading.
 * ISO/IEC 14496-12, and for how a codec is described 14496-15 and the binding of VP9. */

/** What does not fit into 32 bits: only the pictures of a very long video. */
const LARGE = 2 ** 32;

const u16 = (...values: number[]): number[] =>
  values.flatMap((value) => [(value >>> 8) & 255, value & 255]);
const list = (values: number[]): number[] =>
  values.flatMap((value) => [...u16(value >>> 16), ...u16(value & 0xffff)]);
const u32 = (...values: number[]): number[] => list(values);
const u64 = (value: number): number[] => u32(Math.floor(value / LARGE), value % LARGE);
const name = (text: string): number[] => [...text].map((sign) => sign.charCodeAt(0));
const zeros = (count: number): number[] => Array.from({ length: count }, () => 0);

const box = (kind: string, ...parts: number[][]): number[] => {
  const content = parts.flat();
  return [...u32(content.length + 8), ...name(kind), ...content];
};
/** Most boxes begin with a version and three bytes of flags. */
const full = (kind: string, flags: number, ...parts: number[][]): number[] =>
  box(kind, u32(flags), ...parts);

/** Leaves everything where it is. */
const MATRIX = u32(0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x40000000);

export interface Track {
  width: number;
  height: number;
  /** Pictures per second. */
  rate: number;
  /** How the pictures are packed. H.264 has a description, which begins with the version. */
  codec: { kind: "avc1"; description: Uint8Array } | { kind: "vp09"; level: number };
}

/** The pictures, one after the other. */
export interface Index {
  /** In bytes. */
  sizes: number[];
  /** Those that can be read without the ones before. */
  keys: number[];
}

/** The colours are those of a page: sRGB, as BT.709 mixes them, in the limited range that every
 * player expects. The numbers are those of ISO/IEC 23091-2. */
const COLORS = { primaries: 1, transfer: 13, matrix: 1 };

const configOf = ({ codec }: Track): number[] => {
  if (codec.kind === "avc1") return box("avcC", [...codec.description]);
  const { primaries, transfer, matrix } = COLORS;
  // Profile 0 with 8 bits, and one colour for four pixels.
  const look = [0, codec.level, (8 << 4) | (1 << 1), primaries, transfer, matrix];
  return full("vpcC", 1 << 24, look, u16(0));
};

const sampleEntry = (track: Track): number[] => {
  const { width, height, codec } = track;
  const { primaries, transfer, matrix } = COLORS;
  return box(
    codec.kind,
    zeros(6),
    u16(1),
    zeros(16),
    u16(width, height),
    // 72 dots per inch.
    u32(0x480000, 0x480000, 0),
    u16(1),
    zeros(32),
    u16(24, 0xffff),
    configOf(track),
    box("colr", name("nclx"), u16(primaries, transfer, matrix), [0]),
  );
};

/** Everything before the pictures, if the first of them begins at `start`. */
const headOf = (track: Track, { sizes, keys }: Index, start: number): number[] => {
  const { width, height, rate, codec } = track;
  const { length } = sizes;
  // One picture is 1000 ticks, so that a rate such as 7.5 is whole, too.
  const [scale, tick] = [Math.round(rate * 1000), 1000];
  const duration = length * tick;
  const table = box(
    "stbl",
    full("stsd", 0, u32(1), sampleEntry(track)),
    full("stts", 0, u32(1, length, tick)),
    full("stss", 0, u32(keys.length), list(keys.map((key) => key + 1))),
    full("stsc", 0, u32(1, 1, length, 1)),
    full("stsz", 0, u32(0, length), list(sizes)),
    full("stco", 0, u32(1, start)),
  );
  const media = box(
    "minf",
    full("vmhd", 1, zeros(8)),
    box("dinf", full("dref", 0, u32(1), full("url ", 1))),
    table,
  );
  const movie = [
    ...u32(0, 0, scale, duration, 0x10000),
    ...u16(0x100),
    ...zeros(10),
    ...MATRIX,
    ...zeros(24),
    // The number that the next track would have.
    ...u32(2),
  ];
  const picture = [
    ...u32(0, 0, 1, 0, duration),
    ...zeros(16),
    ...MATRIX,
    ...u32(width * 0x10000, height * 0x10000),
  ];
  return [
    ...box("ftyp", name("isom"), u32(0x200), name(`isomiso2${codec.kind}mp41`)),
    ...box(
      "moov",
      full("mvhd", 0, movie),
      box(
        "trak",
        full("tkhd", 3, picture),
        box(
          "mdia",
          full("mdhd", 0, u32(0, 0, scale, duration), u16(0x55c4, 0)),
          full("hdlr", 0, u32(0), name("vide"), zeros(12), name("Pictures\0")),
          media,
        ),
      ),
    ),
  ];
};

/** The beginning of the file. The pictures follow one after the other. */
export const mp4Head = (track: Track, index: Index): Uint8Array<ArrayBuffer> => {
  const bytes = index.sizes.reduce((sum, size) => sum + size, 0);
  const isLarge = bytes + 8 >= LARGE;
  const start = isLarge
    ? [...u32(1), ...name("mdat"), ...u64(bytes + 16)]
    : [...u32(bytes + 8), ...name("mdat")];
  const { length } = headOf(track, index, 0);
  return Uint8Array.from([...headOf(track, index, length + start.length), ...start]);
};
