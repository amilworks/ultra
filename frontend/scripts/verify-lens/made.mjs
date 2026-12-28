/** Files that are made up here, and what is to be seen of them. */
import { forget } from "./browsers.mjs";
import { expectPicture } from "./pictures.mjs";

/** The document of a file. Each level has half the samples of the one before on every axis. `ultra`
 * says what OME-Zarr has no place for. If the file holds several pictures, `image` is the folder of
 * this one. So many channels are `together` in a chunk. */
export const documentOf = ({ size, chunk, type, times = 1, channels = 1, levels = 1, ...more }) => {
  const { image = "", ultra, together = 1 } = more;
  const names = ["t", "c", "z", "y", "x"];
  const kinds = { t: "time", c: "channel" };
  const steps = Array.from({ length: levels }, (_, level) => 2 ** level);
  const datasets = steps.map((step, level) => {
    const shift = (step - 1) / 2;
    return {
      path: String(level),
      coordinateTransformations: [
        { type: "scale", scale: [1, 1, step, step, step] },
        { type: "translation", translation: [0, 0, shift, shift, shift] },
      ],
    };
  });
  const axes = names.map((name) => ({ name, type: kinds[name] ?? "space" }));
  const ome = { version: "0.5", multiscales: [{ axes, datasets }] };
  const group = { zarr_format: 3, node_type: "group", attributes: { ome } };
  // No chunk is larger than its level.
  const chunkAt = (step) => chunk.map((edge, axis) => Math.min(edge, size[axis] / step));
  const folder = image && `${image}/`;
  const metadata = { [`${folder}zarr.json`]: JSON.stringify(group) };
  for (const [level, step] of steps.entries()) {
    metadata[`${folder}${level}/zarr.json`] = JSON.stringify({
      zarr_format: 3,
      node_type: "array",
      shape: [times, channels, ...size.map((edge) => edge / step).reverse()],
      data_type: type,
      chunk_grid: {
        name: "regular",
        configuration: { chunk_shape: [1, together, ...chunkAt(step).reverse()] },
      },
      chunk_key_encoding: { name: "default", configuration: { separator: "/" } },
      fill_value: 0,
      codecs: [{ name: "bytes", configuration: { endian: "little" } }],
      dimension_names: names,
    });
  }
  const store = "lens/store/made/";
  const document = { format: "ultra-lens", version: 1, store, image, metadata, ultra };
  return Buffer.from(JSON.stringify(document));
};

/** A file of which every picture tells what it is: how red it is counts times, and how green it
 * is counts slices, of which each chunk holds `depth`. The last bit is a pattern, because what is
 * all the same is not stored. */
export const MOMENTS = 40;
export const codeOf = (number) => 10 + 6 * number;
export const moments = (answer, depth = 1) => ({
  document: async () => {
    const size = { size: [64, 64, MOMENTS], chunk: [32, 32, depth], times: MOMENTS, channels: 2 };
    return documentOf({ ...size, type: "uint8" });
  },
  chunk: async (inStore) => {
    const [, , time, channel, z] = inStore.split("/").map(Number);
    const samples = Array.from({ length: depth }, (_, i) => {
      const code = codeOf(channel === 0 ? time : z * depth + i);
      return Uint8Array.from({ length: 32 * 32 }, (_, j) => code + (j % 2));
    });
    return Buffer.concat(samples);
  },
  answer,
});

/** How a moment is shown. Everything that is not data is blue. */
export const moment = ([time, slice]) => {
  const window = { low: 0, high: 255 };
  return {
    stage: {
      size: [48, 48],
      pixelRatio: 1,
      background: "#000080",
      pending: "#0000ff",
      lines: "#ffffff",
      viewports: [
        { id: 1, look: "z", x: 0, y: 0, width: 48, height: 48, background: "#000080" },
      ],
    },
    view: {
      time,
      focus: [32, 32, slice],
      channels: [
        { channel: 0, window, color: { solid: "#ff0000" } },
        { channel: 1, window, color: { solid: "#00ff00" } },
      ],
    },
    tolerance: { limit: 1, outliers: 0, mean: 1 },
  };
};
export const plain = (colour) => Uint8Array.from({ length: 48 * 48 * 4 }, (_, i) => colour[i % 4]);
export const pictureOf = ([time, slice]) => plain([codeOf(time), codeOf(slice), 0, 255]);

export const expectMoment = (visitor, title, at) =>
  expectPicture(visitor, title, moment(at), pictureOf(at));

/** Shows another moment of the open file. */
export const goTo = async (visitor, at) => {
  await forget(visitor);
  await visitor.place.evaluate((place, view) => place.engine.setView(view), moment(at).view);
};
