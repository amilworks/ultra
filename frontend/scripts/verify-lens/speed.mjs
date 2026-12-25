/** How soon large volumes appear, and how smoothly they move. */
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";

import { forget, leave, renderer, visit } from "./browsers.mjs";
import { documentOf, moment } from "./made.mjs";
import { OUT } from "./places.mjs";
import { publish } from "./server.mjs";

const VOLUMES = [
  { name: "512³", edge: 512, channels: 1, levels: 1 },
  { name: "512³, 4 channels", edge: 512, channels: 4, levels: 1 },
  { name: "1024³", edge: 1024, channels: 1, levels: 4 },
  { name: "1024³, 4 channels", edge: 1024, channels: 4, levels: 4 },
];
/** The edge of a chunk. Everything repeats itself after two of them. */
const EDGE = 64;

/** A chunk with tubes in the dark and some noise. `from` is its first sample. */
const tubes = (step, channel, from) => {
  const wave = (start, shift) =>
    Array.from({ length: EDGE }, (_, i) =>
      Math.sin((Math.PI * (start + step * i + 11 * channel + shift)) / EDGE),
    );
  const [sinZ, sinY, sinX] = from.map((start) => wave(start, 0));
  const [cosZ, cosY, cosX] = from.map((start) => wave(start, EDGE / 2));
  const values = new Uint16Array(EDGE ** 3);
  for (let i = 0; i < values.length; i += 1) {
    const [x, y, z] = [i % EDGE, Math.floor(i / EDGE) % EDGE, Math.floor(i / EDGE ** 2)];
    const inside = sinX[x] * cosY[y] + sinY[y] * cosZ[z] + sinZ[z] * cosX[x] - 0.6;
    values[i] = Math.max(inside, 0) * 40_000 + ((i * 7919) % 251);
  }
  return Buffer.from(values.buffer);
};

/** A large volume. Its chunks are made before anything is measured. */
const volumeOf = ({ edge, channels, levels }) => {
  const chunks = new Map();
  for (let level = 0; level < levels; level += 1) {
    for (let channel = 0; channel < channels; channel += 1) {
      for (let corner = 0; corner < 8; corner += 1) {
        const at = [corner >> 2, (corner >> 1) % 2, corner % 2];
        const from = at.map((index) => index * EDGE * 2 ** level);
        chunks.set([level, channel, ...at].join(), tubes(2 ** level, channel, from));
      }
    }
  }
  const size = [edge, edge, edge];
  const chunk = [EDGE, EDGE, EDGE];
  return {
    document: async () => documentOf({ size, chunk, type: "uint16", channels, levels }),
    chunk: async (inStore) => {
      const [level, , , channel, ...at] = inStore.split("/").map(Number);
      return chunks.get([level, channel, ...at.map((index) => index % 2)].join());
    },
  };
};

/** When each slice was shown without gaps for the first time. */
const slicesOf = ({ place }) =>
  place.evaluate((place) => {
    const seen = new Map();
    for (const { at, shown, viewports } of place.reports) {
      const [, , z] = shown.slices;
      if (viewports[0].state !== "loading" && !seen.has(z)) seen.set(z, at);
    }
    return [...seen.values()].map((at) => performance.timeOrigin + at);
  });

/** How often something happened, and the longest time without it. */
const paceOf = (times, from, to) => {
  const all = [from, ...times.filter((time) => time > from && time < to), to];
  const gaps = all.slice(1).map((time, i) => time - all[i]);
  return {
    perSecond: Math.round(((all.length - 2) * 1000) / (to - from)),
    longestMs: Math.round(Math.max(...gaps)),
  };
};

/** Changes something in every refresh of the screen, and measures how the pictures follow. */
const measure = async (visitor, kind, view) => {
  await renderer(visitor).evaluate(() => {
    self.shown = [];
  });
  await forget(visitor);
  const [from, to] = await visitor.place.evaluate(
    async ({ engine }, [kind, view]) => {
      const clock = () => performance.timeOrigin + performance.now();
      const from = clock();
      for (let i = 1; clock() < from + 1500; i += 1) {
        if (kind === "turn") engine.gesture(1, { kind: "orbit", dx: 6, dy: 2 });
        const window = { low: 500, high: 9000 + 150 * (i % 100) };
        const channels = view.channels.map((channel) => ({ ...channel, window }));
        if (kind === "window") engine.setView({ ...view, channels });
        const [x, y, z] = view.focus;
        if (kind === "slices") engine.setView({ ...view, focus: [x, y, z + i] });
        await new Promise(requestAnimationFrame);
      }
      return [from, clock()];
    },
    [kind, view],
  );
  const pace = paceOf(await renderer(visitor).evaluate(() => self.shown), from, to);
  if (kind !== "slices") return pace;
  // Pictures are also drawn while a slice has gaps. The slower one of both counts.
  const whole = paceOf(await slicesOf(visitor), from, to);
  return {
    perSecond: Math.min(pace.perSecond, whole.perSecond),
    longestMs: Math.max(pace.longestMs, whole.longestMs),
  };
};

const measureVolume = async (where, volume) => {
  const [width, height] = [1920, 1080];
  const visitor = await visit(where, { screen: [width, height] });
  // Both kinds of graphics have a call that puts a picture on the canvas.
  await renderer(visitor).evaluate(() => {
    const watch = (owner, name) => {
      const original = owner.prototype[name];
      owner.prototype[name] = function (...args) {
        self.shown.push(performance.timeOrigin + performance.now());
        return original.apply(this, args);
      };
    };
    self.shown = [];
    watch(GPUCanvasContext, "getCurrentTexture");
    watch(WebGL2RenderingContext, "blitFramebuffer");
  });
  const colours = ["#ffffff", "#ff4040", "#40ff40", "#4040ff"];
  const middle = volume.edge / 2;
  const view = {
    time: 0,
    focus: [middle, middle, middle / 2],
    channels: Array.from({ length: volume.channels }, (_, channel) => ({
      channel,
      window: { low: 500, high: 24_000 },
      color: { solid: colours[channel] },
    })),
    volume: { mode: "composite" },
  };
  const stage = (look) => ({
    ...moment([0, 0]).stage,
    size: [width, height],
    viewports: [{ id: 1, look, x: 0, y: 0, width, height, background: "#000000" }],
  });
  const loaded = await visitor.place.evaluate(
    async (place, [address, scene, ms]) => {
      const from = performance.now();
      // A report comes before the GPU has drawn anything, and pixels come after it.
      const drawn = async (is) => {
        const { viewports } = await place.until(({ viewports: [view] }) => is(view), ms);
        await place.engine.capture({ withinMs: 0 });
        const [{ state, detail }] = viewports;
        return { ms: Math.round(performance.now() - from), state, level: detail.level };
      };
      await place.open(address);
      place.show(scene);
      const first = await drawn(({ state }) => state !== "loading");
      // What does not fit into the memory of the GPU is left out: "incomplete".
      const exact = await drawn(({ state, exact }) => state.endsWith("complete") && exact);
      return { first, exact };
    },
    [publish(volumeOf(volume)), { stage: stage("volume"), view }, visitor.patienceMs],
  );
  const result = { where, volume: volume.name, ...loaded };
  result.turn = await measure(visitor, "turn", view);
  result.window = await measure(visitor, "window", view);
  await forget(visitor);
  await visitor.place.evaluate(
    async (place, [stage, ms]) => {
      place.setStage(stage);
      await place.rest(ms);
    },
    [stage("z"), visitor.patienceMs],
  );
  result.slices = await measure(visitor, "slices", view);
  await leave(visitor);
  return result;
};

export const measureAll = async (wheres) => {
  const load = `${os.loadavg()[0].toFixed(1)} on ${os.availableParallelism()} cores`;
  const results = [];
  const widths = [19, 17, 11, 11, 11, 14, 14, 14];
  const line = (cells) => {
    console.log(cells.map((cell, i) => cell.padEnd(widths[i])).join(""));
  };
  line(["", "", "first", "exact", "level", "turning", "window", "slices"]);
  for (const volume of VOLUMES) {
    for (const where of wheres) {
      const result = await measureVolume(where, volume);
      results.push(result);
      const { first, exact, turn, window, slices } = result;
      const level = exact.state === "complete" ? `${exact.level}` : `part of ${exact.level}`;
      const motions = [turn, window, slices].map((of) => `${of.perSecond}/s ${of.longestMs} ms`);
      line([volume.name, where, `${first.ms} ms`, `${exact.ms} ms`, level, ...motions]);
    }
  }
  console.log(`
first: a picture without gaps, which may be coarse. exact: the final one.
Then new pictures per second and the longest time without one, on 1920 x 1080 pixels.
Slices with gaps do not count.
Before, the machine had a load of ${load}.`);
  await fs.writeFile(path.join(OUT, "speed.json"), JSON.stringify({ load, results }, null, 2));
};
