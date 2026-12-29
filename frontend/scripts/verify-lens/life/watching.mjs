/** Videos that somebody has uploaded: a browser decodes them, and the engine shows their pictures. */
import assert from "node:assert/strict";
import { setTimeout as pause } from "node:timers/promises";

import { SHORT_MS } from "../browsers.mjs";
import { publish } from "../server.mjs";
import { colorAt, TIMES, WATCHED, watched } from "../watched.mjs";

/** The pixels of the stage along an edge: one and a half for each of the longer side of a picture. */
const EDGE = 135;
/** So many of 255 levels a colour may be away. Videos are packed with losses, and one of these pictures has
 * lost 13.7 in its file. If the range of the samples is mistaken, it is 20. */
const AWAY = 14;
/** A jump to the end, a step back over a key, into the middle, and steps on from there. */
const PLACES = [0, TIMES - 1, 11, 5, 6, 7, 13, 12, 0];

const sceneAt = (time) => {
  const viewport = { id: 1, look: "z", x: 0, y: 0, width: EDGE, height: EDGE };
  const channels = ["#ff0000", "#00ff00", "#0000ff"].map((solid, channel) => ({
    ...{ channel, window: { low: 0, high: 255 }, color: { solid } },
  }));
  return {
    stage: {
      ...{ size: [EDGE, EDGE], pixelRatio: 1, background: "#000080", pending: "#0000ff" },
      ...{ lines: "#ffffff", viewports: [{ ...viewport, background: "#000080" }] },
    },
    view: { time, focus: [30, 30, 0], channels },
  };
};

/** Shows a time point and waits for all of its picture. */
const watch = (visitor, time) =>
  visitor.place.evaluate(
    async (place, [view, ms]) => {
      place.engine.setView(view);
      const report = await place.until(
        ({ shown, loading, viewports: [{ state, exact }] }) =>
          shown.time === view.time && loading === 0 && state === "complete" && exact,
        ms,
      );
      const { pixels } = await place.engine.capture();
      return { frame: report.viewports[0].plane.frame, pixels };
    },
    [sceneAt(time).view, visitor.patienceMs],
  );

/** Whether what is on the stage is this picture of the video, the right way up. */
const expectWatched = async (visitor, video, time) => {
  const { frame, pixels } = await watch(visitor, time);
  const size = video.turned ? [62, 90] : [90, 62];
  const [across, down] = [frame.du[0], frame.dv[1]];
  let seen = 0;
  for (let y = 0; y < size[1]; y += 2) {
    for (let x = 0; x < size[0]; x += 2) {
      const wanted = colorAt(video, time, [x, y]);
      if (!wanted) continue;
      const column = Math.floor((x - frame.origin[0]) / across);
      const row = Math.floor((y - frame.origin[1]) / down);
      const at = 4 * (row * EDGE + column);
      const found = [...pixels.slice(at, at + 3)];
      const away = Math.max(...found.map((value, i) => Math.abs(value - wanted[i])));
      const where = `${video.name}, picture ${time}, at ${x}, ${y}`;
      assert.ok(away <= AWAY, `${where}: ${found}, and not ${wanted.map(Math.round)}`);
      seen += 1;
    }
  }
  assert.ok(seen > 500, `only ${seen} places were looked at`);
};

const openVideo = async (visitor, video, more) => {
  const address = publish(await watched(video, more));
  return visitor.place.evaluate(
    async (place, [address, { stage, view }]) => {
      place.setStage(stage);
      const opened = await place.open(address).catch(({ failure }) => ({ failure }));
      if (opened.failure) return { failure: opened.failure };
      place.engine.setView(view);
      return { times: opened.info.times, isFilm: opened.info.isFilm };
    },
    [address, sceneAt(0)],
  );
};

/** Whether this browser has a decoder for a video. */
const isDecodable = (visitor, { codec }) =>
  visitor.page
    ? visitor.place.evaluate(
        async (_, codec) => (await VideoDecoder.isConfigSupported({ codec })).supported,
        codec,
      )
    : true;

const everyPicture = {
  name: "videos, back and forth",
  isOnce: true,
  async run(visitor) {
    for (const video of WATCHED) {
      const opened = await openVideo(visitor, video);
      if (!(await isDecodable(visitor, video))) {
        assert.equal(opened.failure, "unsupported", video.name);
        continue;
      }
      assert.deepEqual(opened, { times: TIMES, isFilm: true }, video.name);
      for (const time of PLACES) await expectWatched(visitor, video, time);
    }
  },
};

export const WATCHING = [
  everyPicture,
  // It has decoders of its own.
  { ...everyPicture, name: "videos, back and forth, in Safari", isForSafari: true },
  {
    name: "a video of which some bytes are wrong",
    isOnce: true,
    async run(visitor) {
      const [video] = WATCHED;
      const harm = (bytes, frames) => {
        const [place, size] = frames[TIMES / 2 + 2];
        bytes.fill(0xff, place + 4, place + 4 + size);
      };
      assert.equal((await openVideo(visitor, video, { harm })).failure, undefined);
      await expectWatched(visitor, video, 3);
      // Nobody can say what a decoder makes of it. But it comes to an end, and harms no others.
      await visitor.place.evaluate(
        async (place, [view, ms]) => {
          place.engine.setView(view);
          await place.until(({ shown, loading }) => shown.time === view.time && !loading, ms);
        },
        [sceneAt(TIMES - 1).view, visitor.patienceMs],
      );
      for (const time of [11, 12, 4]) await expectWatched(visitor, video, time);
    },
  },
  {
    name: "a video from a server that is slow and refuses",
    isOnce: true,
    async run(visitor) {
      const [, video] = WATCHED;
      let [isWell, count] = [false, 0];
      // The second half of the file is refused at first.
      const answer = async ({ path, response, give }) => {
        count += 1;
        await pause((count * 37) % 50);
        if (isWell || !/parts\/[3-9]/.test(path)) await give();
        else response.writeHead(500).end();
      };
      assert.equal((await openVideo(visitor, video, { answer })).failure, undefined);
      await expectWatched(visitor, video, 2);
      const { problem } = await visitor.place.evaluate(
        async (place, [view, ms]) => {
          place.engine.setView(view);
          const isLost = ({ shown, viewports: [{ state }] }) =>
            shown.time === view.time && state === "incomplete";
          return place.until(isLost, ms);
        },
        [sceneAt(TIMES - 1).view, SHORT_MS],
      );
      assert.equal(problem, "server");
      isWell = true;
      await visitor.place.evaluate((place) => place.engine.retry());
      await expectWatched(visitor, video, TIMES - 1);
    },
  },
];
