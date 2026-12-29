/** Videos, which a browser packs and plays itself. */
import assert from "node:assert/strict";

/** More than a second of it, so that there is a second picture that stands alone. */
const VIDEO = { width: 640, height: 360, rate: 10, pictures: 16 };
const COLORS = [
  [200, 30, 30],
  [30, 160, 60],
  [40, 60, 220],
  [128, 128, 128],
  [0, 0, 0],
];
/** So many of 255 levels a colour may be away. */
const AWAY = 4;

/** Each picture has a white block above that says which one it is, and a colour below. Runs in the
 * page. */
const makeAndPlay = async (_, { width, height, rate, pictures, colors }) => {
  const canvas = Object.assign(document.createElement("canvas"), { width, height });
  const pen = canvas.getContext("2d", { willReadFrequently: true });
  const block = width / pictures;
  const encoder = await window.lens.Encoder.open({ width, height, rate });
  for (let n = 0; n < pictures; n += 1) {
    pen.fillStyle = "black";
    pen.fillRect(0, 0, width, height / 2);
    pen.fillStyle = "white";
    pen.fillRect(n * block, 0, block, height / 2);
    pen.fillStyle = `rgb(${colors[n % colors.length].join()})`;
    pen.fillRect(0, height / 2, width, height / 2);
    await encoder.add(pen.getImageData(0, 0, width, height));
  }
  const file = await encoder.finish();
  encoder.close();

  const video = Object.assign(document.createElement("video"), { muted: true, preload: "auto" });
  const when = (kind) =>
    new Promise((resolve, reject) => {
      video.addEventListener(kind, resolve, { once: true });
      const fail = () => reject(new Error(`it cannot be played: ${video.error?.message}`));
      video.addEventListener("error", fail, { once: true });
    });
  const isRead = when("loadeddata");
  video.src = URL.createObjectURL(file);
  await isRead;
  const seen = [];
  for (let n = 0; n < pictures; n += 1) {
    const isThere = when("seeked");
    video.currentTime = (n + 0.5) / rate;
    await isThere;
    pen.drawImage(video, 0, 0);
    const at = (x, y) => [...pen.getImageData(x, y, 1, 1).data.subarray(0, 3)];
    const lights = Array.from({ length: pictures }, (_, i) => at((i + 0.5) * block, height / 4)[0]);
    seen.push({ picture: lights.indexOf(Math.max(...lights)), color: at(width / 2, 0.75 * height) });
  }
  return { size: [video.videoWidth, video.videoHeight], seconds: video.duration, seen };
};

export const VIDEOS = [
  {
    // Its encoder is another one, which says in its own way how to read the pictures. In Chromium the
    // checks of the interface make videos.
    name: "a video that the browser packs, and plays",
    isForSafari: true,
    isOnce: true,
    async run(visitor) {
      const made = await visitor.place.evaluate(makeAndPlay, { ...VIDEO, colors: COLORS });
      assert.deepEqual(made.size, [VIDEO.width, VIDEO.height]);
      assert.equal(Math.round(made.seconds * VIDEO.rate), VIDEO.pictures);
      for (const [n, { picture, color }] of made.seen.entries()) {
        assert.equal(picture, n, `in place ${n + 1} is picture ${picture + 1}`);
        const wanted = COLORS[n % COLORS.length];
        const away = Math.max(...color.map((value, i) => Math.abs(value - wanted[i])));
        assert.ok(away <= AWAY, `picture ${n + 1} has ${color}, and not ${wanted}`);
      }
    },
  },
];
