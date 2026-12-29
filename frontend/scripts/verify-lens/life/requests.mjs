/** What happens to requests: servers that refuse, networks that go away. */
import assert from "node:assert/strict";
import { setTimeout as pause } from "node:timers/promises";

import { expectCount } from "../browsers.mjs";
import {
  codeOf,
  expectMoment,
  goTo,
  moment,
  MOMENTS,
  moments,
  pictureOf,
  plain,
} from "../made.mjs";
import {
  compare,
  CORNER,
  difference,
  expectedOf,
  expectPicture,
  fileOf,
  pickScenes,
  show,
} from "../pictures.mjs";
import { publish } from "../server.mjs";

export const REQUESTS = [
  {
    name: "time and slices faster than the server",
    async run(visitor) {
      let count = 0;
      const answer = async ({ give }) => {
        count += 1;
        await pause((count * 73) % 60);
        await give();
      };
      await show(visitor, moment([0, 0]), publish(moments(answer)));
      await expectMoment(visitor, this.name, [0, 0]);
      const steps = (length, refreshes, at) =>
        Array.from({ length }, (_, i) => ({ at: at(i), view: moment(at(i)).view, refreshes }));
      const { seen, last } = await visitor.place.evaluate(
        async (place, [steps, ms]) => {
          const refresh = () => new Promise(requestAnimationFrame);
          const seen = [];
          const asked = [[0, 0]];
          let isOver = false;
          const watch = async () => {
            while (!isOver) {
              const { reports } = place;
              const [from, since] = [reports.length - 1, asked.length - 1];
              const { pixels, isUnfinished } = await place.engine.capture({ withinMs: 0 });
              // On the way here it may have become true, or have been true until now.
              const said = reports.slice(from).map(({ shown }) => [shown.time, shown.slices[2]]);
              const finished = isUnfinished ? null : asked.slice(since);
              // Without the pattern in the last bits.
              const colours = new Set(new Uint32Array(pixels.buffer).map((c) => c & 0xfefefe));
              seen.push({ said, finished, colours: [...colours] });
              await refresh();
            }
          };
          const watching = watch();
          do {
            for (const { at, view, refreshes } of steps) {
              asked.push(at);
              place.engine.setView(view);
              for (let i = 0; i < refreshes; i += 1) await refresh();
            }
            // Fewer different pictures prove nothing.
          } while (new Set(seen.map(({ colours }) => colours[0])).size < 6);
          isOver = true;
          await watching;
          // Somebody who saves a picture does not wait for a report.
          const last = await place.engine.capture({ withinMs: ms });
          return { seen, last: [...last.pixels] };
        },
        [
          [
            ...steps(60, 1, (i) => [i % MOMENTS, 5]),
            ...steps(40, 4, (i) => [20, (3 * i) % MOMENTS]),
            ...steps(40, 3, (i) => [(7 * i) % MOMENTS, (11 * i) % MOMENTS]),
            ...steps(1, 1, () => [17, 23]),
          ],
          visitor.patienceMs,
        ],
      );
      const { isRight } = difference(pictureOf([17, 23]), last, moment([17, 23]).tolerance);
      assert.ok(isRight, "a picture was saved before it was finished");
      const lies = seen.filter(({ said, finished, colours: [colour, ...more] }) => {
        const isOneOf = (moments) =>
          moments.some(([time, slice]) => colour === (codeOf(time) | (codeOf(slice) << 8)));
        const isEmpty = colour >> 16 > 0;
        const isRight = finished ? isOneOf(finished) : isEmpty || isOneOf(said);
        return more.length > 0 || !isRight;
      });
      assert.deepEqual(lies, []);
      const { shown } = await expectMoment(visitor, this.name, [17, 23]);
      assert.deepEqual([shown.time, shown.slices[2]], [17, 23]);
    },
  },
  {
    name: "chunks that nobody waits for any more",
    isOnce: true,
    async run(visitor) {
      // A browser has no more connections to a server.
      const all = 6;
      let [asked, ended] = [0, 0];
      const answer = async ({ response, give }) => {
        if (asked === all) {
          await give();
          return;
        }
        asked += 1;
        response.on("close", () => {
          ended += 1;
        });
      };
      await show(visitor, moment([3, 4]), publish(moments(answer)));
      await expectCount(visitor, "requests", all, () => asked);
      const from = performance.now();
      // So far away that nothing on the way there is of use.
      await goTo(visitor, [20, 30]);
      await expectCount(visitor, "requests that were ended", all, () => ended);
      // After 30 seconds without an answer they end by themselves.
      assert.ok(performance.now() - from < 20_000, "they were in the way of the others");
      await expectMoment(visitor, this.name, [20, 30]);
    },
  },
  {
    name: "a network that goes away and comes back",
    isOnce: true,
    async run(visitor) {
      await show(visitor, moment([3, 4]), publish(moments()));
      await expectMoment(visitor, this.name, [3, 4]);
      await visitor.context.setOffline(true);
      await goTo(visitor, [5, 6]);
      await visitor.place.evaluate(
        (place, ms) => place.until(({ problem }) => problem === "offline", ms),
        visitor.patienceMs,
      );
      await visitor.context.setOffline(false);
      await expectMoment(visitor, this.name, [5, 6]);
    },
  },
  {
    name: "a server that starts again behind a proxy",
    isOnce: true,
    async run(visitor) {
      let isAway = false;
      const answer = async ({ response, give }) => {
        if (isAway) response.writeHead(502, { "Content-Type": "text/html" }).end("no server");
        else await give();
      };
      await show(visitor, moment([3, 4]), publish(moments(answer)));
      await expectMoment(visitor, this.name, [3, 4]);
      isAway = true;
      await goTo(visitor, [20, 30]);
      await visitor.place.evaluate(
        (place, ms) => place.until(({ problem }) => problem === "offline", ms),
        visitor.patienceMs,
      );
      isAway = false;
      // Nobody presses anything.
      await expectMoment(visitor, this.name, [20, 30]);
    },
  },
  {
    name: "a lost channel on the way through time",
    isOnce: true,
    async run(visitor) {
      const answer = async ({ path, response, give }) => {
        const [, , , channel] = path.split("/");
        if (channel === "1") response.writeHead(500).end();
        else await give();
      };
      await show(visitor, moment([0, 5]), publish(moments(answer)));
      let before = null;
      for (const time of [0, 20, 7, 33]) {
        const title = `${this.name} ${time}`;
        await goTo(visitor, [time, 5]);
        const { pixels, seen, green } = await visitor.place.evaluate(
          async (place, [time, red, ms]) => {
            const isThere = ({ shown, viewports: [{ channels }] }) =>
              shown.time === time && channels[0].covered;
            await place.until(isThere, ms);
            // Drawing takes a while without a graphics card, above all the first time.
            const end = performance.now() + ms;
            const seen = [];
            for (;;) {
              const { pixels } = await place.engine.capture({ withinMs: 0 });
              seen.push(pixels.slice(0, 3).join(" "));
              if (pixels[0] === red || performance.now() > end) {
                const [{ viewports }] = place.reports.slice(-1);
                return { pixels, seen, green: viewports[0].channels[1] };
              }
            }
          },
          [time, codeOf(time), visitor.patienceMs],
        );
        const red = plain([codeOf(time), 0, 0, 255]);
        await compare(visitor, title, moment([time, 5]), pixels, red);
        if (before !== null) {
          const right = [before, time].map((time) => `${codeOf(time)} 0 0`);
          assert.deepEqual(new Set([...right, ...seen]), new Set(right), title);
          assert.ok(green.pending > 0, `${title}: only once the green one was given up`);
        }
        before = time;
      }
    },
  },
  {
    name: "a server that refuses",
    isOnce: true,
    async run(visitor, scenes, scene) {
      // The browser keeps these like any answer of the real server, whatever is in them.
      const kept = { "Cache-Control": "max-age=604800, immutable" };
      const page = { ...kept, "Content-Type": "text/html" };
      const json = { "Content-Type": "application/json" };
      const refusals = [
        { status: 401, problem: "signed-out" },
        { status: 403, problem: "not-allowed" },
        { status: 404, headers: json, problem: "not-allowed" },
        { status: 404, headers: { ...json, "X-Ultra-Lens": "superseded" }, problem: "changed" },
        { status: 404, problem: "changed" },
        { status: 500, problem: "server" },
        { status: 200, headers: page, body: "somebody else’s page", problem: "server" },
        { status: 200, headers: kept, body: "too short", problem: "damaged" },
      ];
      // Never black, which would look like data.
      const pending = [60, 20, 60, 255];
      const nothing = (await expectedOf(scene)).map((_, i) => pending[i % 4]);
      for (const { status, headers, body, problem } of refusals) {
        const title = `${this.name} ${status} ${problem}`;
        let isWell = false;
        const answer = async ({ path, response, give }) => {
          if (path === CORNER && !isWell) response.writeHead(status, headers).end(body);
          else await give();
        };
        await show(visitor, scene, publish({ ...fileOf(scene), answer }));
        const { report, pixels } = await visitor.place.evaluate(async (place, ms) => {
          const report = await place.until(
            ({ viewports: [{ state, exact }] }) => state === "incomplete" && exact,
            ms,
          );
          return { report, pixels: (await place.engine.capture()).pixels };
        }, visitor.patienceMs);
        assert.equal(report.problem, problem, title);
        await compare(visitor, title, scene, pixels, nothing);
        isWell = true;
        await visitor.place.evaluate((place) => place.engine.retry());
        await expectPicture(visitor, title, scene);
      }
    },
  },
  {
    name: "a chunk that the store does not have",
    isOnce: true,
    async run(visitor, scenes, scene) {
      const file = fileOf(scene);
      const chunk = async (path) => (path === CORNER ? null : file.chunk(path));
      await show(visitor, scene, publish({ ...file, chunk }));
      // It consists of the fill value, 0. A sample reaches as far as half the way to the next.
      const { center, scale } = scene.camera;
      const [width, height] = scene.stage.size;
      const isInCorner = (pixel) => {
        const x = center[0] + ((pixel % width) + 0.5 - width / 2) * scale;
        const y = center[1] + (Math.floor(pixel / width) + 0.5 - height / 2) * scale;
        return Math.max(x, y) < 63.5;
      };
      const expected = (await expectedOf(scene)).map((value, i) =>
        i % 4 < 3 && isInCorner(Math.floor(i / 4)) ? 0 : value,
      );
      await expectPicture(visitor, this.name, scene, expected);
    },
  },
  {
    name: "a slice with chunks of its own",
    isOnce: true,
    async run(visitor, scenes) {
      const [scene] = pickScenes(scenes, ["flat-chunks-along-x"]);
      const arrays = new Set();
      const answer = async ({ path, give }) => {
        arrays.add(path.split("/c/")[0]);
        await give();
      };
      await show(visitor, scene, publish({ ...fileOf(scene), answer }));
      await expectPicture(visitor, this.name, scene);
      // Otherwise it would need every image of the stack.
      assert.deepEqual([...arrays], ["across/x"]);
    },
  },
  {
    name: "a server that has no time",
    isOnce: true,
    async run(visitor, scenes, scene) {
      for (const status of [429, 503]) {
        const asked = [];
        const answer = async ({ path, response, give }) => {
          if (path === CORNER) asked.push(performance.now());
          if (path !== CORNER || asked.length > 1) await give();
          // Without this it would wait for one second.
          else response.writeHead(status, { "Retry-After": 2 }).end();
        };
        await show(visitor, scene, publish({ ...fileOf(scene), answer }));
        await expectPicture(visitor, `${this.name} ${status}`, scene);
        assert.equal(asked.length, 2);
        assert.ok(asked[1] - asked[0] > 1900, "it did not wait");
      }
    },
  },
  {
    name: "an answer that breaks off",
    isOnce: true,
    async run(visitor, scenes, scene) {
      let isWell = false;
      const answer = async ({ path, response, give }) => {
        if (path !== CORNER || isWell) {
          await give();
          return;
        }
        isWell = true;
        response.writeHead(200, { "Content-Length": 3 * 64 * 64 });
        response.write(Buffer.alloc(5000), () => response.destroy());
      };
      await show(visitor, scene, publish({ ...fileOf(scene), answer }));
      await expectPicture(visitor, this.name, scene);
    },
  },
  {
    name: "an engine whose own files are gone",
    isOnce: true,
    async run({ context, page }) {
      // As on a page that is older than the last deployment.
      const reasonWithout = async (files) => {
        const other = await context.newPage();
        await other.route(`**/assets/${files}`, (route) => route.fulfill({ status: 404 }));
        await other.goto(page.url());
        const place = await other.evaluateHandle(() => new window.lens.Place());
        await other.waitForFunction(({ stopped }) => stopped.length > 0, place);
        return place.evaluate(({ stopped }) => stopped[0].reason);
      };
      const kinds = ["*.wasm", "render.worker*.js", "data.worker*.js", "render_web*.js"];
      const reasons = await Promise.all(kinds.map(reasonWithout));
      const isRight = reasons.every((reason) => reason === "download");
      assert.ok(isRight, `the reasons are ${reasons.join(", ")}`);
    },
  },
];
