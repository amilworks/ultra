/** What happens to workers, to the GPU, to files and to pages. */
import assert from "node:assert/strict";
import { setTimeout as pause } from "node:timers/promises";

import { expectCount, faultsOf, forget, placeOn, renderer, workers } from "../browsers.mjs";
import { crash, endGpuProcess, shake } from "../harm.mjs";
import {
  documentOf,
  expectMoment,
  goTo,
  moment,
  MOMENTS,
  moments,
  pictureOf,
  plain,
} from "../made.mjs";
import {
  difference,
  expectNoGap,
  expectPicture,
  expectScreen,
  fileOf,
  pickScenes,
  show,
} from "../pictures.mjs";
import { publish } from "../server.mjs";

/** A page that Playwright does not know. Those that it knows are never in the background. */
const openUnknown = async (browser, url) => {
  const root = await browser.newBrowserCDPSession();
  const { browserContextId } = await root.send("Target.createBrowserContext");
  const open = (url) => root.send("Target.createTarget", { url, browserContextId });
  const page = await open(url);
  const { sessionId } = await root.send("Target.attachToTarget", { ...page, flatten: false });
  const answers = new Map();
  root.on("Target.receivedMessageFromTarget", ({ message }) => {
    const { id, result } = JSON.parse(message);
    answers.get(id)?.(result);
  });
  const evaluate = async (action, ...args) => {
    const id = answers.size + 1;
    const expression = `(${action})(...${JSON.stringify(args)})`;
    const params = { expression, awaitPromise: true, returnByValue: true };
    const message = JSON.stringify({ id, method: "Runtime.evaluate", params });
    const answer = new Promise((resolve) => answers.set(id, resolve));
    await root.send("Target.sendMessageToTarget", { sessionId, message });
    const { result, exceptionDetails } = await answer;
    assert.equal(exceptionDetails, undefined, JSON.stringify(exceptionDetails));
    return result.value;
  };
  while (!(await evaluate(() => "lens" in window))) await pause(50);
  return {
    evaluate,
    hide: async () => root.send("Target.activateTarget", await open("about:blank")),
    show: () => root.send("Target.activateTarget", page),
  };
};

export const ACCIDENTS = [
  {
    name: "a render worker that crashes",
    async run(visitor, scenes, scene) {
      await show(visitor, scene);
      await expectPicture(visitor, this.name, scene);
      const trap = (worker) =>
        worker.evaluate(() => {
          JSON.parse = () => {
            throw new WebAssembly.RuntimeError("made up");
          };
        });
      for (const end of [crash, trap]) {
        await forget(visitor);
        await end(renderer(visitor));
        const [answer] = await Promise.all([
          // Something to do, on which it stumbles, and somebody who waits for it.
          visitor.place.evaluate(({ engine }) => engine.capture().catch(({ message }) => message)),
          expectNoGap(visitor, this.name, scene),
        ]);
        assert.ok(answer, "neither a picture nor a reason");
        await expectScreen(visitor, `${this.name} screen`, scene);
      }
      assert.equal((await faultsOf(visitor)).length, 2);
    },
  },
  {
    name: "a data worker that crashes with requests under way",
    async run(visitor, scenes, scene) {
      const file = fileOf(scene);
      const { promise: gate, resolve: open } = Promise.withResolvers();
      const answer = ({ give }) => gate.then(give);
      await show(visitor, scene, publish({ ...file, answer }));
      await visitor.place.evaluate(
        (place, ms) =>
          place.until(({ loading, viewports: [view] }) => loading > 0 && !view.fitted, ms),
        visitor.patienceMs,
      );
      await visitor.place.evaluate((place) => {
        place.answers = Promise.all([
          place.engine.probe(0, [70, 60, 1], 2, [0]),
          place.engine.measure(0, { bins: 16 }),
          place.engine.contrast(0),
        ]);
      });
      const [worker] = workers(visitor, "data.worker");
      await Promise.all([worker.waitForEvent("close"), crash(worker)]);
      open();
      await expectPicture(visitor, this.name, scene);
      const [[value], { counts }, { range }] = await visitor.place.evaluate(
        (place) => place.answers,
      );
      const chunk = await file.chunk("0/c/0/0/0/0/1");
      assert.equal(value.code, String(chunk[64 * 64 + 60 * 64 + 6]));
      assert.ok(counts.some((count) => count > 0));
      assert.ok(range.low <= value.physical && value.physical <= range.high);
    },
  },
  {
    name: "a GPU process that dies while nothing moves",
    async run(visitor, scenes, scene) {
      await show(visitor, scene);
      await expectPicture(visitor, this.name, scene);
      await forget(visitor);
      await endGpuProcess(visitor);
      await expectPicture(visitor, this.name, scene);
      await expectScreen(visitor, `${this.name} screen`, scene);
    },
  },
  {
    name: "a GPU process that dies while the picture moves",
    async run(visitor, scenes, scene) {
      await show(visitor, scene);
      await expectPicture(visitor, this.name, scene);
      await forget(visitor);
      await Promise.all([shake(visitor, 180), endGpuProcess(visitor)]);
      await visitor.page.waitForFunction(({ faults }) => faults.length > 0, visitor.place);
      await visitor.place.evaluate((place, ms) => place.rest(ms), visitor.patienceMs);
      await show(visitor, scene);
      await expectPicture(visitor, this.name, scene);
      await expectScreen(visitor, `${this.name} screen`, scene);
    },
  },
  {
    name: "a picture that moves for seconds",
    async run(visitor, scenes, scene) {
      await show(visitor, scene);
      await expectPicture(visitor, this.name, scene);
      const worker = renderer(visitor);
      await worker.evaluate(() => {
        const { setTimeout, clearTimeout } = self;
        const timers = new Set();
        self.most = 0;
        self.setTimeout = (action, ms) => {
          const timer = setTimeout(() => {
            timers.delete(timer);
            action();
          }, ms);
          self.most = Math.max(self.most, timers.add(timer).size);
          return timer;
        };
        self.clearTimeout = (timer) => {
          timers.delete(timer);
          clearTimeout(timer);
        };
      });
      await shake(visitor, 120);
      const most = await worker.evaluate(() => self.most);
      // WebGPU says itself when it is finished, and WebGL2 has to be asked.
      const least = visitor.where.endsWith("webgl") ? 1 : 0;
      assert.ok(least <= most && most <= 5, `${most} timers at the same time`);
      await expectPicture(visitor, this.name, scene);
    },
  },
  {
    name: "memory that runs out",
    async run(visitor) {
      // As browsers tell it: WebGPU with an event, and WebGL2 only if somebody asks.
      await renderer(visitor).evaluate(() => {
        const { createTexture } = GPUDevice.prototype;
        GPUDevice.prototype.createTexture = function (description) {
          if (description.dimension === "3d") {
            const error = new GPUOutOfMemoryError("made up");
            this.dispatchEvent(new GPUUncapturedErrorEvent("uncapturederror", { error }));
          }
          return createTexture.call(this, description);
        };
        const { getError } = WebGL2RenderingContext.prototype;
        let isShort = false;
        WebGL2RenderingContext.prototype.texStorage3D = () => {
          isShort = true;
        };
        WebGL2RenderingContext.prototype.getError = function () {
          return isShort ? this.OUT_OF_MEMORY : getError.call(this);
        };
      });
      await show(visitor, moment([3, 4]), publish(moments()));
      await expectMoment(visitor, this.name, [3, 4]);
      assert.match((await faultsOf(visitor)).join(), /\(memory\)/, "nobody has noticed");
    },
  },
  {
    name: "a view that is sent while the file opens",
    async run(visitor) {
      await visitor.place.evaluate(
        async (place, [address, scene]) => {
          const opening = place.engine.open(await window.lens.loadDocument(address));
          place.show(scene);
          await opening;
        },
        [publish(moments()), moment([3, 4])],
      );
      await expectMoment(visitor, this.name, [3, 4]);
    },
  },
  {
    name: "a file that is closed",
    async run(visitor) {
      const scene = moment([3, 4]);
      await show(visitor, scene, publish(moments()));
      await expectMoment(visitor, this.name, [3, 4]);
      await visitor.place.evaluate(({ engine }) => engine.close());
      // Until the next one arrives, nobody may take this picture for one of it.
      await expectScreen(visitor, this.name, scene, plain([0, 0, 128, 255]));
    },
  },
  {
    name: "a camera that is placed before the renderer has started",
    async run({ page, ...visitor }, scenes, scene) {
      const { promise: gate, resolve: open } = Promise.withResolvers();
      await page.route("**/render_*.wasm", (route) => gate.then(() => route.continue()));
      await page.reload();
      const place = await page.evaluateHandle(() => new window.lens.Place());
      await show({ place }, scene);
      open();
      await expectPicture({ ...visitor, page, place }, this.name, scene);
    },
  },
  {
    name: "two engines on one page",
    async run(visitor, scenes, scene) {
      const other = { ...visitor, place: await placeOn(visitor, 200) };
      await Promise.all([
        show(visitor, scene),
        show(other, moment([3, 4]), publish(moments())),
      ]);
      await expectPicture(visitor, this.name, scene);
      await expectMoment(other, this.name, [3, 4]);
      await visitor.place.evaluate((place) => place.dispose());
      await goTo(other, [5, 6]);
      await expectMoment(other, this.name, [5, 6]);
    },
  },
  {
    name: "30 engines, one after the other",
    async run(visitor, scenes, scene) {
      await visitor.place.evaluate((place) => place.dispose());
      await visitor.page.evaluate(
        async ([address, scene, ms]) => {
          for (let i = 0; i < 30; i += 1) {
            const place = new window.lens.Place();
            const opening = place.open(address);
            // Every second one goes before it has begun.
            if (i % 2) {
              await opening;
              place.show(scene);
              await place.rest(ms);
            } else {
              opening.catch(() => undefined);
            }
            place.dispose();
          }
        },
        [publish(fileOf(scene)), scene, visitor.patienceMs],
      );
      const last = { ...visitor, place: await placeOn(visitor) };
      await show(last, scene);
      await expectPicture(last, this.name, scene);
    },
  },
  {
    name: "30 files, one after the other",
    async run(visitor, scenes, scene) {
      await renderer(visitor).evaluate(() => {
        self.living = new Set();
        const wrap = (owner, name, change) => {
          const original = owner.prototype[name];
          owner.prototype[name] = function (...args) {
            const result = original.apply(this, args);
            change(result ?? args[0] ?? this);
            return result;
          };
        };
        const born = (texture) => self.living.add(texture);
        const dead = (texture) => self.living.delete(texture);
        wrap(GPUDevice, "createTexture", born);
        wrap(GPUTexture, "destroy", dead);
        wrap(WebGL2RenderingContext, "createTexture", born);
        wrap(WebGL2RenderingContext, "deleteTexture", dead);
      });
      const others = scenes.filter(({ name }) => name.startsWith("slice-"));
      const living = [];
      for (let i = 0; i < 30; i += 1) {
        const other = others[i % others.length];
        await show(visitor, other);
        // Four of five are closed while they load.
        if (i % 5) continue;
        await expectPicture(visitor, `${this.name} ${other.name}`, other);
        assert.deepEqual(await faultsOf(visitor), []);
        living.push(await renderer(visitor).evaluate(() => self.living.size));
      }
      await show(visitor, scene);
      await expectPicture(visitor, this.name, scene);
      const [first, last] = [living[0], living[living.length - 1]];
      const isWell = first > 0 && last <= 2 * first;
      assert.ok(isWell, `the memory of closed files stays: ${living} textures`);
    },
  },
  {
    // While the browser compiles a program on the spot, the whole page stands still. WebGL2 has
    // no other way.
    name: "programs that the browser has not compiled yet",
    graphics: "webgpu",
    prelude: () => {
      self.compiled = [];
      self.compiling = 0;
      const modules = new Map();
      const numberOf = (module) => {
        if (!modules.has(module)) modules.set(module, modules.size);
        return modules.get(module);
      };
      for (const name of ["createRenderPipeline", "createRenderPipelineAsync"]) {
        const original = GPUDevice.prototype[name];
        GPUDevice.prototype[name] = function (description) {
          const { label, fragment } = description;
          const program = `${label} ${numberOf(fragment.module)} ${fragment.targets[0].format}`;
          self.compiled.push({ label, program, isOnTheSpot: !name.endsWith("Async") });
          const result = original.call(this, description);
          self.compiling += 1;
          const end = () => (self.compiling -= 1);
          Promise.resolve(result).then(end, end);
          return result;
        };
      }
    },
    async run(visitor, scenes, scene) {
      const draw = async (each) => {
        await show(visitor, each);
        await expectPicture(visitor, `${this.name} ${each.name}`, each);
      };
      const count = () => renderer(visitor).evaluate(() => self.compiled.length);
      const countAtRest = async () => {
        await renderer(visitor).evaluate(async () => {
          for (let since = performance.now(); performance.now() < since + 5000; ) {
            if (self.compiling > 0) since = performance.now();
            await new Promise((done) => setTimeout(done, 20));
          }
        });
        return count();
      };
      // Two projections of the same volume.
      const [matter, mean] = pickScenes(scenes, ["composite-tilted", "mean-from-inside"]);
      await draw(scene);
      await draw(matter);
      // Somebody who looks at a volume may choose another projection next, so the programs of all
      // follow after three seconds at rest, one by one. A processor that also does the work of the
      // GPU has enough to do.
      const needed = await count();
      const atRest = await countAtRest();
      const hasCard = visitor.where.startsWith("hardware");
      assert.equal(atRest > needed, hasCard, `${atRest - needed} programs were compiled at rest`);
      await draw(mean);
      if (hasCard) assert.equal(await count(), atRest, "another projection had to wait");
      await draw(scene);
      const compiled = await renderer(visitor).evaluate(() => self.compiled);
      const onTheSpot = compiled.filter((one) => one.isOnTheSpot).map(({ label }) => label);
      // These put the finished picture on the canvas, and are tiny.
      const tiny = new Set(["picture_pixel", "line_pixel"]);
      assert.deepEqual(new Set(onTheSpot), tiny, "programs that were compiled on the spot");
      // At least one for the slice and for each volume.
      const others = compiled.length - onTheSpot.length;
      assert.ok(others >= 3, `only ${others} programs were compiled in the background`);
      const programs = compiled.map(({ program }) => program);
      const again = programs.filter((program, i) => programs.indexOf(program) !== i);
      assert.deepEqual(again, [], "programs that were compiled again");
      if (!hasCard) return;
      // One of them may be the reason why a renderer stops. The next one compiles what it needs.
      await draw(matter);
      const worker = renderer(visitor);
      await Promise.all([worker.waitForEvent("close"), crash(worker)]);
      await expectPicture(visitor, `${this.name} after a crash`, matter);
      const left = await count();
      assert.equal((await countAtRest()) - left, 0, "programs were compiled at rest after a crash");
    },
  },
  {
    name: "sizes of nothing, of one pixel, very wide, and another one in every frame",
    async run(visitor, scenes, scene) {
      await show(visitor, scene);
      await expectPicture(visitor, this.name, scene);
      await visitor.place.evaluate(async (place, stage) => {
        const resize = ([width, height]) => {
          const viewports = [{ ...stage.viewports[0], width, height }];
          place.setStage({ ...stage, size: [width, height], viewports });
        };
        for (const size of [[0, 0], [1, 1], [50_000, 2], [0, 40], [300, 1]]) {
          resize(size);
          // An answer means that the size was dealt with. Of nothing there is no picture.
          await place.engine.capture().catch(() => undefined);
        }
        for (let i = 0; i < 90; i += 1) {
          resize([20 + 7 * (i % 23), 20 + 5 * (i % 17)]);
          await new Promise(requestAnimationFrame);
        }
        place.setStage(stage);
        await place.engine.capture();
      }, scene.stage);
      await expectPicture(visitor, this.name, scene);
      await expectScreen(visitor, `${this.name} screen`, scene);
      assert.deepEqual(await faultsOf(visitor), []);
    },
  },
  {
    name: "a page in the background",
    async run(visitor) {
      const page = await openUnknown(visitor.browser, visitor.page.url());
      await page.evaluate(
        async (address, scene, ms) => {
          window.place = new window.lens.Place();
          await window.place.open(address);
          window.place.show(scene);
          await window.place.rest(ms);
        },
        publish(moments()),
        moment([3, 4]),
        visitor.patienceMs,
      );
      await page.hide();
      assert.equal(await page.evaluate(() => document.visibilityState), "hidden");
      const expectAt = (at, pixels, message) => {
        const { isRight } = difference(pictureOf(at), pixels, moment(at).tolerance);
        assert.ok(isRight, message);
      };
      const waited = await page.evaluate(async ({ view }) => {
        window.place.engine.setView(view);
        return [...(await window.place.engine.capture()).pixels];
      }, moment([4, 5]));
      expectAt([4, 5], waited, "a picture that somebody waits for is another one");
      await page.evaluate(({ view }) => window.place.engine.setView(view), moment([5, 6]));
      await pause(2000);
      await page.show();
      const pixels = await page.evaluate(async (ms) => {
        const { place } = window;
        await place.until(({ shown }) => shown.time === 5, ms);
        await place.rest(ms);
        return [...(await place.engine.capture()).pixels];
      }, visitor.patienceMs);
      expectAt([5, 6], pixels, "the picture is not the last one that was asked for");
    },
  },
  {
    // The memory of a data worker never shrinks, so there are others for the small one.
    name: "a small file after a large one",
    isOnce: true,
    async run(visitor) {
      // Each of the two data workers gets a chunk of 32 MiB. Only a corner of it is drawn.
      const size = [4096, 4096, 1];
      const document = documentOf({ size, chunk: size, type: "uint16", channels: 2 });
      const chunk = Buffer.from(new Uint16Array(4096 * 4096).map((_, i) => i % 256).buffer);
      const large = { document: async () => document, chunk: async () => chunk };
      const camera = { kind: "plane", normal: "z", center: [24, 24, 0], scale: 1 };
      const openLarge = async (leave) => {
        const first = workers(visitor, "data.worker");
        const left = () =>
          workers(visitor, "data.worker").filter((worker) => first.includes(worker)).length;
        await show(visitor, { ...moment([0, 0]), camera }, publish(large));
        await visitor.place.evaluate((place, ms) => place.rest(ms), visitor.patienceMs);
        assert.equal(left(), 2, "somebody was replaced who has something of the open file");
        await leave();
        await expectCount(visitor, "data workers of the large file", 0, left);
      };
      await openLarge(() => visitor.place.evaluate(({ engine }) => engine.close()));
      // The browser keeps nothing of what this server says. So what a data worker has of the small
      // file, whose chunks hold all slices, has to last for the next slice.
      const asked = [];
      const answer = ({ path, give }) => {
        asked.push(path);
        return give();
      };
      await show(visitor, moment([3, 1]), publish(moments(answer, MOMENTS)));
      await expectMoment(visitor, this.name, [3, 1]);
      await goTo(visitor, [3, 30]);
      await expectMoment(visitor, this.name, [3, 30]);
      assert.equal(new Set(asked).size, asked.length, "a chunk was loaded again");
      // The next file may also be there at once.
      await openLarge(() => show(visitor, moment([3, 4]), publish(moments())));
      await expectMoment(visitor, this.name, [3, 4]);
      await goTo(visitor, [20, 30]);
      await expectMoment(visitor, this.name, [20, 30]);
      assert.deepEqual(await faultsOf(visitor), []);
    },
  },
];
