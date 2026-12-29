/** Something that never answers. These checks mostly wait. */
import assert from "node:assert/strict";

import { forget, renderer, workers } from "../browsers.mjs";
import { block } from "../harm.mjs";
import { CORNER, expectNoGap, expectPicture, fileOf, show } from "../pictures.mjs";
import { publish } from "../server.mjs";

export const HANGING = [
  {
    name: "a render worker that hangs",
    isLong: true,
    async run(visitor, scenes, scene) {
      await show(visitor, scene);
      await expectPicture(visitor, this.name, scene);
      await forget(visitor);
      await block(renderer(visitor));
      await expectNoGap(visitor, this.name, scene);
    },
  },
  {
    name: "data workers that hang",
    isLong: true,
    isOnce: true,
    async run(visitor, scenes, scene) {
      await show(visitor, scene);
      await expectPicture(visitor, this.name, scene);
      await Promise.all(workers(visitor, "data.worker").map(block));
      const range = await visitor.place.evaluate(async ({ engine }) => {
        const { range } = await engine.contrast(0);
        return range;
      });
      assert.ok(range.low < range.high);
      await show(visitor, scene);
      await expectPicture(visitor, this.name, scene);
    },
  },
  {
    name: "an answer that never comes",
    isLong: true,
    isOnce: true,
    async run(visitor, scenes, scene) {
      let isWell = false;
      const answer = async ({ path, give }) => {
        if (path === CORNER && !isWell) isWell = true;
        else await give();
      };
      await show(visitor, scene, publish({ ...fileOf(scene), answer }));
      await expectPicture(visitor, this.name, scene);
    },
  },
  {
    name: "a question whose answer never comes",
    isLong: true,
    isOnce: true,
    async run(visitor, scenes, scene) {
      const answer = async ({ path, give }) => {
        if (path !== CORNER) await give();
      };
      await show(visitor, scene, publish({ ...fileOf(scene), answer }));
      const reason = await visitor.place.evaluate(({ engine }) =>
        engine.probe(0, [1, 1, 1], 2, [0]).catch(({ failure }) => failure),
      );
      assert.equal(reason, "server");
    },
  },
];
