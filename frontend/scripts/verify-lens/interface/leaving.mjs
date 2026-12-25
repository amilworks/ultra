/** Going away, and coming back. */
import assert from "node:assert/strict";

import { WORKERS } from "../browsers.mjs";
import { until } from "./app.mjs";
import { CELLS, YEAST } from "./files.mjs";
import { open, type } from "./hands.mjs";
import { expectSight, stageOn } from "./screen.mjs";
import { firstSight, zoomed } from "./sight.mjs";

/** How often somebody goes around after the first time, which leaves things that are kept. */
const ROUNDS = 3;

export const LEAVING = [
  {
    name: "going from file to file, to Resources and back keeps what was set, and no more",
    isOnce: true,
    async run(visitor) {
      const { page, context } = visitor;
      const session = await context.newCDPSession(page);
      await session.send("Performance.enable");
      const count = async (name) => {
        await session.send("HeapProfiler.collectGarbage");
        const { metrics } = await session.send("Performance.getMetrics");
        return metrics.find((one) => one.name === name).value;
      };
      /** One engine serves all files. A second one would go by itself after a minute. */
      const expectOneEngine = async (canvases) => {
        assert.equal(page.workers().length, 1 + WORKERS, "there are more workers");
        assert.equal(await page.locator("canvas").count(), canvases, "there are more canvases");
      };
      let cells = await open(visitor, this.name, CELLS, YEAST);
      await type(visitor, "Slice", 3);
      await type(visitor, "Time", 2);
      await page.getByRole("checkbox", { name: "Nuclei" }).click();
      await page.getByRole("button", { name: "Zoom in" }).click();
      const stage = await stageOn(visitor);
      const [{ x, y, width, height }] = stage.tiles;
      cells = { ...cells, point: cells.point.with(2, 2), time: 1, shown: [1, 2] };
      cells = zoomed(cells, stage, 2, 1.25, [x + width / 2, y + height / 2]);
      // Files with their samples at the same places share where somebody is, and nothing else.
      const { point, time, scale, center } = cells;
      const yeast = { ...firstSight(YEAST), point, time, scale, center };
      const goAround = async () => {
        for (const sight of [yeast, cells]) {
          await page.getByRole("tab", { name: sight.file.name }).click();
          await expectSight(visitor, `${this.name}, ${sight.file.name}`, sight);
          await expectOneEngine(1);
        }
        await page.getByRole("button", { name: "Resources" }).first().click();
        await page.locator(".lens-shell").waitFor({ state: "detached" });
        await expectOneEngine(0);
        await page.goBack();
        await expectSight(visitor, `${this.name}, back`, cells);
        await expectOneEngine(1);
      };
      await goAround();
      const names = ["JSEventListeners", "Nodes"];
      const before = await Promise.all(names.map(count));
      for (let round = 0; round < ROUNDS; round += 1) await goAround();
      // Less than one listener and ten elements for each time.
      for (const [i, most] of [ROUNDS, 10 * ROUNDS].entries()) {
        const more = await until(
          visitor,
          async () => (await count(names[i])) - before[i],
          (more) => more < most,
        );
        assert.ok(more < most, `there are ${more} more ${names[i]} after ${ROUNDS} times`);
      }
    },
  },
];
