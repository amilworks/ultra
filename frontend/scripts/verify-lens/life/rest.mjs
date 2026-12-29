/** Somebody looks at a picture for a while, and then goes on. */
import assert from "node:assert/strict";

import { expectMoment, moment, moments } from "../made.mjs";
import { show } from "../pictures.mjs";
import { publish } from "../server.mjs";

/** One file in six was late once, so this many show it nearly always. */
const FILES = 15;
/** Long enough for the workers to fall asleep. */
const REST_MS = 1500;
/** The next picture and those beside it take 0.2 s. A message that is heard late takes 1 s more. */
const LATE_MS = 900;

export const REST = [
  {
    // There a worker may hear another one a second late: `hear` in `engine/scope.ts`.
    name: "a step after a rest",
    isForSafari: true,
    isOnce: true,
    isAlone: true,
    async run(visitor) {
      await show(visitor, moment([0, 0]), publish(moments()));
      await expectMoment(visitor, this.name, [0, 0]);
      const waits = await visitor.place.evaluate(
        async (place, [addresses, first, next, restMs]) => {
          const waits = [];
          for (const address of addresses) {
            // A file that was just opened leaves something to clean up. That is when it happens.
            await place.open(address);
            place.show(first);
            await place.rest();
            await new Promise((done) => setTimeout(done, restMs));
            const since = performance.now();
            place.reports = [];
            place.engine.setView(next.view);
            const { at } = await place.rest();
            waits.push(Math.round(at - since));
          }
          return waits;
        },
        [
          Array.from({ length: FILES }, () => publish(moments())),
          moment([1, 1]),
          moment([2, 3]),
          REST_MS,
        ],
      );
      assert.ok(Math.max(...waits) < LATE_MS, `the next pictures took ${waits.join(", ")} ms`);
    },
  },
];
