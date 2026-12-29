/** What fingers do on a phone. */
import assert from "node:assert/strict";

import { CELLS } from "./files.mjs";
import { inPixel, open } from "./hands.mjs";
import { expectSight, stageOn } from "./screen.mjs";
import { moved, placeUnder, zoomed } from "./sight.mjs";

/** Its pixels are those of the page: a browser that imitates denser ones stretches a picture whose
 * height is no whole number of pages' pixels. */
export const PHONE = { screen: [390, 844], isTouch: true };

/** Fingers that are put on the screen, moved and taken away. */
export const fingersOf = async ({ context, page }) => {
  const session = await context.newCDPSession(page);
  const touch = (type) => (...points) => {
    const touchPoints = points.map(([x, y], id) => ({ x, y, id }));
    return session.send("Input.dispatchTouchEvent", { type, touchPoints });
  };
  return { down: touch("touchStart"), move: touch("touchMove"), up: touch("touchEnd") };
};

export const TOUCH = [
  {
    name: "a finger goes through slices, two fingers zoom, and a tap sets the point",
    isOnce: true,
    ...PHONE,
    async run(visitor) {
      const { page } = visitor;
      let sight = await open(visitor, this.name, CELLS);
      const expect = (what) => expectSight(visitor, `${this.name}, ${what}`, sight);
      const fingers = await fingersOf(visitor);
      const stage = await stageOn(visitor);
      const [{ x, y, width, height }] = stage.tiles;
      const middle = inPixel([x + width / 2, y + height / 2]);
      const from = ([right, down]) => [middle[0] + right, middle[1] + down];

      await fingers.down(middle);
      for (const down of [-9, -17, -25]) await fingers.move(from([0, down]));
      await fingers.up();
      sight = { ...sight, point: sight.point.with(2, 8) };
      await expect("up");

      await fingers.down(from([-40, 0]), from([40, 0]));
      await fingers.move(from([-60, 0]), from([60, 0]));
      await fingers.move(from([-80, 0]), from([80, 0]));
      sight = zoomed(sight, stage, 2, 2, middle);
      await expect("two fingers apart");
      await fingers.move(from([-50, 20]), from([110, 20]));
      await fingers.up();
      sight = moved(sight, stage, 2, [30, 20]);
      await expect("two fingers along");

      const at = from([-33.5, 21.5]);
      await fingers.down(at);
      await fingers.up();
      sight = { ...sight, point: placeUnder(sight, stage, at), isPointSet: true };
      await expect("a tap");
      const view = () => [window.visualViewport.scale, window.scrollX, window.scrollY];
      assert.deepEqual(await page.evaluate(view), [1, 0, 0], "the page has moved");
    },
  },
];
