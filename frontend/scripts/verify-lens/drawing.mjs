/** Draws the scenes of the test kit in several browsers at the same time. */
import { gpuOf, leave, visit } from "./browsers.mjs";
import { check, patienceOf } from "./checks.mjs";
import { drawScene } from "./pictures.mjs";

/** Draws scenes until none is left. */
const drawer = (where, scenes, left, first) => async () => {
  let visitor = null;
  // Neighbours often need the same programs, so everyone begins with another part of the list.
  const next = () => [...scenes.slice(first), ...scenes].find((scene) => left.has(scene));
  for (let scene = next(); scene; scene = next()) {
    left.delete(scene);
    const isRight = await check("pictures", scene.name, where, async () => {
      visitor ??= await visit(where);
      await drawScene({ ...visitor, patienceMs: patienceOf(scene.name, where) }, scene);
    });
    // After trouble the next scene gets a new browser.
    if (!isRight && visitor) {
      await leave(visitor);
      visitor = null;
    }
  }
  if (visitor) await leave(visitor);
};

export const drawAll = (where, scenes) => {
  const left = new Set(scenes);
  const { drawers } = gpuOf(where);
  return Array.from({ length: drawers }, (_, i) =>
    drawer(where, scenes, left, Math.floor((i * scenes.length) / drawers)),
  );
};
