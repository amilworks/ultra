/** Runs checks, keeps what came of them, and says it. */
import assert from "node:assert/strict";
import { setTimeout as pause } from "node:timers/promises";

import {
  expectCount,
  expectOneCanvas,
  gpuOf,
  graphicsIn,
  isSafari,
  leave,
  SHORT_MS,
  visit,
  WORKERS,
} from "./browsers.mjs";
import { knownAt } from "./known.mjs";
import { newLog } from "./places.mjs";

export const results = [];

/** Runs a check, says what is wrong, and keeps the result. Returns whether everything was right.
 * `log` is that of its browser. */
export const check = async ({ row, name, where, log }, action) => {
  // A page that hangs must not stop everything.
  const limitMs = 2 * gpuOf(where).patienceMs;
  const stopped = new AbortController();
  const limit = pause(limitMs, null, { signal: stopped.signal }).then(() =>
    assert.fail(`it hangs: no result after ${limitMs} ms`),
  );
  const error = await Promise.race([action(), limit]).then(
    () => null,
    (error) => error,
  );
  stopped.abort();
  const known = knownAt(name, where);
  const isKnown = Boolean(known && error?.message.includes(known.says));
  results.push({ row, name, where, error, isKnown });
  if (error && !isKnown) {
    // Without the places in the page, which Playwright adds.
    const words = [error.message.replaceAll(/\n +at .*/g, ""), ...(await graphicsIn(log)).slice(-20)];
    console.log(`FAILED ${name}, ${where}\n  ${words.join("\n  ")}\n`);
  }
  return !error;
};

/** So long something that has to come may take. What never comes is not given much time. */
export const patienceOf = (name, where) =>
  knownAt(name, where)?.isLate ? SHORT_MS : gpuOf(where).patienceMs;

/** The engine alone on a page, and what has to be true after everything that can happen to it. */
const ENGINE_ALONE = {
  visit,
  async expectOrder(visitor) {
    // Nobody can look into its workers.
    if (isSafari(visitor.where)) return;
    await expectCount(visitor, "workers", 1 + WORKERS, () => visitor.page.workers().length);
    await expectOneCanvas(visitor);
    assert.deepEqual(visitor.errors, []);
  },
};

/** Runs a check in a browser of its own. */
export const visitFor = (one, where, ...given) => () => {
  const log = newLog();
  return check({ row: one.name, name: one.name, where, log }, async () => {
    const { visit, expectOrder } = one.on ?? ENGINE_ALONE;
    const visitor = await visit(where, { ...one, log });
    visitor.patienceMs = patienceOf(one.name, where);
    try {
      await one.run(visitor, ...given);
      await expectOrder(visitor, one);
    } finally {
      await leave(visitor);
    }
  });
};

export const atMost = (count, tasks) => {
  const left = [...tasks];
  const work = async () => {
    for (let task = left.shift(); task; task = left.shift()) await task();
  };
  return Promise.all(Array.from({ length: count }, work));
};

/** One line for each of these names, if there is a result. */
export const printTable = (names, wheres) => {
  const rows = names.filter((name) => results.some(({ row }) => row === name));
  const cellOf = (row, where) => {
    const all = results.filter((one) => one.row === row && one.where === where);
    const known = all.filter(({ isKnown }) => isKnown).length;
    const failed = all.filter(({ error }) => error).length - known;
    const counts = [
      [all.length - known - failed, "ok"],
      [known, "known"],
      [failed, "FAILED"],
    ].filter(([count]) => count > 0);
    return counts.map(([n, word]) => (all.length > 1 ? `${n} ${word}` : word)).join(", ");
  };
  const lines = [
    ...[0, 1].map((i) => ["", ...wheres.map((where) => where.split(" ")[i])]),
    ...rows.map((row) => [row, ...wheres.map((where) => cellOf(row, where))]),
  ];
  const widths = lines[0].map((_, i) => Math.max(...lines.map((line) => line[i].length)) + 2);
  for (const line of lines) console.log(line.map((cell, i) => cell.padEnd(widths[i])).join(""));
};

export const printKnown = () => {
  for (const { name, where, error, isKnown } of results) {
    const known = knownAt(name, where);
    if (isKnown) console.log(`known: ${name}, ${where}\n  ${known.why}`);
    else if (known && !error) console.log(`right this time, but in KNOWN: ${name}, ${where}`);
  }
};
