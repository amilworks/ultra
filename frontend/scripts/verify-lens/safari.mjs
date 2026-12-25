/** Safari's engine, which Playwright does not drive. `safari.swift` puts a page into a window of
 * the WebKit that belongs to this Mac, and this is what drawing a scene needs of such a page. */
import { spawn } from "node:child_process";
import { createInterface } from "node:readline";

import { SAFARI } from "./places.mjs";

/** What the page has found, as a text. Pixels would be a very long list of numbers. */
const AS_TEXT = `JSON.stringify(found, (_, value) =>
  value instanceof Uint8Array ? { base64: value.toBase64() } : value)`;
const fromText = (text) =>
  JSON.parse(text, (_, value) => (value?.base64 ? Buffer.from(value.base64, "base64") : value));

/** Opens the page with the engine alone. */
export const openSafari = async (address, size) => {
  const child = spawn(SAFARI, [address, ...size], { stdio: ["pipe", "pipe", "inherit"] });
  const complaints = [];
  const open = new Map();
  const answerTo = (id) =>
    new Promise((resolve, reject) => {
      open.set(id, { resolve, reject });
    });
  createInterface({ input: child.stdout }).on("line", (line) => {
    const { id, text, error, complaint } = JSON.parse(line);
    if (complaint) complaints.push(complaint);
    else if (error) open.get(id).reject(new Error(error));
    else open.get(id).resolve(text ? fromText(text) : undefined);
  });
  child.on("exit", () => open.forEach(({ reject }) => reject(new Error("the window is gone"))));

  let asked = 0;
  /** Calls a function in the page, with what these expressions are there. */
  const call = (action, ...given) => {
    asked += 1;
    const script = `const found = await (${action})(${given.join(", ")}); return ${AS_TEXT};`;
    child.stdin.write(`${JSON.stringify({ id: asked, script })}\n`);
    return answerTo(asked);
  };
  /** Something in the page. Functions get it as their first argument. */
  const handle = (name) => ({
    evaluate: (action, argument) => call(action, name, JSON.stringify(argument)),
  });
  await answerTo(0);
  // For Safari a page can be loaded before its module has run.
  await call("async () => { while (!self.lens) await new Promise(requestAnimationFrame); }");
  return {
    complaints,
    async evaluateHandle(action, argument) {
      const name = `self.handle${asked}`;
      await call(`async (given) => { ${name} = await (${action})(given); }`, JSON.stringify(argument));
      return handle(name);
    },
    close: () => child.kill(),
  };
};
