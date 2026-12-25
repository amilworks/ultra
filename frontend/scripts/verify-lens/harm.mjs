/** What the checks do to an engine. */

/** Moves the picture a little in every refresh of the screen. It ends where it began. */
export const shake = ({ place }, refreshes) =>
  place.evaluate(async ({ engine }, refreshes) => {
    for (let i = 0; i < refreshes; i += 1) {
      engine.gesture(1, { kind: "pan", dx: i % 2 ? 1 : -1, dy: 0 });
      await new Promise(requestAnimationFrame);
    }
  }, refreshes);

/** An error that nobody catches ends a worker. */
export const crash = (worker) =>
  worker.evaluate(() => {
    setTimeout(() => {
      throw new Error("made up");
    });
  });

/** Lets a worker wait for ever, as for a GPU that does not answer. */
export const block = (worker) =>
  worker.evaluate(() => {
    const { buffer } = new WebAssembly.Memory({ initial: 1, maximum: 1, shared: true });
    setTimeout(() => Atomics.wait(new Int32Array(buffer), 0, 0));
  });

/** The browser starts another one, but what was on the GPU is gone. */
export const endGpuProcess = async ({ browser }) => {
  const session = await browser.newBrowserCDPSession();
  await session.send("Browser.crashGpuProcess").catch(() => undefined);
};
