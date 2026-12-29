import { afterEach, beforeEach, expect, it, vi } from "vitest";

const SAFARI = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko)";
const BROWSERS = {
  Safari: `${SAFARI} Version/27.0 Safari/605.1.15`,
  "Chrome on an iPhone":
    "Mozilla/5.0 (iPhone; CPU iPhone OS 26_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) CriOS/148.0.0.0 Mobile/15E148 Safari/604.1",
  Chrome:
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/148.0.0.0 Safari/537.36",
  Firefox: "Mozilla/5.0 (Macintosh; Intel Mac OS X 10.15; rv:146.0) Gecko/20100101 Firefox/146.0",
};

/** The first words of a worker in one of these browsers. */
const startIn = async (browser: keyof typeof BROWSERS) => {
  vi.resetModules();
  vi.spyOn(navigator, "userAgent", "get").mockReturnValue(BROWSERS[browser]);
  return import("./scope");
};

const portOf = () => ({ onmessage: null }) as MessagePort;

beforeEach(() => {
  vi.useFakeTimers();
});
afterEach(() => {
  // Before the clock, because a test has put its own timer in front of that of the clock.
  vi.restoreAllMocks();
  vi.useRealTimers();
});

it("hears what another worker says", async () => {
  const { hear } = await startIn("Chrome");
  const port = portOf();
  const receive = vi.fn();
  hear(port, receive);
  port.onmessage?.({ data: { kind: "block" } } as MessageEvent);
  expect(receive.mock.calls).toEqual([[{ kind: "block" }]]);
});

it.each(["Safari", "Chrome on an iPhone"] as const)(
  "never rests for a second in %s, where it would hear others late",
  async (browser) => {
    const set = vi.spyOn(self, "setInterval");
    const { hear } = await startIn(browser);
    expect(vi.getTimerCount()).toBe(0);
    // One timer is enough for all of them.
    for (const port of [portOf(), portOf(), portOf()]) hear(port, vi.fn());
    expect(set).toHaveBeenCalledTimes(1);
    expect(set.mock.calls[0][1]).toBeLessThanOrEqual(500);
    await vi.advanceTimersByTimeAsync(60_000);
    expect(vi.getTimerCount()).toBe(1);
  },
);

it.each(["Chrome", "Firefox"] as const)("rests in %s", async (browser) => {
  const { hear } = await startIn(browser);
  hear(portOf(), vi.fn());
  expect(vi.getTimerCount()).toBe(0);
});
