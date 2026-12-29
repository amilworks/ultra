import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { LensDataError } from "../engine/client";
import type { Failure } from "../engine/protocol";
import { patiently } from "./patience";

const failsWith = (failure: Failure) => () => Promise.reject(new LensDataError(failure, failure));
const never = new AbortController().signal;

beforeEach(() => {
  vi.useFakeTimers();
});
afterEach(() => {
  vi.useRealTimers();
});

it("asks again, less and less often, until there is an answer", async () => {
  const at: number[] = [];
  const began = performance.now();
  const ask = vi.fn(() => {
    at.push(performance.now() - began);
    return at.length < 4 ? failsWith(at.length % 2 ? "server" : "offline")() : Promise.resolve(37);
  });
  const answer = patiently(ask, never);
  await vi.runAllTimersAsync();
  expect(await answer).toBe(37);
  expect(at).toEqual([0, 250, 750, 1750]);
});

it("gives up after 6 tries if something is wrong with the server", async () => {
  const ask = vi.fn(failsWith("server"));
  const answer = patiently(ask, never).catch((error: unknown) => error);
  await vi.advanceTimersByTimeAsync(60_000);
  expect(await answer).toMatchObject({ failure: "server" });
  expect(ask).toHaveBeenCalledTimes(6);
});

it("gives up at the next trouble of the server if nobody could be reached for a while", async () => {
  const says: Failure[] = [...Array<Failure>(9).fill("offline"), "server"];
  const ask = vi.fn(() => failsWith(says[ask.mock.calls.length - 1] ?? "server")());
  const answer = patiently(ask, never).catch((error: unknown) => error);
  await vi.advanceTimersByTimeAsync(60_000);
  expect(await answer).toMatchObject({ failure: "server" });
  expect(ask).toHaveBeenCalledTimes(10);
});

it("goes on for as long as nobody can be reached, until nobody waits any more", async () => {
  const end = new AbortController();
  const ask = vi.fn(failsWith("offline"));
  const answer = patiently(ask, end.signal).catch((error: unknown) => error);
  await vi.advanceTimersByTimeAsync(60_000);
  const { length } = ask.mock.calls;
  expect(length).toBeGreaterThan(12);
  end.abort();
  expect(await answer).toMatchObject({ name: "AbortError" });
  await vi.advanceTimersByTimeAsync(60_000);
  expect(ask).toHaveBeenCalledTimes(length);
});

it.each<Failure>(["damaged", "not-allowed", "signed-out", "changed"])(
  "does not ask again what is %s",
  async (failure) => {
    const ask = vi.fn(failsWith(failure));
    await expect(patiently(ask, never)).rejects.toMatchObject({ failure });
    expect(ask).toHaveBeenCalledTimes(1);
  },
);
