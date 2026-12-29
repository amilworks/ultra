import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const KEY = "ultra.lens.preferences";
const FIRST = { convention: "neurological", usesPrevious: false };
/** The page is loaded again: only what is in the memory of the browser is still there. */
const load = async () => {
  vi.resetModules();
  return import("./preferences");
};

beforeEach(() => localStorage.clear());
afterEach(() => vi.restoreAllMocks());

describe("this browser remembers", () => {
  it("nothing at first: the patient’s left is on the left, and this viewer opens", async () => {
    const { preferences } = await load();
    expect(preferences.get()).toEqual(FIRST);
  });

  it("which side is left and which viewer opens, one without the other", async () => {
    for (const convention of ["as-stored", "neurological", "radiological"] as const) {
      (await load()).setPreferences({ convention });
      expect((await load()).preferences.get()).toEqual({ ...FIRST, convention });
    }
    (await load()).setPreferences({ usesPrevious: true });
    expect((await load()).preferences.get()).toEqual({
      convention: "radiological",
      usesPrevious: true,
    });
  });

  it("what was chosen in two tabs, and neither of them changes by itself", async () => {
    const [one, other] = [await load(), await load()];
    one.setPreferences({ convention: "radiological" });
    other.setPreferences({ usesPrevious: true });
    expect(one.preferences.get()).toEqual({ ...FIRST, convention: "radiological" });
    expect(other.preferences.get()).toEqual({ ...FIRST, usesPrevious: true });
    expect((await load()).preferences.get()).toEqual({
      convention: "radiological",
      usesPrevious: true,
    });
  });

  it("what was set before the viewer had an update", async () => {
    const before = { convention: "radiological", usesPrevious: true };
    localStorage.setItem(KEY, JSON.stringify(before));
    expect((await load()).preferences.get()).toEqual(before);
  });

  it.each([
    "",
    "{",
    "null",
    "7",
    '"radiological"',
    '{"convention":"upside-down","usesPrevious":"yes"}',
    '{"convention":["radiological"],"usesPrevious":1}',
  ])("nothing that it cannot understand: %s", async (text) => {
    localStorage.setItem(KEY, text);
    expect((await load()).preferences.get()).toEqual(FIRST);
  });
});

it("tells everybody at once, also in a browser that remembers nothing", async () => {
  const { preferences, setPreferences } = await load();
  vi.spyOn(localStorage, "setItem").mockImplementation(() => {
    throw new DOMException("no room", "QuotaExceededError");
  });
  const told = vi.fn();
  preferences.subscribe(told);
  setPreferences({ convention: "as-stored" });
  expect(told).toHaveBeenCalledTimes(1);
  expect(preferences.get().convention).toBe("as-stored");
});

describe("the small picture of a scan", () => {
  const address = "/v2/resources/scan/thumbnail?v=1&side=neurological";

  it("has the side on the left that the reader has chosen", async () => {
    const { withSide } = await load();
    for (const convention of ["neurological", "radiological", "as-stored"] as const) {
      expect(withSide(address, { convention, usesPrevious: false })).toBe(
        `/v2/resources/scan/thumbnail?v=1&side=${convention}`,
      );
    }
  });

  it("lies as it is stored for whoever uses the previous viewer", async () => {
    const { withSide } = await load();
    expect(withSide(address, { convention: "radiological", usesPrevious: true })).toBe(
      "/v2/resources/scan/thumbnail?v=1&side=as-stored",
    );
  });

  it("has the chosen side for everybody if only this viewer opens the scan", async () => {
    const { withSide } = await load();
    for (const usesPrevious of [false, true]) {
      expect(withSide(`${address}&viewer=lens`, { convention: "radiological", usesPrevious })).toBe(
        "/v2/resources/scan/thumbnail?v=1&side=radiological&viewer=lens",
      );
    }
  });

  it("gets no side if the server names none", async () => {
    const { withSide } = await load();
    for (const other of ["", "/v2/resources/a/thumbnail", "/v2/resources/a/thumbnail?v=1", "/inside=a"]) {
      expect(withSide(other, { convention: "radiological", usesPrevious: false })).toBe(other);
    }
  });
});
