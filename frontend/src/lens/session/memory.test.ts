import { expect, it } from "vitest";
import { forgetFiles, presentMemory } from "./memory";

it("what one account has set is gone with it, and what its viewer writes while it closes", () => {
  const before = presentMemory();
  before.meanings.set("a", "labels");
  expect(presentMemory()).toBe(before);
  forgetFiles();
  before.pictures.set("a", "1");
  expect([presentMemory().meanings.size, presentMemory().pictures.size]).toEqual([0, 0]);
});
