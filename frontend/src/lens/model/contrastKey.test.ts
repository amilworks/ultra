import { expect, it } from "vitest";
import { isContrastKey, type KeyLike } from "./input";

const press = (key: string, more: Partial<KeyLike> = {}): KeyLike => ({
  key,
  code: "KeyC",
  shiftKey: false,
  ctrlKey: false,
  metaKey: false,
  altKey: false,
  repeat: false,
  ...more,
});

it("the key for the contrast is C, whatever its letter is written like", () => {
  expect(isContrastKey(press("c"))).toBe(true);
  expect(isContrastKey(press("C", { shiftKey: true }))).toBe(true);
  // On a Russian keyboard, where V is М.
  expect(isContrastKey(press("с"))).toBe(true);
  expect(isContrastKey(press("м", { code: "KeyV" }))).toBe(false);
});

it.each(["ctrlKey", "metaKey", "altKey"])("with %s it belongs to the browser", (modifier) => {
  expect(isContrastKey(press("c", { [modifier]: true }))).toBe(false);
});
