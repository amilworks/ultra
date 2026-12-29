import { act, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { createSpeech, Spoken, type Speech } from "./Spoken";

let speech: Speech;
/** Everything that was said, one after the other. */
let said: string[];

beforeEach(() => {
  vi.useFakeTimers();
  speech = createSpeech();
  said = [];
  speech.words.subscribe(() => said.push(speech.words.get().text));
});
afterEach(() => vi.useRealTimers());

it("says at once what stands alone, and nothing about nothing", () => {
  speech.say("Measuring");
  speech.say("");
  speech.say("Measuring is off");
  expect(said).toEqual(["Measuring", "Measuring is off"]);
});

it("says the first of many slices at once, and the last when they rest", () => {
  for (let slice = 2; slice < 60; slice += 1) {
    speech.say(`Slice ${slice}`, true);
    vi.advanceTimersByTime(33);
  }
  expect(said).toEqual(["Slice 2"]);
  vi.advanceTimersByTime(500);
  expect(said).toEqual(["Slice 2", "Slice 59"]);
  // One alone is not said twice.
  speech.say("Slice 60", true);
  vi.advanceTimersByTime(5000);
  expect(said).toEqual(["Slice 2", "Slice 59", "Slice 60"]);
});

it("loses no place to what is said meanwhile", () => {
  speech.say("Slice 2", true);
  speech.say("Slice 3", true);
  speech.say("Loading");
  vi.advanceTimersByTime(500);
  expect(said).toEqual(["Slice 2", "Loading", "Slice 3"]);
});

it("puts the same words into the page anew, or they would not be said again", () => {
  render(<Spoken words={speech.words} />);
  act(() => speech.say("8 at most"));
  const first = screen.getByText("8 at most");
  act(() => speech.say("8 at most"));
  expect(screen.getByText("8 at most")).not.toBe(first);
});
