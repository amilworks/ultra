import { describe, expect, it } from "vitest";

import { capitalize, errorText, plural, sentenceCase } from "./words";

describe("words", () => {
  it("counts things, one of them without an s", () => {
    expect(plural(0, "item")).toBe("0 items");
    expect(plural(1, "item")).toBe("1 item");
    expect(plural(1284, "more tag")).toBe("1,284 more tags");
  });

  it("counts none when the server sent no count", () => {
    expect(plural(null, "event")).toBe("0 events");
    expect(plural(undefined, "event")).toBe("0 events");
    expect(plural(Number.NaN, "event")).toBe("0 events");
    expect(plural(-3, "event")).toBe("0 events");
  });

  it("reads a server's key as a person would", () => {
    expect(sentenceCase("waiting_for_input")).toBe("Waiting for input");
    expect(sentenceCase(" read ")).toBe("Read");
    expect(sentenceCase("")).toBe("");
  });

  it("leaves a key inside a sentence as it was written", () => {
    expect(capitalize("no clauses for model_key")).toBe("No clauses for model_key");
    expect(capitalize("")).toBe("");
  });

  it("gives the words of an error, or of anything else that was thrown", () => {
    expect(errorText(new TypeError("Failed to fetch"))).toBe("Failed to fetch");
    expect(errorText("stopped")).toBe("stopped");
  });
});
