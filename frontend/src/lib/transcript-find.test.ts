import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  collectFindRanges,
  computeTranscriptFindMatches,
  holdFindMatch,
  locateFindMatch,
  revealFindMatch,
} from "./transcript-find";

describe("computeTranscriptFindMatches", () => {
  const messages = [
    { id: "m1", content: "The Hungarian algorithm solves assignment." },
    { id: "m2", content: "Assignment costs: the assignment matrix has zeros." },
    { id: "m3", content: "Unrelated." },
  ];

  it("finds matches across every message, mounted or not", () => {
    const matches = computeTranscriptFindMatches(messages, "assignment");
    expect(matches).toEqual([
      { messageId: "m1", messageIndex: 0, occurrence: 0 },
      { messageId: "m2", messageIndex: 1, occurrence: 0 },
      { messageId: "m2", messageIndex: 1, occurrence: 1 },
    ]);
  });

  it("is case-insensitive in both directions", () => {
    expect(computeTranscriptFindMatches(messages, "HUNGARIAN")).toHaveLength(1);
    expect(computeTranscriptFindMatches([{ id: "m", content: "ALL CAPS" }], "caps")).toHaveLength(1);
  });

  it("returns nothing for empty or whitespace queries", () => {
    expect(computeTranscriptFindMatches(messages, "")).toEqual([]);
    expect(computeTranscriptFindMatches(messages, "   ")).toEqual([]);
  });

  it("counts non-overlapping occurrences, matching browser find", () => {
    expect(computeTranscriptFindMatches([{ id: "m", content: "aaa" }], "aa")).toHaveLength(1);
  });

  it("finds text inside code fences — source is searched, not rendering", () => {
    const withCode = [{ id: "m", content: "Run this:\n```bash\nultra-control migrate\n```" }];
    expect(computeTranscriptFindMatches(withCode, "ultra-control")).toHaveLength(1);
  });
});

describe("Unicode-safety — the İstanbul regression", () => {
  // toLowerCase can CHANGE STRING LENGTH ('İ' → 'i' + combining dot), which
  // skewed every later highlight offset and made Range.setEnd throw inside the
  // paint effect — unmounting the whole app through the error boundary.
  const mount = (html: string): HTMLElement => {
    const root = document.createElement("div");
    root.innerHTML = html;
    document.body.appendChild(root);
    return root;
  };

  it("paints the right characters after a length-changing letter", () => {
    const root = mount("<p>İstanbul matrix here</p>");
    const ranges = collectFindRanges(root, "matrix");
    expect(ranges).toHaveLength(1);
    expect(ranges[0].toString()).toBe("matrix");
    root.remove();
  });

  it("does not throw when the skew would run past the node's end", () => {
    const root = mount("<p>İİİİ test</p>");
    expect(() => collectFindRanges(root, "test")).not.toThrow();
    const ranges = collectFindRanges(root, "test");
    expect(ranges).toHaveLength(1);
    expect(ranges[0].toString()).toBe("test");
    root.remove();
  });

  it("counts with the same matcher it paints with", () => {
    const content = "İstanbul matrix and MATRIX again";
    const matches = computeTranscriptFindMatches([{ id: "m", content }], "matrix");
    const root = mount(`<p>${content}</p>`);
    expect(collectFindRanges(root, "matrix")).toHaveLength(matches.length);
    root.remove();
  });

  it("treats regex metacharacters in the query as literal text", () => {
    const messages = [{ id: "m", content: "cost is a+b(x) here" }];
    expect(() => computeTranscriptFindMatches(messages, "a+b(")).not.toThrow();
    expect(computeTranscriptFindMatches(messages, "a+b(")).toHaveLength(1);
  });
});

describe("the painter walks only visible text", () => {
  const mount = (html: string): HTMLElement => {
    const root = document.createElement("div");
    root.innerHTML = html;
    document.body.appendChild(root);
    return root;
  };

  it("never paints KaTeX's invisible MathML layer", () => {
    // Review-measured: "gamma" counted 15 with ALL 15 tints inside the 1×1px
    // clipped MathML — and ordinals shifted so the current tint lied.
    const root = mount(
      '<p>rate <span class="katex">' +
      '<span class="katex-mathml"><math><mi>gamma</mi>' +
      '<annotation encoding="application/x-tex">\\gamma</annotation></math></span>' +
      '<span class="katex-html">γ</span></span> and gamma prose</p>'
    );
    const ranges = collectFindRanges(root, "gamma");
    expect(ranges).toHaveLength(1); // the prose one only
    expect(ranges[0].toString()).toBe("gamma");
    root.remove();
  });

  it("skips collapsed reasoning bodies but keeps their visible summary", () => {
    const root = mount(
      "<details><summary>Thought process here</summary><div>hidden process text</div></details>" +
      "<p>visible process text</p>"
    );
    expect(collectFindRanges(root, "process")).toHaveLength(2); // summary + prose
    const open = mount(
      "<details open><summary>Thought process</summary><div>inner process</div></details>"
    );
    expect(collectFindRanges(open, "process")).toHaveLength(2); // both visible
    root.remove();
    open.remove();
  });
});

describe("collectFindRanges", () => {
  const mount = (html: string): HTMLElement => {
    const root = document.createElement("div");
    root.innerHTML = html;
    document.body.appendChild(root);
    return root;
  };

  it("finds a match confined to one text node", () => {
    const root = mount("<p>plain sentence here</p>");
    const ranges = collectFindRanges(root, "sentence");
    expect(ranges).toHaveLength(1);
    expect(ranges[0].toString()).toBe("sentence");
    root.remove();
  });

  it("finds a match SPANNING element boundaries — the markdown case", () => {
    // Rendered `**bo**ld` is two text nodes; a per-node search would miss it.
    const root = mount("<p><b>bo</b>ld move</p>");
    const ranges = collectFindRanges(root, "bold");
    expect(ranges).toHaveLength(1);
    expect(ranges[0].toString()).toBe("bold");
    root.remove();
  });

  it("finds every occurrence, case-insensitively, across siblings", () => {
    const root = mount("<p>Alpha beta</p><p>ALPHA gamma alpha</p>");
    const ranges = collectFindRanges(root, "alpha");
    expect(ranges).toHaveLength(3);
    expect(ranges.map((r) => r.toString().toLowerCase())).toEqual(["alpha", "alpha", "alpha"]);
    root.remove();
  });

  it("handles a match ending exactly at a node boundary", () => {
    const root = mount("<p><em>end</em>start</p>");
    const ranges = collectFindRanges(root, "end");
    expect(ranges).toHaveLength(1);
    expect(ranges[0].toString()).toBe("end");
    root.remove();
  });

  it("returns nothing for empty roots and empty queries", () => {
    const root = mount("");
    expect(collectFindRanges(root, "anything")).toEqual([]);
    expect(collectFindRanges(mount("<p>text</p>"), " ")).toEqual([]);
    root.remove();
  });
});

describe("going to the current match", () => {
  afterEach(() => {
    document.body.replaceChildren();
  });

  /** A box `height` by `width` at the origin that scrolls, and what it holds. */
  const scroller = (width: number, height: number, ...children: Node[]): HTMLElement => {
    const box = document.createElement("div");
    box.style.overflowX = "auto";
    box.style.overflowY = "auto";
    box.append(...children);
    box.getBoundingClientRect = () => new DOMRect(0, 0, width, height);
    return box;
  };

  /** A match drawn at (x, y) in the page, less what its boxes have scrolled. */
  const matchAt = (x: number, y: number, inside: HTMLElement, ...boxes: HTMLElement[]): Range => {
    const range = document.createRange();
    range.selectNodeContents(inside);
    range.getBoundingClientRect = () =>
      new DOMRect(
        x - boxes.reduce((sum, box) => sum + box.scrollLeft, 0),
        y - boxes.reduce((sum, box) => sum + box.scrollTop, 0),
        40,
        20
      );
    return range;
  };

  it("finds the one occurrence, and the nearest there is when the source holds more", () => {
    document.body.innerHTML =
      '<div data-message-id="a"><p>beta</p></div><div data-message-id="b"><p>beta one</p><p>and beta two</p></div>';
    const at = (messageId: string, occurrence: number) =>
      locateFindMatch({ query: "beta", messageId, occurrence })?.startContainer.textContent ?? null;
    expect(at("b", 0)).toBe("beta one");
    expect(at("b", 1)).toBe("and beta two");
    expect(at("b", 5)).toBe("and beta two");
    expect(at("a", 0)).toBe("beta");
    // Not mounted yet, or only in what the renderer took away: the caller goes to the message.
    expect(at("c", 0)).toBeNull();
    expect(locateFindMatch({ query: "**", messageId: "b", occurrence: 0 })).toBeNull();
  });

  it("scrolls a far match to the middle of what the find bar leaves free, then holds still", () => {
    const text = document.createElement("p");
    text.textContent = "beta";
    const transcript = scroller(400, 600, text);
    document.body.append(transcript);
    const match = matchAt(20, 3000, text, transcript);

    expect(revealFindMatch(match, transcript, 60)).toBe(true);
    expect(match.getBoundingClientRect().top + 10).toBe(330);
    expect(revealFindMatch(match, transcript, 60)).toBe(false);
  });

  it("leaves a match that can be read where it is, and moves one from under the bar", () => {
    const text = document.createElement("p");
    text.textContent = "beta";
    const transcript = scroller(400, 600, text);
    document.body.append(transcript);
    transcript.scrollTop = 500;

    expect(revealFindMatch(matchAt(20, 570, text, transcript), transcript, 60)).toBe(false);
    expect(transcript.scrollTop).toBe(500);
    expect(revealFindMatch(matchAt(20, 550, text, transcript), transcript, 60)).toBe(true);
    expect(transcript.scrollTop).toBeLessThan(500);
  });

  it("brings the end of a long line of code in from the side", () => {
    const line = document.createElement("code");
    line.textContent = "beta";
    const code = scroller(400, 100, line);
    const transcript = scroller(400, 600, code);
    document.body.append(transcript);
    const match = matchAt(2200, 70, line, code, transcript);

    expect(revealFindMatch(match, transcript, 60)).toBe(true);
    expect(code.scrollLeft).toBe(2020);
    expect(transcript.scrollLeft).toBe(0);
  });

  describe("held in view", () => {
    beforeEach(() => {
      vi.useFakeTimers();
    });
    afterEach(() => {
      vi.useRealTimers();
      Reflect.deleteProperty(Range.prototype, "getBoundingClientRect");
    });

    /** A transcript whose one message holds the match at `drawn.y`, once `drawn.y` is known. */
    const chat = (drawn: { y: number | null }) => {
      const message = document.createElement("div");
      const transcript = scroller(400, 600, message);
      document.body.append(transcript);
      const draw = (y: number) => {
        message.dataset.messageId = "a";
        message.innerHTML = '<img src="late.png"><p>beta</p>';
        drawn.y = y;
      };
      if (drawn.y !== null) {
        draw(drawn.y);
      }
      // jsdom has no layout, and so no such function to spy on.
      Range.prototype.getBoundingClientRect = () =>
        new DOMRect(20, (drawn.y ?? 0) - transcript.scrollTop, 40, 20);
      return { transcript, draw };
    };
    const target = { query: "beta", messageId: "a", occurrence: 0 };

    it("goes to the message first when the match is not drawn, then to the match", () => {
      const drawn = { y: null as number | null };
      const { transcript, draw } = chat(drawn);
      const goToMessage = vi.fn();
      holdFindMatch(target, transcript, goToMessage);
      expect(goToMessage).toHaveBeenCalledTimes(1);

      draw(3000);
      vi.advanceTimersByTime(200);
      expect(transcript.scrollTop).toBe(2710);
      expect(goToMessage).toHaveBeenCalledTimes(1);
    });

    it("follows the match when a picture above it arrives late", () => {
      const drawn = { y: 3000 };
      const { transcript } = chat(drawn);
      holdFindMatch(target, transcript, vi.fn());
      vi.advanceTimersByTime(3000);
      expect(transcript.scrollTop).toBe(2710);

      drawn.y = 3900;
      transcript.querySelector("img")!.dispatchEvent(new Event("load"));
      vi.advanceTimersByTime(200);
      expect(transcript.scrollTop).toBe(3610);
    });

    it("lets go once the transcript is scrolled by anyone else, and at the next search", () => {
      const pictureAfter = (then: (transcript: HTMLElement, letGo: () => void) => void): number => {
        const drawn = { y: 3000 };
        const { transcript } = chat(drawn);
        const letGo = holdFindMatch(target, transcript, vi.fn());
        vi.advanceTimersByTime(3000);
        then(transcript, letGo);
        drawn.y = 3900;
        transcript.querySelector("img")!.dispatchEvent(new Event("load"));
        vi.advanceTimersByTime(3000);
        document.body.replaceChildren();
        return transcript.scrollTop;
      };
      expect(pictureAfter((transcript) => (transcript.scrollTop = 100))).toBe(100);
      expect(pictureAfter((_, letGo) => letGo())).toBe(2710);
      expect(pictureAfter(() => {})).toBe(3610);
    });
  });
});
