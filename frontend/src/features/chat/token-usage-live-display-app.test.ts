import { readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";

const appSource = readFileSync(path.join(process.cwd(), "src/App.tsx"), "utf8");

describe("assistant token usage live display wiring", () => {
  it("does not hide token usage metadata behind the completed-message branch", () => {
    const tokenUsageStart = appSource.indexOf("const tokenUsage = useMemo");
    expect(tokenUsageStart).toBeGreaterThan(-1);

    const assistantReturnStart = appSource.indexOf(
      "return (\n      <Message",
      tokenUsageStart
    );
    const leadingCardsStart = appSource.indexOf(
      "{showLeadingToolResultCards ?",
      assistantReturnStart
    );
    expect(assistantReturnStart).toBeGreaterThan(tokenUsageStart);
    expect(leadingCardsStart).toBeGreaterThan(assistantReturnStart);

    const assistantHeader = appSource.slice(assistantReturnStart, leadingCardsStart);
    // Token usage (now shown alongside the elapsed time) must render directly,
    // not behind a completed-message-only branch.
    // While the answer runs, beside the thinking line; once it is done, in the run line.
    expect(assistantHeader).toContain("isStreamingAssistant ? (");
    expect(assistantHeader).toContain("<AnimatedTokenCount value={tokenUsage.total_tokens} />");
    expect(assistantHeader).toMatch(/<RunLine[\s\S]*?tokenUsage=\{tokenUsage\}/);
    const runLine = readFileSync(
      path.join(process.cwd(), "src/components/chat/RunLine.tsx"),
      "utf8"
    );
    expect(runLine).toContain("formatTokens(tokenUsage.total_tokens)");
    // This is inline prose metadata, not an aligned numeric column. Tabular
    // figures put the narrow `1` inside the same wide cell as `9`, which makes
    // a value such as 91.0K look as though it contains an accidental space.
    for (const source of [assistantHeader, runLine]) {
      expect(source).toContain("proportional-nums");
      expect(source).not.toContain("tabular-nums");
    }
  });

  it("keeps the live token ticker in the composer, and keeps it calm", () => {
    // The app hands the composed label to the composer, which draws it as the
    // running eyebrow; the animated counter never reaches it.
    const composerStart = appSource.indexOf("<Composer\n");
    const composerEnd = appSource.indexOf("onOpenNotes=", composerStart);
    expect(composerStart).toBeGreaterThan(-1);
    expect(composerEnd).toBeGreaterThan(composerStart);

    const composerRunning = appSource.slice(composerStart, composerEnd);
    // The composer renders the composed label and never the animated counter:
    // a number animating next to the stop button is motion the user did not ask
    // for, in the one place they are already waiting.
    expect(composerRunning).toContain("runningLabel={composerRunningLabel}");
    expect(composerRunning).not.toContain("AnimatedTokenCount");
    // The breakdown tooltip is what stops a cumulative total like "616K tokens"
    // from reading as conversation size.
    expect(composerRunning).toContain("runningTitle={composerRunningTitle}");
    const composerSource = readFileSync(
      path.join(process.cwd(), "src/components/composer/Composer.tsx"),
      "utf8"
    );
    expect(composerSource).toMatch(/statusClass \+= " composer-eyebrow";/);
    expect(composerSource).toMatch(/title=\{running \? runningTitle : undefined\}/);

    const labelStart = appSource.indexOf("const composerRunningLabel = useMemo");
    expect(labelStart).toBeGreaterThan(-1);
    const labelEnd = appSource.indexOf("}, [activeElapsedSeconds", labelStart);
    expect(labelEnd).toBeGreaterThan(labelStart);
    const label = appSource.slice(labelStart, labelEnd);

    // Metrics ADD to the status line rather than replacing it. Regressing to a
    // bare token count is the original bug: the plain-language reassurance
    // disappeared exactly when a turn ran long enough to need it.
    expect(label).toContain("BisQue Ultra is processing");
    expect(label).toContain("formatElapsed(activeElapsedSeconds)");
    expect(label).toContain("formatTokens(activeStreamingTokenUsage.total_tokens)");
  });

  it("ticks the composer clock once a second, anchored so it cannot restart", () => {
    const effectStart = appSource.indexOf("const activeRunStartedAtRef");
    expect(effectStart).toBeGreaterThan(-1);
    const effect = appSource.slice(effectStart, effectStart + 1200);

    // 1s is the calm cadence — fast enough to read as live, slow enough not to
    // pull the eye. A sub-second interval would also re-render the composer
    // several times a second for a number nobody is reading that closely.
    expect(effect).toContain("window.setInterval(tick, 1000)");
    expect(effect).toContain("window.clearInterval(timer)");
    // Anchoring on a ref keeps a mid-run re-render (new tokens, new events)
    // from resetting the clock back to zero.
    expect(effect).toContain("activeRunStartedAtRef.current === null");
  });
});

describe("composer running line stays quiet", () => {
  const styles = readFileSync(path.join(process.cwd(), "src/styles.css"), "utf8");

  it("renders the running telemetry muted, small, and in tabular figures", () => {
    const start = styles.indexOf(".composer-eyebrow {");
    expect(start).toBeGreaterThan(-1);
    const rule = styles.slice(start, styles.indexOf("}", start));

    // This line sits behind a running turn; it must never be the loudest thing
    // on screen. Full-brightness body text here is the bug this guards.
    expect(rule).toContain("color: var(--composer-muted)");
    expect(rule).not.toMatch(/color:\s*var\(--(text-primary|foreground|sidebar-foreground)\)/);
    // The composer's muted ink is the house muted ink, and Night strengthens it
    // only slightly for contrast. The definitions are pinned, so changing one
    // is a deliberate design decision. Any allowed mix stays at least half
    // --text-muted against another muted or secondary token, never brighter ink.
    const allowedMutedDefinitions = [
      "var(--text-muted)",
      "color-mix(in oklab, var(--text-muted) 80%, var(--text-secondary) 20%)",
    ];
    for (const definition of allowedMutedDefinitions) {
      const mix =
        /^color-mix\(in oklab, var\(--text-muted\) (\d+)%, var\(--text-(?:muted|secondary)\) (\d+)%\)$/.exec(
          definition
        );
      const mutedEnough =
        definition === "var(--text-muted)" ||
        (mix !== null && Number(mix[1]) >= 50 && Number(mix[1]) + Number(mix[2]) === 100);
      expect(mutedEnough, definition).toBe(true);
    }
    const mutedDefinitions = [...styles.matchAll(/--composer-muted:\s*([^;]+);/g)].map((m) =>
      m[1].trim()
    );
    expect(new Set(mutedDefinitions)).toEqual(new Set(allowedMutedDefinitions));
    // Both the elapsed seconds and the token total tick while running, so
    // proportional digits would reflow the line on every update.
    expect(rule).toContain("font-variant-numeric: tabular-nums");
  });
});
