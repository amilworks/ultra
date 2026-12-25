import { render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { TrainingPhaseState } from "@/features/training/state";
import type { TrainingModelVersionRecord } from "@/types";
import { VersionTable } from "./VersionTable";

describe("VersionTable", () => {
  beforeEach(() => {
    vi.stubGlobal("matchMedia", () => ({
      matches: false,
      addEventListener: () => {},
      removeEventListener: () => {},
    }));
  });
  afterEach(() => vi.unstubAllGlobals());

  it("lets a long name break, so the score and the date stay in sight", () => {
    const version = {
      version_id: "version_0123456789abcdef0123456789abcdef",
      status: "retired",
      metrics: { map50: 0.79 },
      metadata: { is_baked: true },
      created_at: "2026-11-13T12:00:00Z",
    } as unknown as TrainingModelVersionRecord;
    render(<VersionTable versions={[version]} state={{ phase: "idle" } as unknown as TrainingPhaseState} />);
    const name = screen.getByText(version.version_id);
    expect(name).toHaveClass("[overflow-wrap:anywhere]");
    for (const words of name.parentElement!.children) expect(words).not.toHaveClass("whitespace-nowrap");
  });
});
