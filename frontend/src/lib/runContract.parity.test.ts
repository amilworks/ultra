import { readdirSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";

import { isActiveRunStatus, statusAfterRunEvent } from "./runContract";

const contract = JSON.parse(
  readFileSync(resolve(__dirname, "../../../backend/shared/run_contract.json"), "utf8")
) as {
  run_statuses: Record<string, { finished: boolean }>;
  run_events: Record<string, { ends_run_as?: string }>;
};

// The names that the screens use must be those of the common list, which the control plane and the agent runtime
// follow too.
describe("run contract with backend/shared/run_contract.json", () => {
  it("knows which statuses are active", () => {
    for (const [status, { finished }] of Object.entries(contract.run_statuses)) {
      expect(isActiveRunStatus(status), status).toBe(!finished);
    }
  });

  it("knows which events end a run, and how", () => {
    for (const [kind, { ends_run_as }] of Object.entries(contract.run_events)) {
      expect(statusAfterRunEvent(kind), kind).toBe(ends_run_as ?? null);
    }
  });

  it("names no event that the server does not send", () => {
    const prefixes = new Set(Object.keys(contract.run_events).map((kind) => kind.split(".")[0]));
    const eventName = new RegExp(`"((?:${[...prefixes].join("|")})\\.[a-z_.]*[a-z_])"`, "g");
    const src = resolve(__dirname, "..");
    const unknown = readdirSync(src, { recursive: true, encoding: "utf8" })
      .filter((file) => /(?<!\.test)\.tsx?$/.test(file))
      .flatMap((file) =>
        [...readFileSync(resolve(src, file), "utf8").matchAll(eventName)]
          .filter(([, kind]) => !(kind in contract.run_events))
          .map(([, kind]) => `${file}: ${kind}`)
      );
    expect(unknown).toEqual([]);
  });
});
