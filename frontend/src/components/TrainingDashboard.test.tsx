import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { useEffect } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { ApiClient } from "@/lib/api";
import { TrainingDashboard } from "./TrainingDashboard";

const operations = vi.hoisted(() => ({ mounts: 0, unmounts: 0 }));

vi.mock("./training/ReviewWorkspace", () => ({
  ReviewWorkspace: () => <p>Review workspace</p>,
}));
vi.mock("./training/TrainingOperations", () => ({
  TrainingOperations: () => {
    useEffect(() => {
      operations.mounts += 1;
      return () => {
        operations.unmounts += 1;
      };
    }, []);
    return <p>Training operations</p>;
  },
}));

const selectTab = (name: string) => fireEvent.mouseDown(screen.getByRole("tab", { name }), { button: 0 });

describe("training dashboard", () => {
  afterEach(cleanup);
  it("mounts Training & versions on first visit and keeps it across tab switches", () => {
    render(
      <TrainingDashboard
        apiClient={{} as ApiClient}
        resources={[]}
        resourcesLoading={false}
        resourcesError={null}
        isAdmin={false}
        ownerScope="v1:account:a"
      />,
    );
    expect(screen.getByRole("heading", { level: 1, name: "Training" })).toBeInTheDocument();
    expect(operations.mounts).toBe(0);
    selectTab("Training & versions");
    expect(screen.getByText("Training operations")).toBeVisible();
    selectTab("Review");
    selectTab("Training & versions");
    selectTab("Review");
    // The last-visit digest is written on unmount; a tab round trip must not
    // count as leaving the Training panel.
    expect(operations).toEqual({ mounts: 1, unmounts: 0 });
    expect(screen.getByText("Review workspace")).toBeInTheDocument();
  });
});
