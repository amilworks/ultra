import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import type { ApiClient } from "@/lib/api";
import type { UploadViewerInfo } from "@/types";

import { Hdf5Inspector } from "./Hdf5Inspector";

describe("Hdf5Inspector", () => {
  it("offers a dataset that could not be read once more", () => {
    const onRetry = vi.fn();
    render(
      <Hdf5Inspector
        apiClient={{} as ApiClient}
        summary={null}
        activeDatasetPath="/Data/FeatureIds"
        hdf5={{} as NonNullable<UploadViewerInfo["hdf5"]>}
        loading={false}
        error="chunk 14 is unreadable"
        onRetry={onRetry}
      />
    );
    expect(screen.getByRole("alert")).toHaveTextContent("This dataset couldn’t be read");
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(onRetry).toHaveBeenCalledTimes(1);
  });
});
