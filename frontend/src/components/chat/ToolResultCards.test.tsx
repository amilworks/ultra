import { fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { ToolResultCardSection, type ToolResultCard } from "./ToolResultCards";

const card = (overrides: Partial<ToolResultCard>): ToolResultCard => ({
  id: "c1",
  tool: "search_bisque_resources",
  title: "BisQue search",
  metrics: [],
  classes: [],
  images: [],
  resourceRows: [],
  downloadRows: [],
  ...overrides,
});

const show = (value: ToolResultCard) => {
  const onImport = vi.fn().mockResolvedValue(undefined);
  const onCopy = vi.fn().mockResolvedValue(undefined);
  render(
    <ToolResultCardSection
      cards={[value]}
      messageId="m1"
      onImportBisqueResourcesIntoConversation={onImport}
      onCopyBisqueResourceUri={onCopy}
    />
  );
  return { onImport, onCopy, region: within(screen.getByRole("region", { name: value.title })) };
};

describe("ToolResultCardSection", () => {
  it("sets a search as a name, one line and its rows, with no box around them", () => {
    const { onImport, onCopy, region } = show(
      card({
        subtitle: "image resources",
        metrics: [{ label: "Matches", value: "14" }],
        resourceRows: [
          {
            name: "0211.ome.tiff",
            resourceType: "image",
            resourceUri: "https://bisque.example/data_service/00-abc",
            clientViewUrl: "https://bisque.example/client_service/view?resource=1",
          },
        ],
      })
    );
    expect(region.getByRole("heading", { level: 3, name: "BisQue search" })).toBeInTheDocument();
    expect(region.getByText("14 results · image resources")).toBeInTheDocument();
    expect(document.querySelector('[data-slot="card"]')).toBeNull();

    fireEvent.click(region.getByRole("button", { name: /Use in chat/ }));
    expect(onImport).toHaveBeenCalledWith(["https://bisque.example/data_service/00-abc"], {
      materialize: false,
      persistSelectionContext: true,
      source: "tool_result_use_in_chat",
      originatingMessageId: "m1",
    });
    fireEvent.click(region.getByRole("button", { name: /Copy link/ }));
    // The address a person can open, not the one the service answers on.
    expect(onCopy).toHaveBeenCalledWith("https://bisque.example/client_service/view?resource=1");
    expect(region.getByRole("link", { name: /Open in BisQue/ })).toHaveAttribute(
      "href",
      "https://bisque.example/client_service/view?resource=1"
    );
  });

  it("says in words which files arrived, and why one did not", () => {
    const { region } = show(
      card({
        tool: "bisque_download_resource",
        title: "BisQue downloads",
        metrics: [{ label: "Succeeded", value: "1/2" }],
        downloadRows: [
          { status: "ok", outputPath: "/workspace/0210.jpg" },
          { status: "error", outputPath: "/workspace/0211.jpg", error: "The server answered 404." },
        ],
      })
    );
    expect(region.getByText("1 of 2 downloaded")).toBeInTheDocument();
    expect(region.getByText("Downloaded")).toBeInTheDocument();
    expect(region.getByText("Not downloaded")).toBeInTheDocument();
    expect(region.getByText("The server answered 404.")).toBeInTheDocument();
  });

  it("leaves out a figure the tool had no number for", () => {
    const { region } = show(
      card({
        tool: "yolo_detect",
        title: "YOLO detection",
        subtitle: "yolo-cells",
        metrics: [
          { label: "Total boxes", value: "9" },
          { label: "Avg confidence", value: "n/a" },
        ],
        classes: [{ name: "nucleus", count: 6 }],
      })
    );
    expect(region.getByText("yolo-cells · Total boxes 9")).toBeInTheDocument();
    expect(region.queryByText(/n\/a/)).toBeNull();
    expect(region.getByText("nucleus 6")).toBeInTheDocument();
  });
});
