import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { useState, type ComponentProps } from "react";
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest";
import type { ApiClient } from "@/lib/api";
import type { ResourceRecord } from "@/types";
import type { ReviewFrame } from "@/features/training/review";
import { settleTrainingReviewBeforeDeparture } from "@/features/training/reviewRecovery";
import { AddReviewFrames } from "./AddReviewFrames";

const resource = (id: string, name: string): ResourceRecord => ({
  file_id: id,
  original_name: name,
  size_bytes: 100,
  sha256: id.repeat(64),
  created_at: "2026-11-28T00:00:00Z",
  source_type: "upload",
  resource_kind: name.endsWith("json") ? "file" : "image",
  has_thumbnail: false,
});
const resources = [
  resource("a", "survey-a.JPG"),
  resource("b", "survey-b.JPG"),
  resource("p", "predictions.json"),
];
const frame = (id: string): ReviewFrame => ({
  frame_id: `frame-${id}`,
  resource_id: id,
  model_key: "yolov5_rarespot",
  source_name: `survey-${id}.JPG`,
  source_sha256: id.repeat(64),
  width: 512,
  height: 512,
  provenance: "Manual annotation",
  proposals: [],
  annotations: [],
  status: "draft",
  revision: 1,
  created_at: "2026-11-28",
  updated_at: "2026-11-28",
});
// The screen owns the button, so the test does too.
function Screen(props: Omit<ComponentProps<typeof AddReviewFrames>, "open" | "onCloseAutoFocus">) {
  const [open, setOpen] = useState(false);
  return (
    <>
      <button type="button" onClick={() => setOpen(true)}>
        Add frames
      </button>
      <AddReviewFrames
        {...props}
        open={open}
        onOpenChange={(next) => {
          setOpen(next);
          props.onOpenChange(next);
        }}
        onCloseAutoFocus={(event) => event.preventDefault()}
      />
    </>
  );
}
const choose = (label: string, option: string | RegExp) => {
  fireEvent.keyDown(screen.getByLabelText(label), { key: "Enter" });
  fireEvent.keyDown(screen.getByRole("option", { name: option }), { key: "Enter" });
};
const setup = (create = vi.fn().mockImplementation(async (_model: string, id: string) => frame(id))) => {
  const onAdded = vi.fn(),
    onOpenChange = vi.fn();
  const view = render(
    <Screen
      apiClient={{ createTrainingReviewFrame: create } as unknown as ApiClient}
      modelKey="yolov5_rarespot"
      ownerScope="import-owner"
      resources={resources}
      frames={[]}
      onAdded={onAdded}
      onOpenChange={onOpenChange}
    />,
  );
  fireEvent.click(screen.getByRole("button", { name: "Add frames" }));
  fireEvent.click(screen.getByRole("button", { name: "Select visible" }));
  return { ...view, create, onAdded, onOpenChange };
};
beforeAll(() => {
  // jsdom lays nothing out, so it has nothing to scroll.
  Element.prototype.scrollIntoView ??= vi.fn();
});
afterEach(cleanup);

describe("survey frame import", () => {
  it("reuses an owned prediction resource for each selected image and reports confirmed frames", async () => {
    const { create, onAdded } = setup();
    choose("Starting annotations", "Predictions in Resources");
    choose("Prediction file", /^predictions\.json/);
    fireEvent.click(screen.getByRole("button", { name: "Add 2 frames" }));
    await waitFor(() => expect(onAdded).toHaveBeenCalledWith([frame("a"), frame("b")]));
    expect(create.mock.calls).toEqual([
      ["yolov5_rarespot", "a", [], "p"],
      ["yolov5_rarespot", "b", [], "p"],
    ]);
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });
  it("keeps successful imports and retries only the unconfirmed source", async () => {
    const create = vi
      .fn()
      .mockResolvedValueOnce(frame("a"))
      .mockRejectedValueOnce(new TypeError("Connection interrupted"))
      .mockResolvedValueOnce(frame("b"));
    const { onAdded } = setup(create);
    fireEvent.click(screen.getByRole("button", { name: "Add 2 frames" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("1 added · 1 needs another try");
    expect(onAdded).toHaveBeenCalledWith([frame("a")]);
    expect(screen.getByRole("checkbox", { name: "survey-a.JPG" })).not.toBeChecked();
    expect(screen.getByRole("checkbox", { name: "survey-b.JPG" })).toBeChecked();
    fireEvent.click(screen.getByRole("button", { name: "Add 1 frame" }));
    await waitFor(() => expect(onAdded).toHaveBeenLastCalledWith([frame("b")]));
    expect(create.mock.calls.map((call) => call[1])).toEqual(["a", "b", "b"]);
  });
  it("gives the focus back to the button after an import that failed", async () => {
    let refuse!: (cause: Error) => void;
    const create = vi.fn(() => new Promise<ReviewFrame>((_resolve, reject) => (refuse = reject)));
    setup(create);
    fireEvent.click(screen.getByRole("checkbox", { name: "survey-a.JPG" }));
    const add = screen.getByRole("button", { name: "Add 1 frame" });
    add.focus();
    fireEvent.click(add);
    await waitFor(() => expect(create).toHaveBeenCalledOnce());
    expect(add).toBeDisabled();
    // What a browser does when the focused button goes off inside a dialog.
    screen.getByRole("dialog").focus();
    await act(async () => refuse(new TypeError("Connection interrupted")));
    expect(screen.getByRole("alert")).toBeInTheDocument();
    expect(add).toHaveFocus();
  });
  it("rejects an unbound local boxes file before importing multiple images", async () => {
    const { create } = setup();
    choose("Starting annotations", "Upload predictions JSON");
    const file = new File(['{"boxes":[]}'], "boxes.json", { type: "application/json" });
    Object.defineProperty(file, "text", { value: async () => '{"boxes":[]}' });
    fireEvent.change(screen.getByLabelText("Predictions JSON"), { target: { files: [file] } });
    fireEvent.click(screen.getByRole("button", { name: "Add 2 frames" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("identifies each source");
    expect(create).not.toHaveBeenCalled();
  });
  it("waits for the current import at sign-out and stops a batch after its workspace unmounts", async () => {
    let resolve!: (result: ReviewFrame) => void;
    const create = vi.fn().mockImplementation(
      () =>
        new Promise<ReviewFrame>((done) => {
          resolve = done;
        }),
    );
    const { unmount, onAdded } = setup(create);
    fireEvent.click(screen.getByRole("button", { name: "Add 2 frames" }));
    const departed = vi.fn();
    const departure = settleTrainingReviewBeforeDeparture("import-owner").then(departed);
    await act(async () => {
      await Promise.resolve();
    });
    expect(departed).not.toHaveBeenCalled();
    unmount();
    await act(async () => {
      resolve(frame("a"));
      await departure;
    });
    expect(create).toHaveBeenCalledTimes(1);
    expect(onAdded).not.toHaveBeenCalled();
    expect(departed).toHaveBeenCalledOnce();
  });
});
