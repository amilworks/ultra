import { ApiError } from "@/lib/api";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { ApiClient } from "@/lib/api";
import type { ReviewFrame, ReviewReceipt, ReviewUpdate } from "@/features/training/review";
import {
  clearTrainingReviewRecovery,
  readPendingReview,
  retainPendingReview,
} from "@/features/training/reviewRecovery";
import { ReviewWorkspace } from "./ReviewWorkspace";

const fixture = (): ReviewFrame => ({
  frame_id: "frame-a",
  model_key: "yolov5_rarespot",
  resource_id: "resource-a",
  source_name: "survey.JPG",
  source_sha256: "a".repeat(64),
  width: 512,
  height: 512,
  provenance: "Imported proposals",
  status: "draft",
  revision: 1,
  created_at: "2026-11-13",
  updated_at: "2026-11-13",
  proposals: [{ id: "dog", class_name: "prairie_dog", box: { x: 10, y: 20, width: 30, height: 40 } }],
  annotations: [],
});
const mount = (api: object, scope = "owner-a") =>
  render(
    <ReviewWorkspace
      apiClient={api as ApiClient}
      ownerScope={scope}
      active
      resources={[]}
      resourcesLoading={false}
      resourcesError={null}
      onCompletedChange={vi.fn()}
      onOpenTraining={vi.fn()}
    />,
  );
const mockApi = (frame: ReviewFrame) => ({
  listTrainingReviewFrames: vi
    .fn()
    .mockResolvedValue({ owner_id: "owner-a", frames: [frame], has_more: false, offset: 0 }),
  trainingReviewImageUrl: () => "/image.jpg",
  resourceThumbnailUrl: () => "/thumb.jpg",
  trainingReviewLabelsUrl: () => "/labels.xml",
  updateTrainingReviewFrame: vi.fn(),
});
const ready = async (container: HTMLElement) => {
  await screen.findByText("Is this a prairie dog?");
  fireEvent.load(container.querySelector("svg image")!);
};

describe("review workspace", () => {
  beforeEach(() => localStorage.clear());
  afterEach(cleanup);
  it("waits for a receipt, keeps rejection local to its proposal, and restores keyboard focus", async () => {
    const frame = fixture(),
      api = mockApi(frame);
    let resolve!: (receipt: ReviewReceipt) => void;
    api.updateTrainingReviewFrame.mockImplementation(
      () =>
        new Promise<ReviewReceipt>((r) => {
          resolve = r;
        }),
    );
    const { container } = mount(api);
    await ready(container);
    fireEvent.click(screen.getByRole("button", { name: /^No/ }));
    expect(screen.getByRole("button", { name: /^No/ })).toBeDisabled();
    expect(screen.getByText("Is this a prairie dog?")).toBeInTheDocument();
    const request = api.updateTrainingReviewFrame.mock.calls[0][2] as ReviewUpdate;
    expect(request.status).toBe("draft");
    expect(request.annotations[0].decision).toBe("rejected");
    await act(async () =>
      resolve({
        mutation_id: request.mutation_id,
        frame: { ...frame, annotations: request.annotations, revision: 2 },
      }),
    );
    expect(await screen.findByText("Check the full source frame")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Complete frame" })).toBeDisabled();
    expect(document.activeElement).toBe(container.querySelector(".training-review"));
    expect(readPendingReview("owner-a")).toBeNull();
  });
  it("retries an uncertain save after remount using the original mutation identity", async () => {
    const frame = fixture(),
      api = mockApi(frame);
    api.updateTrainingReviewFrame.mockRejectedValueOnce(new TypeError("Network interrupted"));
    const view = mount(api);
    await ready(view.container);
    fireEvent.click(screen.getByRole("button", { name: /Yes, correct/ }));
    await screen.findByRole("button", { name: "Retry save" });
    const request = api.updateTrainingReviewFrame.mock.calls[0][2] as ReviewUpdate;
    view.unmount();
    api.updateTrainingReviewFrame.mockImplementation(
      async (_model: string, _id: string, attempt: ReviewUpdate) => ({
        mutation_id: attempt.mutation_id,
        frame: { ...frame, annotations: attempt.annotations, revision: 2 },
      }),
    );
    mount(api);
    fireEvent.click(await screen.findByRole("button", { name: "Retry save" }));
    await waitFor(() => expect(api.updateTrainingReviewFrame).toHaveBeenCalledTimes(2));
    expect(api.updateTrainingReviewFrame.mock.calls[1][2]).toEqual(request);
    await waitFor(() => expect(readPendingReview("owner-a")).toBeNull());
    expect(await screen.findByText("Check the full source frame")).toBeInTheDocument();
  });
  it("does not enable image decisions when the source image fails", async () => {
    const api = mockApi(fixture()),
      { container } = mount(api);
    await screen.findByText("Is this a prairie dog?");
    fireEvent.error(container.querySelector("svg image")!);
    expect(screen.getByRole("button", { name: /Yes, correct/ })).toBeDisabled();
    fireEvent.keyDown(container.querySelector(".training-review")!, { key: "y" });
    expect(api.updateTrainingReviewFrame).not.toHaveBeenCalled();
  });
  it("keeps a late save receipt out of a newly mounted account", async () => {
    const frame = fixture(),
      api = mockApi(frame);
    let resolve!: (receipt: ReviewReceipt) => void;
    api.updateTrainingReviewFrame.mockImplementation(
      () =>
        new Promise<ReviewReceipt>((r) => {
          resolve = r;
        }),
    );
    const first = mount(api);
    await ready(first.container);
    fireEvent.click(screen.getByRole("button", { name: /Yes, correct/ }));
    const request = api.updateTrainingReviewFrame.mock.calls[0][2] as ReviewUpdate;
    first.unmount();
    const other = mockApi({ ...fixture(), frame_id: "frame-b", source_name: "another-account.JPG" });
    other.listTrainingReviewFrames.mockResolvedValue({
      owner_id: "owner-b",
      frames: [{ ...fixture(), frame_id: "frame-b", source_name: "another-account.JPG" }],
      has_more: false,
      offset: 0,
    });
    mount(other, "owner-b");
    await screen.findByText("another-account.JPG");
    await act(async () =>
      resolve({
        mutation_id: request.mutation_id,
        frame: { ...frame, annotations: request.annotations, revision: 2 },
      }),
    );
    expect(screen.getByText("another-account.JPG")).toBeInTheDocument();
    expect(screen.getByText("Is this a prairie dog?")).toBeInTheDocument();
    expect(readPendingReview("owner-b")).toBeNull();
    expect(other.updateTrainingReviewFrame).not.toHaveBeenCalled();
  });
  it("never offers to save a conflicting edit on the next source", async () => {
    const original = fixture(),
      api = mockApi(original);
    const replacement = {
      ...fixture(),
      frame_id: "b",
      source_name: "other.jpg",
      source_sha256: "b".repeat(64),
    };
    const view = mount(api);
    await ready(view.container);
    fireEvent.keyDown(document.body, { key: "b" });
    const cancel = screen.getByRole("button", { name: /Cancel/ });
    fireEvent.keyDown(cancel, { key: "Enter" });
    expect(api.updateTrainingReviewFrame).not.toHaveBeenCalled();
    api.listTrainingReviewFrames.mockResolvedValue({
      owner_id: "owner-a",
      frames: [replacement],
      has_more: false,
      offset: 0,
    });
    api.updateTrainingReviewFrame.mockRejectedValueOnce(new ApiError("Conflict", 409, {}));
    fireEvent.click(screen.getByRole("button", { name: /Save correction/ }));
    await screen.findByText("other.jpg");
    expect(screen.queryByRole("button", { name: /Save correction/ })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Compare my edit/ })).not.toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Download unsaved edit/ })).toHaveAttribute("download");
    expect(api.updateTrainingReviewFrame).toHaveBeenCalledTimes(1);
    expect(api.updateTrainingReviewFrame.mock.calls[0][1]).toBe(original.frame_id);
  });
  it("keeps accepted source geometry visible when returning for the final image check", async () => {
    const f = fixture();
    f.annotations = [{ ...f.proposals[0], decision: "accepted" }];
    const view = mount(mockApi(f));
    await screen.findByText("Check the full source frame");
    expect(view.container.querySelectorAll("svg rect.training-review-box")).toHaveLength(1);
    expect(screen.getByRole("button", { name: "Full frame" })).toHaveAttribute("aria-pressed", "true");
  });
  it("keeps a decision refused with 401 for a retry after signing in again", async () => {
    const frame = fixture(),
      api = mockApi(frame);
    api.updateTrainingReviewFrame.mockRejectedValueOnce(new ApiError("Unauthorized", 401, {}));
    const view = mount(api);
    await ready(view.container);
    fireEvent.click(screen.getByRole("button", { name: /Yes, correct/ }));
    expect(await screen.findByText(/Reload this page and sign in again/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Retry save" })).toBeInTheDocument();
    const request = api.updateTrainingReviewFrame.mock.calls[0][2] as ReviewUpdate;
    expect(readPendingReview("owner-a")?.request).toEqual(request);
  });
  it("stops guarding unload once sign-out has discarded the unconfirmed copy", async () => {
    const frame = fixture(),
      api = mockApi(frame);
    api.updateTrainingReviewFrame.mockRejectedValueOnce(new TypeError("Network interrupted"));
    const view = mount(api);
    await ready(view.container);
    fireEvent.click(screen.getByRole("button", { name: /Yes, correct/ }));
    await screen.findByRole("button", { name: "Retry save" });
    const unload = () => {
      const event = new Event("beforeunload", { cancelable: true });
      window.dispatchEvent(event);
      return event.defaultPrevented;
    };
    expect(unload()).toBe(true);
    clearTrainingReviewRecovery("owner-a");
    expect(unload()).toBe(false);
  });
  it("discards an unconfirmed decision only after confirmation, offering a download first", async () => {
    const frame = fixture(),
      api = mockApi(frame);
    api.updateTrainingReviewFrame.mockRejectedValue(new Error("The save response could not be verified."));
    const view = mount(api);
    await ready(view.container);
    fireEvent.click(screen.getByRole("button", { name: /^No/ }));
    fireEvent.click(await screen.findByRole("button", { name: "Discard this decision" }));
    const dialog = await screen.findByRole("alertdialog");
    expect(dialog).toHaveTextContent("Discard this decision?");
    expect(screen.getByRole("link", { name: /Download a copy/ })).toHaveAttribute("download");
    expect(readPendingReview("owner-a")).not.toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Discard decision" }));
    await waitFor(() => expect(readPendingReview("owner-a")).toBeNull());
    await waitFor(() => expect(api.listTrainingReviewFrames).toHaveBeenCalledTimes(2));
    expect(screen.queryByRole("button", { name: "Retry save" })).not.toBeInTheDocument();
    expect(await screen.findByText("Is this a prairie dog?")).toBeInTheDocument();
  });
  it("lets the reviewer discard an unreadable recovery copy instead of failing every load", async () => {
    localStorage.setItem("ultra.training-review.pending.v1:owner-a", "{corrupt");
    const api = mockApi(fixture());
    mount(api);
    expect(await screen.findByText(/can’t be read/)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Download saved decision" })).toHaveAttribute("download");
    expect(screen.getByRole("button", { name: /^No/ })).toBeDisabled();
    fireEvent.click(screen.getByRole("button", { name: "Discard saved decision" }));
    fireEvent.click(await screen.findByRole("button", { name: "Discard decision" }));
    await waitFor(() => expect(localStorage.getItem("ultra.training-review.pending.v1:owner-a")).toBeNull());
    await waitFor(() => expect(screen.queryByText(/can’t be read/)).not.toBeInTheDocument());
    expect(screen.getByText("Is this a prairie dog?")).toBeInTheDocument();
  });
  it("discards only the recovery copy the banner showed, keeping a newer save from another tab", async () => {
    localStorage.setItem("ultra.training-review.pending.v1:owner-a", "{corrupt");
    const api = mockApi(fixture());
    mount(api);
    expect(await screen.findByText(/can’t be read/)).toBeInTheDocument();
    // Another tab discards the unreadable copy, then keeps a new unconfirmed save.
    localStorage.removeItem("ultra.training-review.pending.v1:owner-a");
    retainPendingReview("owner-a", {
      ownerId: "owner-a",
      frame: fixture(),
      request: {
        mutation_id: "other-tab",
        expected_revision: 1,
        annotations: [],
        status: "draft",
        full_frame_reviewed: false,
      },
    });
    fireEvent.click(screen.getByRole("button", { name: "Discard saved decision" }));
    fireEvent.click(await screen.findByRole("button", { name: "Discard decision" }));
    await waitFor(() => expect(api.listTrainingReviewFrames).toHaveBeenCalledTimes(2));
    expect(readPendingReview("owner-a")?.request.mutation_id).toBe("other-tab");
    expect(await screen.findByRole("button", { name: "Retry save" })).toBeInTheDocument();
    expect(screen.queryByText(/can’t be read/)).not.toBeInTheDocument();
  });
  it("keeps a refused decision downloadable when no draft remains to compare", async () => {
    const frame = fixture(),
      api = mockApi(frame);
    api.updateTrainingReviewFrame.mockRejectedValueOnce(new ApiError("Conflict", 409, {}));
    const view = mount(api);
    await ready(view.container);
    fireEvent.click(screen.getByRole("button", { name: /Yes, correct/ }));
    // A 409 can also answer a decision that was applied and then superseded.
    expect(await screen.findByText(/changed since this decision/)).toBeInTheDocument();
    expect(screen.queryByText(/was not applied/)).not.toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Download unsaved decision" })).toHaveAttribute("download");
    expect(readPendingReview("owner-a")).toBeNull();
  });
  it("names the specific recovery problem when another tab holds an unconfirmed save", async () => {
    const frame = fixture(),
      api = mockApi(frame);
    const view = mount(api);
    await ready(view.container);
    retainPendingReview("owner-a", {
      ownerId: "owner-a",
      frame,
      request: {
        mutation_id: "other-tab",
        expected_revision: 1,
        annotations: [],
        status: "draft",
        full_frame_reviewed: false,
      },
    });
    fireEvent.click(screen.getByRole("button", { name: /Yes, correct/ }));
    expect(await screen.findByText(/Another tab has an unconfirmed/)).toBeInTheDocument();
    expect(api.updateTrainingReviewFrame).not.toHaveBeenCalled();
    expect(readPendingReview("owner-a")?.request.mutation_id).toBe("other-tab");
  });
  it("cancels an edit with Escape from the coordinate fields and hides shortcut glyphs from names", async () => {
    const api = mockApi(fixture()),
      view = mount(api);
    await ready(view.container);
    expect(screen.getByRole("button", { name: "Yes, correct" })).toHaveAttribute("aria-keyshortcuts", "Y");
    fireEvent.keyDown(document.body, { key: "b" });
    const x = screen.getByLabelText(/^X/);
    expect(x).toHaveAttribute("step", "any");
    x.focus();
    fireEvent.keyDown(x, { key: "Escape" });
    expect(screen.queryByRole("button", { name: /Save correction/ })).not.toBeInTheDocument();
    expect(screen.getByText("Is this a prairie dog?")).toBeInTheDocument();
  });
});
