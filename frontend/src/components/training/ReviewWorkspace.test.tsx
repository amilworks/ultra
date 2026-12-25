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
// A file name is cut in the middle, so it is two pieces of text inside one element.
const fileName = (name: string) => (_: string, element: Element | null) =>
  element?.getAttribute("data-slot") === "middle-truncate" && element.textContent === name;
/** A browser takes the focus from a button that goes off. jsdom leaves it there, so this does it. */
const loseFocus = () => {
  const elsewhere = document.body.appendChild(document.createElement("button"));
  elsewhere.focus();
  elsewhere.remove();
};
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
    await screen.findByRole("button", { name: "Try again" });
    const request = api.updateTrainingReviewFrame.mock.calls[0][2] as ReviewUpdate;
    view.unmount();
    api.updateTrainingReviewFrame.mockImplementation(
      async (_model: string, _id: string, attempt: ReviewUpdate) => ({
        mutation_id: attempt.mutation_id,
        frame: { ...frame, annotations: attempt.annotations, revision: 2 },
      }),
    );
    mount(api);
    fireEvent.click(await screen.findByRole("button", { name: "Try again" }));
    await waitFor(() => expect(api.updateTrainingReviewFrame).toHaveBeenCalledTimes(2));
    expect(api.updateTrainingReviewFrame.mock.calls[1][2]).toEqual(request);
    await waitFor(() => expect(readPendingReview("owner-a")).toBeNull());
    expect(await screen.findByText("Check the full source frame")).toBeInTheDocument();
  });
  it("comes back to the box an unconfirmed decision left open", async () => {
    const frame = fixture();
    frame.proposals.push({ ...frame.proposals[0], id: "burrow", class_name: "burrow" });
    const annotations = [{ ...frame.proposals[0], decision: "accepted" as const }];
    retainPendingReview("owner-a", {
      ownerId: "owner-a",
      frame,
      request: {
        mutation_id: "unsent",
        expected_revision: 1,
        annotations,
        status: "draft",
        full_frame_reviewed: false,
      },
    });
    const { container } = mount(mockApi(frame));
    expect(await screen.findByRole("button", { name: "Try again" })).toBeInTheDocument();
    expect(screen.getByText("Is this a prairie dog?")).toBeInTheDocument();
    expect(screen.queryByText("Check the full source frame")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Discard this decision" }));
    fireEvent.click(await screen.findByRole("button", { name: "Discard decision" }));
    await waitFor(() => expect(screen.queryByRole("alert")).not.toBeInTheDocument());
    expect(screen.getByText("Is this a prairie dog?")).toBeInTheDocument();
    await waitFor(() => expect(container.querySelector(".training-review")).toHaveFocus());
  });
  it("comes back to a box that was put off when its new answer isn't confirmed", async () => {
    const frame = fixture();
    const [dog] = frame.proposals;
    frame.annotations = [{ ...dog, decision: "deferred" }];
    retainPendingReview("owner-a", {
      ownerId: "owner-a",
      frame,
      request: {
        mutation_id: "unsent",
        expected_revision: 1,
        annotations: [{ ...dog, decision: "accepted" }],
        status: "draft",
        full_frame_reviewed: false,
      },
    });
    const first = mount(mockApi(frame));
    expect(await screen.findByText("Is this a prairie dog?")).toBeInTheDocument();
    first.unmount();

    // The server had it after all, so the next step is what is left of the frame.
    mount(mockApi({ ...frame, revision: 2, annotations: [{ ...dog, decision: "accepted" }] }));
    expect(await screen.findByText("Check the full source frame")).toBeInTheDocument();
  });
  it("leaves the focus in a field somewhere else when a save is through, so no letter there decides", async () => {
    const frame = fixture(),
      api = mockApi(frame);
    frame.proposals.push({ ...frame.proposals[0], id: "burrow", class_name: "burrow" });
    let confirm!: () => void;
    api.updateTrainingReviewFrame.mockImplementation(
      (_model: string, _id: string, attempt: ReviewUpdate) =>
        new Promise((resolve) => {
          confirm = () =>
            resolve({
              mutation_id: attempt.mutation_id,
              frame: { ...frame, annotations: attempt.annotations, revision: 2 },
            });
        }),
    );
    const { container } = mount(api);
    await ready(container);
    fireEvent.keyDown(document.body, { key: "y" });
    const search = document.body.appendChild(document.createElement("input"));
    try {
      search.focus();
      await act(async () => confirm());
      expect(await screen.findByText("Is this a burrow?")).toBeInTheDocument();
      expect(search).toHaveFocus();
    } finally {
      search.remove();
    }
  });
  it("gives the focus back after a refused decision, and lets the refusal be put away", async () => {
    const api = mockApi(fixture());
    let refuse!: (cause: Error) => void;
    api.updateTrainingReviewFrame.mockImplementation(
      () => new Promise((_resolve, reject) => (refuse = reject)),
    );
    const { container } = mount(api);
    await ready(container);
    const yes = screen.getByRole("button", { name: "Yes, correct" });
    yes.focus();
    fireEvent.click(yes);
    loseFocus();
    await act(async () => refuse(new ApiError("Box is outside the image", 422, {})));
    expect(screen.getByRole("alert")).toHaveTextContent("Ultra couldn’t save this decision");
    expect(yes).toHaveFocus();

    const dismiss = screen.getByRole("button", { name: "Dismiss" });
    dismiss.focus();
    fireEvent.click(dismiss);
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(container.querySelector(".training-review")).toHaveFocus();
  });
  it("puts the focus on Try again when a decision isn't confirmed", async () => {
    const api = mockApi(fixture());
    let refuse!: (cause: Error) => void;
    api.updateTrainingReviewFrame.mockImplementation(
      () => new Promise((_resolve, reject) => (refuse = reject)),
    );
    const { container } = mount(api);
    await ready(container);
    const yes = screen.getByRole("button", { name: "Yes, correct" });
    yes.focus();
    fireEvent.click(yes);
    loseFocus();
    await act(async () => refuse(new TypeError("Network interrupted")));
    const again = screen.getByRole("button", { name: "Try again" });
    expect(again).toHaveFocus();
    // It leaves while it runs, and a new one comes with the next problem.
    fireEvent.click(again);
    expect(again).not.toBeInTheDocument();
    await act(async () => refuse(new TypeError("Network interrupted")));
    expect(screen.getByRole("button", { name: "Try again" })).toHaveFocus();
  });
  it("keeps the focus on Refresh while the images load again", async () => {
    const api = mockApi(fixture());
    const { container } = mount(api);
    await ready(container);
    const page = await api.listTrainingReviewFrames();
    let answer!: (value: typeof page) => void;
    api.listTrainingReviewFrames.mockImplementation(() => new Promise((resolve) => (answer = resolve)));
    const refresh = screen.getByRole("button", { name: "Refresh review pool" });
    refresh.focus();
    fireEvent.click(refresh);
    expect(refresh).toBeDisabled();
    loseFocus();
    await act(async () => answer(page));
    expect(refresh).toHaveFocus();
  });
  it("groups the thousands, and goes on from the first image that Show more brought", async () => {
    const many = Array.from({ length: 1000 }, (_, i) => ({
      ...fixture(),
      frame_id: `frame-${i}`,
      source_name: `survey-${i}.JPG`,
    }));
    const api = mockApi(fixture());
    api.listTrainingReviewFrames.mockResolvedValue({
      owner_id: "owner-a",
      // The first one of the next page still waits for its suggestions, so it can't be opened.
      active_version: "newer",
      frames: many.slice(0, 30).map((frame, i) =>
        i === 24
          ? {
              ...frame,
              suggestion: {
                version_id: "older",
                weights_sha256: "b".repeat(64),
                phash: "0".repeat(16),
                revision: 1,
                job_id: "j",
              },
            }
          : frame,
      ),
      has_more: false,
      offset: 0,
    });
    const first = mount(api);
    await ready(first.container);
    fireEvent.click(screen.getByRole("radio", { name: "All frames" }));
    const more = screen.getByRole("button", { name: "Show more frames" });
    more.focus();
    fireEvent.click(more);
    expect(more).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "survey-25.JPG, 0 of 1 checked" })).toHaveFocus();
    first.unmount();

    api.listTrainingReviewFrames.mockResolvedValue({
      owner_id: "owner-a",
      frames: many,
      has_more: false,
      offset: 0,
    });
    mount(api);
    expect(await screen.findByText("Is this a prairie dog?")).toBeInTheDocument();
    expect(screen.getByRole("progressbar").parentElement).toHaveTextContent("0 of 1,000");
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
    await screen.findByText(fileName("another-account.JPG"));
    await act(async () =>
      resolve({
        mutation_id: request.mutation_id,
        frame: { ...frame, annotations: request.annotations, revision: 2 },
      }),
    );
    expect(screen.getByText(fileName("another-account.JPG"))).toBeInTheDocument();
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
    const fullFrame = screen.getByRole("radio", { name: "Full frame" });
    expect(fullFrame).toBeChecked();
    // Pressing the choice that is already made keeps it.
    fireEvent.click(fullFrame);
    expect(fullFrame).toBeChecked();
  });
  it("keeps a decision refused with 401 for a retry after signing in again", async () => {
    const frame = fixture(),
      api = mockApi(frame);
    api.updateTrainingReviewFrame.mockRejectedValueOnce(new ApiError("Unauthorized", 401, {}));
    const view = mount(api);
    await ready(view.container);
    fireEvent.click(screen.getByRole("button", { name: /Yes, correct/ }));
    expect(await screen.findByText(/Reload this page and sign in again/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Try again" })).toBeInTheDocument();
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
    await screen.findByRole("button", { name: "Try again" });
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
    expect(screen.queryByRole("button", { name: "Try again" })).not.toBeInTheDocument();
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
    expect(await screen.findByRole("button", { name: "Try again" })).toBeInTheDocument();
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
    fireEvent.click(screen.getByRole("button", { name: "Edit box coordinates" }));
    const x = screen.getByLabelText(/^X/);
    expect(x).toHaveAttribute("step", "any");
    x.focus();
    fireEvent.keyDown(x, { key: "Escape" });
    expect(screen.queryByRole("button", { name: /Save correction/ })).not.toBeInTheDocument();
    expect(screen.getByText("Is this a prairie dog?")).toBeInTheDocument();
    // Cancel leaves the shortcuts working too.
    fireEvent.keyDown(document.body, { key: "b" });
    const cancel = screen.getByRole("button", { name: /Cancel/ });
    cancel.focus();
    fireEvent.click(cancel);
    expect(view.container.querySelector(".training-review")).toHaveFocus();
  });
  it("opens the full collection from the segment, and says how far each image is", async () => {
    const done = {
      ...fixture(),
      frame_id: "frame-b",
      source_name: "finished.JPG",
      status: "complete" as const,
      annotations: [{ ...fixture().proposals[0], decision: "accepted" as const }],
    };
    const api = mockApi(fixture());
    api.listTrainingReviewFrames.mockResolvedValue({
      owner_id: "owner-a",
      frames: [fixture(), done],
      has_more: false,
      offset: 0,
    });
    const view = mount(api);
    await ready(view.container);
    expect(screen.getByRole("progressbar", { name: "1 of 2 complete" })).toHaveAttribute("aria-valuenow", "1");
    fireEvent.click(screen.getByRole("radio", { name: "All frames" }));
    expect(screen.getByRole("radio", { name: "All frames" })).toHaveAttribute("data-state", "on");
    expect(screen.getByRole("button", { name: "survey.JPG, 0 of 1 checked" })).toBeInTheDocument();
    const tile = screen.getByRole("button", { name: "finished.JPG, complete" });
    tile.focus();
    fireEvent.click(tile);
    expect(screen.getByRole("heading", { name: "Frame reviewed" })).toBeInTheDocument();
    // The tile has left, and the shortcuts work from here.
    expect(view.container.querySelector(".training-review")).toHaveFocus();
  });
  it("starts an empty collection with one button, and gives it the focus back", async () => {
    const api = mockApi(fixture());
    api.listTrainingReviewFrames.mockResolvedValue({
      owner_id: "owner-a",
      frames: [],
      has_more: false,
      offset: 0,
    });
    mount(api);
    expect(await screen.findByRole("heading", { name: "Start with a survey image" })).toBeInTheDocument();
    const add = screen.getByRole("button", { name: "Add frames" });
    add.focus();
    fireEvent.click(add);
    expect(await screen.findByRole("dialog", { name: "Add survey frames" })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    await waitFor(() => expect(add).toHaveFocus());
  });
  it("says a failed load in its own words, folds the raw message and tries again", async () => {
    const api = mockApi(fixture());
    api.listTrainingReviewFrames.mockRejectedValueOnce(new Error("502 upstream closed"));
    mount(api);
    expect(await screen.findByRole("alert")).toHaveTextContent("Ultra couldn’t load your images");
    expect(screen.queryByText("502 upstream closed")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Details" }));
    expect(screen.getByText("502 upstream closed")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(await screen.findByText("Is this a prairie dog?")).toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });
  it("doesn’t say suggestions are on their way once finding them has failed", async () => {
    const waiting: ReviewFrame = {
      ...fixture(),
      proposals: [],
      suggestion: {
        version_id: "older",
        weights_sha256: "b".repeat(64),
        phash: "0".repeat(16),
        revision: 1,
        job_id: "",
      },
    };
    const api = {
      ...mockApi(waiting),
      suggestTrainingReviews: vi.fn().mockRejectedValue(new Error("down")),
    };
    api.listTrainingReviewFrames.mockResolvedValue({
      owner_id: "owner-a",
      frames: [waiting],
      has_more: false,
      offset: 0,
      active_version: "current",
    });
    mount(api);
    await screen.findByText(/Finding suggestions for 1 image/);
    expect(await screen.findByRole("alert")).toHaveTextContent("RareSpot couldn’t finish");
    expect(screen.queryByText(/Finding suggestions/)).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Try again" })).toBeInTheDocument();
  });
  it("keeps a picture that didn’t load away from a decision", async () => {
    const view = mount(mockApi(fixture()));
    await screen.findByText("Is this a prairie dog?");
    fireEvent.error(view.container.querySelector("svg image")!);
    expect(await screen.findByRole("alert")).toHaveTextContent("Ultra couldn’t load this image");
    expect(screen.getByRole("button", { name: "Yes, correct" })).toBeDisabled();
    expect(screen.queryByRole("button", { name: "Zoom in" })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    fireEvent.load(view.container.querySelector("svg image")!);
    expect(screen.getByRole("button", { name: "Yes, correct" })).toBeEnabled();
  });
});
