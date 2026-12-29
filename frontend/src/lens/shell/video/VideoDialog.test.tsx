import { act, fireEvent, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { downloadBlob } from "@/components/viewer/captureView";
import type { LensState } from "../../model/state";
import type { Plan } from "../../model/video";
import { CELLS, renderInLens, SCAN, sessionFor, type FileLike } from "../../testing";
import { choose, click, enter, field, marked, namesOf } from "../panel/testing";
import { film } from "./film";
import { VideoDialog, type VideoDialogProps } from "./VideoDialog";

vi.mock("./film", () => ({ film: vi.fn() }));
vi.mock("@/components/viewer/captureView", async (original) => ({
  ...(await original<object>()),
  downloadBlob: vi.fn(),
}));

/** The video that is being made, and what it leads to. */
let making: {
  plan: Plan;
  signal: AbortSignal;
  onPicture: (count: number) => void;
  finish: (video: Blob) => void;
  fail: (error: Error) => void;
};
beforeEach(() => {
  vi.mocked(film).mockImplementation((_session, _stage, plan, signal, onPicture) => {
    return new Promise((finish, fail) => {
      making = { plan, signal, onPicture, finish, fail };
      signal.addEventListener("abort", () => fail(signal.reason));
    });
  });
});
afterEach(() => vi.clearAllMocks());

const open = (
  like: FileLike,
  change: Partial<LensState> = {},
  course: VideoDialogProps["course"] = null,
) => {
  const { session } = sessionFor(like, change);
  const onClose = vi.fn();
  const stage = document.createElement("div");
  const dialog = <VideoDialog name="cells.czi" stage={stage} course={course} onClose={onClose} />;
  return { session, onClose, ...renderInLens(dialog, session) };
};
const saves = () => click("button", "Save video");
const length = () => screen.getByText(/ · /).textContent;

describe("what is chosen", () => {
  it("is what moves, and at first what was playing", () => {
    const { unmount } = open(CELLS, {}, "time");
    expect(namesOf("radio")).toEqual(["Slice", "Time"]);
    expect(marked("What moves")).toEqual(["Time"]);
    unmount();
    open(CELLS, { view: "volume" });
    expect(marked("What moves")).toEqual(["Time"]);
    click("radio", "Turn");
    expect(length()).toBe("One turn · 8 s");
    expect(namesOf("textbox")).toEqual([]);
    expect(namesOf("combobox")).toEqual([]);
  });

  it("is nothing where only one thing can move", () => {
    const { unmount } = open(SCAN);
    expect(namesOf("radio")).toEqual([]);
    expect(length()).toBe("40 slices · 4 s");
    unmount();
    open(SCAN, { view: "volume" });
    expect(namesOf("radio")).toEqual([]);
    expect(length()).toBe("One turn · 8 s");
  });

  it("is from where to where. The other end goes along, and none leaves the file", () => {
    open(CELLS);
    enter("From", "30");
    expect(length()).toBe("67 slices · 6.7 s");
    enter("To", "20");
    expect(field("From")).toHaveValue("20");
    expect(length()).toBe("1 slice · 0.1 s");
    enter("To", "999");
    expect(field("To")).toHaveValue("96");
    enter("From", "0");
    expect(field("From")).toHaveValue("1");
    enter("From", "x");
    expect(field("From")).toHaveValue("1");
  });

  it("has room for the longest number, so that none is cut off", () => {
    open({ ...CELLS, times: 12_000 }, {}, "time");
    expect([field("From"), field("To")].map(({ style }) => style.width)).toEqual(["5ch", "5ch"]);
  });

  it("is how fast it goes, which has nothing to do with the speed of the button that plays", () => {
    const { session } = open(CELLS, { speed: 5 });
    expect(length()).toBe("96 slices · 19 s");
    choose("Speed", "20 per second");
    expect(length()).toBe("96 slices · 4.8 s");
    expect(session.state.get().speed).toBe(5);
    saves();
    expect(making.plan).toMatchObject({ course: 2, first: 0, last: 95, rate: 20 });
  });
});

describe("while a video is made", () => {
  it("only its progress is there, and a way to stop it", () => {
    open(CELLS);
    saves();
    act(() => making.onPicture(43));
    expect(screen.getByRole("progressbar", { name: "Picture 44 of 96" })).toHaveAttribute(
      "aria-valuenow",
      "43",
    );
    expect(namesOf("textbox")).toEqual([]);
  });

  it("the button that began it stays in its place, so that a double click does not cancel", () => {
    const { onClose } = open(CELLS);
    const before = namesOf("button");
    saves();
    expect(namesOf("button")).toEqual(before);
    const button = screen.getByRole("button", { name: "Save video" });
    expect(button).toHaveAttribute("aria-disabled", "true");
    saves();
    expect(film).toHaveBeenCalledOnce();
    expect(onClose).not.toHaveBeenCalled();
  });

  it("a press beside the dialog does not throw it away", () => {
    const { onClose } = open(CELLS);
    saves();
    fireEvent.pointerDown(document.body);
    fireEvent.click(document.body);
    expect(onClose).not.toHaveBeenCalled();
    expect(making.signal.aborted).toBe(false);
  });

  it("it stops when the dialog goes", async () => {
    const { onClose, unmount } = open(CELLS);
    saves();
    click("button", "Cancel");
    expect(onClose).toHaveBeenCalledOnce();
    await act(async () => unmount());
    expect(making.signal.aborted).toBe(true);
    expect(downloadBlob).not.toHaveBeenCalled();
  });
});

it("is saved under the name of the file and of what it shows, and the dialog is gone", async () => {
  const { said, onClose } = open(CELLS, { time: 3 });
  enter("From", "11");
  saves();
  const video = new Blob(["video"]);
  await act(async () => making.finish(video));
  expect(downloadBlob).toHaveBeenCalledExactlyOnceWith(video, "cells-xy-11-96-time-4.mp4");
  expect(said).toEqual(["Saved"]);
  expect(onClose).toHaveBeenCalledOnce();
});

it("says when it could not be made, keeps what was chosen, and tries again", async () => {
  const { onClose } = open(CELLS);
  enter("From", "11");
  saves();
  await act(async () => making.fail(new Error("no encoder")));
  expect(screen.getByText("The video couldn’t be made")).toBeInTheDocument();
  expect(field("From")).toHaveValue("11");
  expect(onClose).not.toHaveBeenCalled();
  click("button", "Try again");
  expect(making.plan).toMatchObject({ first: 10, last: 95 });
  expect(screen.queryByText("The video couldn’t be made")).not.toBeInTheDocument();
});
