import { act, renderHook } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import type { UploadProgressEvent } from "@/lib/api";

import { useComposerUploads } from "./useComposerUploads";

const file = (size: number) => new File([new Uint8Array(size)], `${size}.bin`);
const sent = (id: string, bytesVerified: number) => ({ id, bytesVerified }) as UploadProgressEvent;

describe("useComposerUploads", () => {
  it("adds the files of one message up to one percentage", () => {
    const { result } = renderHook(() => useComposerUploads());
    let track!: ReturnType<typeof result.current.trackUpload>;
    act(() => {
      track = result.current.trackUpload("a", [file(300), file(100)]);
    });
    expect(result.current.uploads).toEqual({ a: 0 });
    act(() => track.onProgress(sent("one", 100)));
    expect(result.current.uploads).toEqual({ a: 25 });
    act(() => track.onProgress(sent("two", 100)));
    // Each event carries a file's running total, not what is new since the last one.
    act(() => track.onProgress(sent("one", 300)));
    expect(result.current.uploads).toEqual({ a: 100 });
    act(() => track.finish());
    expect(result.current.uploads).toEqual({});
  });

  it("keeps two conversations apart", () => {
    const { result } = renderHook(() => useComposerUploads());
    let first!: ReturnType<typeof result.current.trackUpload>;
    let second!: ReturnType<typeof result.current.trackUpload>;
    act(() => {
      first = result.current.trackUpload("a", [file(100)]);
      second = result.current.trackUpload("b", [file(100)]);
    });
    act(() => first.onProgress(sent("one", 40)));
    act(() => second.finish());
    expect(result.current.uploads).toEqual({ a: 40 });
  });

  it("does not draw again for a chunk that moves no number, and never passes the end", () => {
    const { result } = renderHook(() => useComposerUploads());
    let track!: ReturnType<typeof result.current.trackUpload>;
    act(() => {
      track = result.current.trackUpload("a", [file(10_000)]);
    });
    act(() => track.onProgress(sent("one", 500)));
    const before = result.current.uploads;
    act(() => track.onProgress(sent("one", 510)));
    expect(result.current.uploads).toBe(before);
    act(() => track.onProgress(sent("one", 20_000)));
    expect(result.current.uploads).toEqual({ a: 100 });
    act(() => {
      result.current.trackUpload("empty", [file(0)]).onProgress(sent("none", 0));
    });
    expect(result.current.uploads.empty).toBe(0);
  });
});
