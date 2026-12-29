import { useState } from "react";

/** The first of several addresses of the same picture that can be shown. `onError` of the picture goes on to
 * the next one, and without an address there is no picture. */
export function useFirstPicture(addresses: readonly (string | null | undefined)[]): {
  src: string | undefined;
  onError: () => void;
} {
  const candidates = Array.from(
    new Set(addresses.map((value) => String(value ?? "").trim()).filter(Boolean))
  );
  const key = candidates.join("\u0000");
  const [failed, setFailed] = useState({ key, count: 0 });
  return {
    src: candidates[failed.key === key ? failed.count : 0],
    onError: () =>
      setFailed((current) => ({ key, count: current.key === key ? current.count + 1 : 1 })),
  };
}
