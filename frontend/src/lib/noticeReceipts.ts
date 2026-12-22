import { useCallback, useState } from "react";

/** One receipt per person and notice, kept under the key every release has used. */
export const NOTICE_RECEIPTS_STORAGE_KEY = "bisque.frontend.oneTimeNotices.v1";

type NoticeReceipts = Record<string, true>;

const receiptKey = (audienceId: string, noticeId: string): string =>
  `${audienceId.trim() || "signed-in-user"}:${noticeId}`;

const readReceipts = (): NoticeReceipts => {
  try {
    const stored: unknown = JSON.parse(
      window.localStorage.getItem(NOTICE_RECEIPTS_STORAGE_KEY) ?? "{}"
    );
    return stored && typeof stored === "object" && !Array.isArray(stored)
      ? (stored as NoticeReceipts)
      : {};
  } catch {
    return {};
  }
};

/** Whether this person has answered a notice, and how to record that they have. */
export function useNoticeReceipt(noticeId: string, audienceId: string): [boolean, () => void] {
  const key = receiptKey(audienceId, noticeId);
  const [receipts, setReceipts] = useState(readReceipts);

  const markSeen = useCallback(() => {
    // Read again before writing: another tab may have added a receipt since.
    const next: NoticeReceipts = { ...readReceipts(), [key]: true };
    try {
      // Written at once, because what the person chose may unmount the notice.
      window.localStorage.setItem(NOTICE_RECEIPTS_STORAGE_KEY, JSON.stringify(next));
    } catch {
      // Storage is blocked. The notice still closes for this visit.
    }
    setReceipts(next);
  }, [key]);

  return [receipts[key] === true, markSeen];
}
