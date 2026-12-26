/** Says what is missing, but not before it takes long, and for a while what has happened. */
import type { Report } from "../engine/protocol";
import type { LensFile } from "../model/source";
import type { LensState } from "../model/state";
import { isCoarse, isEmpty, noticeAbout, PATIENCE_MS, type Notice } from "../model/words";
import { createStore, isAlike, type Store } from "../store";

/** So long it is said what has happened. That is enough to read it, and then its place is free. */
const NEWS_MS = 8000;

export class Notices {
  readonly notice: Store<Notice | null> = createStore<Notice | null>(null);
  /** What has happened. As long as it is said, what is missing waits. */
  private news: Notice | null = null;
  private newsSince: number | null = null;
  private preparing: { progress: number | null } | null = null;
  private emptySince: number | null = null;
  private coarseSince: number | null = null;
  /** Looks at the same again, because time has passed or something around it has changed. */
  private again = (): void => {};
  private timer = 0;
  private readonly end = new AbortController();

  constructor(private readonly file: LensFile) {
    const again = () => this.again();
    const { signal } = this.end;
    window.addEventListener("online", again, { signal });
    window.addEventListener("offline", again, { signal });
    document.addEventListener("visibilitychange", again, { signal });
  }

  /** Says what has happened. */
  tell(news: Notice): void {
    this.news = news;
    this.newsSince = null;
    this.again();
  }

  /** The server still unpacks the file, and may say how far it is. `null` when it is done. */
  setPreparing(preparing: { progress: number | null } | null): void {
    this.preparing = preparing;
    this.again();
  }

  /** While something is played, sharper and coarser pictures come and go. That is no news. */
  update(state: LensState, report: Report | null, isPlaying = false): void {
    this.again = () => this.update(state, report, isPlaying);
    const now = performance.now();
    // Nothing is drawn while the page is hidden, and nobody waits or reads.
    const isSeen = !document.hidden;
    this.newsSince = isSeen && this.news ? (this.newsSince ?? now) : null;
    this.emptySince = isSeen && isEmpty(report) ? (this.emptySince ?? now) : null;
    const isWaiting = isSeen && !isPlaying;
    this.coarseSince = isWaiting && isCoarse(report) ? (this.coarseSince ?? now) : null;
    const waited = (since: number | null) => (since === null ? 0 : now - since);
    if (waited(this.newsSince) >= NEWS_MS) this.news = null;
    const notice =
      this.news ??
      noticeAbout(this.file, state, report, {
        emptyMs: waited(this.emptySince),
        coarseMs: waited(this.coarseSince),
        hasNetwork: navigator.onLine,
        preparing: this.preparing,
      });
    if (!isAlike(notice, this.notice.get())) this.notice.set(notice);
    // Nothing else may happen before the time is up.
    window.clearTimeout(this.timer);
    const rest = (since: number | null, ms: number) =>
      since !== null && waited(since) < ms ? [ms - waited(since)] : [];
    const waits = [
      ...rest(this.newsSince, NEWS_MS),
      ...rest(this.emptySince, PATIENCE_MS),
      ...rest(this.coarseSince, PATIENCE_MS),
    ];
    if (waits.length > 0) this.timer = window.setTimeout(this.again, Math.min(...waits));
  }

  close(): void {
    this.end.abort();
    window.clearTimeout(this.timer);
    this.notice.set(null);
  }
}
