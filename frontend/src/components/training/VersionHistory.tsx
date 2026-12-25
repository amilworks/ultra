// One timeline, newest first, merged from the recent events, the training requests and the versions. Only a
// failure is marked.

import { Fragment } from "react";

import { Status } from "@/components/ui/status";
import type { PrairieRetrainRecord, TrainingModelStatus, TrainingModelVersionRecord } from "@/types";
import { formatTimestamp, plainText } from "./format";

type HistoryRow = {
  ts: string;
  text: string;
  detail?: string;
  failed: boolean;
  reportUri?: string;
};

const REQUEST_WORDS: Partial<Record<PrairieRetrainRecord["status"], string>> = {
  queued: "Training requested",
  running: "Training started",
  paused: "Training paused",
  succeeded: "Training finished",
  failed: "Training",
  canceled: "Training stopped",
};

export function VersionHistory({
  status,
  versions,
  retrainRequests,
}: {
  status: TrainingModelStatus;
  versions: TrainingModelVersionRecord[];
  retrainRequests: PrairieRetrainRecord[];
}) {
  const rows: HistoryRow[] = [];

  for (const event of status.recent_events ?? []) {
    rows.push({
      ts: event.ts,
      text: plainText(event.summary),
      detail: event.gold_hash_short ? `Test images ${event.gold_hash_short}` : undefined,
      failed: /fail/i.test(event.kind) || /fail/i.test(event.summary),
      reportUri: event.report_uri,
    });
  }
  for (const request of retrainRequests) {
    rows.push({
      ts: request.finished_at ?? request.created_at,
      text: REQUEST_WORDS[request.status] ?? `Training ${request.status}`,
      detail: [request.note, request.error].filter(Boolean).join(" · ") || undefined,
      failed: request.status === "failed",
    });
  }
  for (const version of versions) {
    rows.push({
      ts: version.created_at,
      text: `${version.version_id} added${version.status === "rejected" ? ", then set aside" : ""}`,
      failed: false,
    });
  }

  rows.sort((a, b) => new Date(b.ts).getTime() - new Date(a.ts).getTime());

  if (rows.length === 0) {
    return <p className="text-body text-ink-secondary">Nothing has run yet.</p>;
  }

  return (
    <dl className="grid gap-x-6 gap-y-1 text-body md:grid-cols-[max-content_minmax(0,1fr)] md:gap-y-3">
      {rows.slice(0, 20).map((row, index) => (
        <Fragment key={`${row.ts}-${index}`}>
          <dt className="pt-0.5 text-caption text-muted-foreground tabular-nums">{formatTimestamp(row.ts)}</dt>
          <dd className="min-w-0 [overflow-wrap:anywhere] text-foreground max-md:mb-3">
            {row.failed ? (
              <Status tone="bad" className="mr-3">
                Failed
              </Status>
            ) : null}
            {row.text}
            {row.detail ? <span className="text-ink-secondary"> · {row.detail}</span> : null}
            {row.reportUri ? (
              <>
                {" · "}
                <a className="py-4 underline underline-offset-2" href={row.reportUri} target="_blank" rel="noreferrer">
                  Report
                </a>
              </>
            ) : null}
          </dd>
        </Fragment>
      ))}
    </dl>
  );
}
