import { useCallback, useEffect, useMemo, useState } from "react";

import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Loading } from "@/components/ui/loading";
import { Notice } from "@/components/ui/notice";
import { Problem } from "@/components/ui/problem";
import { Textarea } from "@/components/ui/textarea";
import {
  ApiError,
  type ApiClient,
  type NoteAppendOperationReceipt,
  type NoteAppendProposal,
} from "@/lib/api";
import type { RunEvent } from "@/types";

import { FoldButton } from "./Fold";

/* eslint react-hooks/set-state-in-effect: "off" -- persisted proposal IDs intentionally hydrate browser-authorized state on mount. */

export type ReadNoteEvent = {
  note_id: string;
  revision: number;
};

export type NoteRunMetadata = {
  readNotes: ReadNoteEvent[];
  proposalIds: string[];
};

export const noteRunMetadataFromEvents = (events: readonly RunEvent[]): NoteRunMetadata => {
  const reads = new Map<string, ReadNoteEvent>();
  const proposals = new Set<string>();
  for (const event of events) {
    if (String(event.event_type || "").trim() !== "tool_call.completed") continue;
    const payload = event.payload ?? {};
    const toolName = String(payload.tool_name ?? "").trim();
    if (toolName === "read_note") {
      const noteId = String(payload.note_id ?? "").trim();
      const revision = Number(payload.revision);
      if (noteId && Number.isSafeInteger(revision) && revision > 0) {
        reads.set(`${noteId}:${revision}`, {
          note_id: noteId,
          revision,
        });
      }
    } else if (toolName === "propose_note_append") {
      const proposalId = String(payload.proposal_id ?? "").trim();
      if (proposalId) proposals.add(proposalId);
    }
  }
  return { readNotes: Array.from(reads.values()), proposalIds: Array.from(proposals) };
};

type NoteProblem = { title: string; body?: string; details?: string };

const problemFor = (error: unknown, operation: "load" | "commit" | "undo"): NoteProblem => {
  if (error instanceof ApiError) {
    const detail =
      error.detail && typeof error.detail === "object"
        ? (error.detail as Record<string, unknown>)
        : null;
    if (error.status === 404 || error.status === 410) {
      return {
        title:
          operation === "load"
            ? "This note update is no longer available"
            : "This note update expired before it could be applied",
      };
    }
    if (error.status === 409) {
      if (String(detail?.code ?? "") === "note_proposal_expired") {
        return {
          title: "This note update expired before it could be applied",
          body: "The text is still here to copy.",
        };
      }
      return operation === "undo"
        ? {
            title: "The note changed again, so Ultra won’t undo over newer writing",
            body: "Open the note to change it there.",
          }
        : {
            title: "The note changed since this update was prepared",
            body: "Open the note to read the newer writing. The text is still here to copy.",
          };
    }
  }
  const message = error instanceof Error ? error.message : undefined;
  // A write that failed may still have gone through, so its message is shown rather than folded.
  return operation === "load"
    ? { title: "Ultra couldn’t load this note update", details: message }
    : {
        title: operation === "undo" ? "Ultra couldn’t undo this" : "Ultra couldn’t add this to the note",
        body: message,
      };
};

function NoteAppendProposalCard({
  proposalId,
  apiClient,
  onOpenNote,
  onNoteChanged,
}: {
  proposalId: string;
  apiClient: ApiClient;
  onOpenNote: (noteId: string) => void;
  onNoteChanged: (noteId: string) => void;
}) {
  const [proposal, setProposal] = useState<NoteAppendProposal | null>(null);
  const [receipt, setReceipt] = useState<NoteAppendOperationReceipt | null>(null);
  const [reviewedBody, setReviewedBody] = useState("");
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState<"commit" | "undo" | null>(null);
  const [commitBlocked, setCommitBlocked] = useState(false);
  const [undoBlocked, setUndoBlocked] = useState(false);
  const [error, setError] = useState<NoteProblem | null>(null);

  const load = useCallback(() => {
    setLoading(true);
    setError(null);
    void apiClient
      .getNoteAppendProposal(proposalId)
      .then((record) => {
        setProposal(record);
        setReceipt(record.operation ?? null);
        setReviewedBody(record.body_markdown ?? "");
        setCommitBlocked(false);
        setUndoBlocked(false);
      })
      .catch((requestError: unknown) => setError(problemFor(requestError, "load")))
      .finally(() => setLoading(false));
  }, [apiClient, proposalId]);

  useEffect(load, [load]);

  const commit = async () => {
    if (!proposal || !reviewedBody.trim()) return;
    setBusy("commit");
    setError(null);
    try {
      const operation = await apiClient.commitNoteAppendProposal(proposal.proposal_id, {
        body_markdown: reviewedBody,
      });
      setReceipt(operation);
      onNoteChanged(operation.note_id);
    } catch (requestError) {
      if (requestError instanceof ApiError && requestError.status === 409) {
        setCommitBlocked(true);
      }
      setError(problemFor(requestError, "commit"));
    } finally {
      setBusy(null);
    }
  };

  const undo = async () => {
    const operationId = receipt?.operation_id ?? proposal?.operation_id;
    if (!operationId || receipt?.undone_at || undoBlocked) return;
    setBusy("undo");
    setError(null);
    try {
      const operation = await apiClient.undoNoteAppendOperation(operationId);
      setReceipt(operation);
      onNoteChanged(operation.note_id);
    } catch (requestError) {
      if (requestError instanceof ApiError && requestError.status === 409) {
        // A revision-fenced Undo cannot become valid on a later retry: once
        // newer writing exists, repeating the same operation would only create
        // a frustrating loop. Keep Open note as the recovery path.
        setUndoBlocked(true);
      }
      setError(problemFor(requestError, "undo"));
    } finally {
      setBusy(null);
    }
  };

  if (loading) {
    return <Loading label="Loading the note update…" />;
  }

  if (!proposal) {
    return (
      <Problem
        role="status"
        title={error?.title ?? "This note update is no longer available"}
        details={error?.details}
        actions={
          <Button type="button" variant="secondary" onClick={load}>
            Try again
          </Button>
        }
      />
    );
  }

  if (receipt || proposal.status === "committed") {
    const undone = Boolean(receipt?.undone_at);
    const operationId = receipt?.operation_id ?? proposal.operation_id;
    return (
      <section aria-label="Note update">
        <Notice
          className="flex-wrap"
          action={
            <>
              <Button
                type="button"
                variant="ghost"
                onClick={() => onOpenNote(receipt?.note_id ?? proposal.note_id)}
              >
                Open note
              </Button>
              {!undone && operationId ? (
                <Button
                  type="button"
                  variant="ghost"
                  disabled={busy !== null || undoBlocked}
                  onClick={() => void undo()}
                >
                  {busy === "undo" ? "Undoing…" : "Undo"}
                </Button>
              ) : null}
            </>
          }
        >
          {undone ? "Update undone" : `Added to ${receipt?.note_title || proposal.note_title || "note"}`}
        </Notice>
        {error ? <Problem title={error.title}>{error.body}</Problem> : null}
      </section>
    );
  }

  // Expired proposals intentionally no longer carry their private body. Do
  // not render an empty editor that implies recoverable text; keep the exact
  // target and a direct path to the Note instead.
  if (proposal.status === "expired") {
    return (
      <section aria-label="Expired note update">
        <Notice
          title={`Update to ${proposal.note_title || "note"} expired`}
          className="flex-wrap"
          action={
            <Button type="button" variant="ghost" onClick={() => onOpenNote(proposal.note_id)}>
              Open note
            </Button>
          }
        >
          This proposal is no longer available.
        </Notice>
      </section>
    );
  }

  return (
    <section aria-label="Proposed note update">
      <Card>
        <CardContent className="flex flex-col gap-3">
          <div className="flex items-start justify-between gap-3">
            <div className="min-w-0">
              <h3 className="text-heading [overflow-wrap:anywhere]">Add to {proposal.note_title || "note"}</h3>
              {commitBlocked ? null : (
                <p className="text-small text-muted-foreground">Change the text if you want to, then add it.</p>
              )}
            </div>
            <Button
              type="button"
              variant="ghost"
              className="-mt-1.5 -mr-3"
              onClick={() => onOpenNote(proposal.note_id)}
            >
              Open note
            </Button>
          </div>
          <Textarea
            value={reviewedBody}
            onChange={(event) => setReviewedBody(event.target.value)}
            disabled={busy !== null}
            className="max-h-64 min-h-24 font-mono text-code"
            aria-label="Text to add to note"
          />
          {error ? <Problem title={error.title}>{error.body}</Problem> : null}
          <Button
            type="button"
            className="self-start"
            disabled={commitBlocked || busy !== null || !reviewedBody.trim()}
            onClick={() => void commit()}
          >
            {busy === "commit" ? "Adding…" : "Add to note"}
          </Button>
        </CardContent>
      </Card>
    </section>
  );
}

function NotesUsedFooter({
  reads,
  apiClient,
  onOpenNote,
}: {
  reads: ReadNoteEvent[];
  apiClient: ApiClient;
  onOpenNote: (noteId: string) => void;
}) {
  const [open, setOpen] = useState(false);
  const [titles, setTitles] = useState<Record<string, string>>({});
  const noteIds = useMemo(() => Array.from(new Set(reads.map((read) => read.note_id))), [reads]);

  useEffect(() => {
    if (!open) return;
    let cancelled = false;
    void Promise.all(
      noteIds.map(async (noteId) => {
        try {
          const note = await apiClient.getNote(noteId);
          return [noteId, note.title.trim() || "Untitled"] as const;
        } catch {
          return [noteId, "Note unavailable"] as const;
        }
      })
    ).then((entries) => {
      if (!cancelled) setTitles(Object.fromEntries(entries));
    });
    return () => {
      cancelled = true;
    };
  }, [apiClient, noteIds, open]);

  if (noteIds.length === 0) return null;
  return (
    <div className="flex flex-col">
      <FoldButton open={open} onClick={() => setOpen((value) => !value)}>
        Notes used · {noteIds.length}
      </FoldButton>
      {open ? (
        <ul className="flex flex-wrap gap-1 pl-4">
          {noteIds.map((noteId) => (
            <li key={noteId} className="min-w-0">
              <Button
                type="button"
                variant="secondary"
                size="sm"
                className="max-w-full"
                onClick={() => onOpenNote(noteId)}
              >
                <span className="truncate">{titles[noteId] ?? "Loading note…"}</span>
              </Button>
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  );
}

export function NoteRunContext({
  runEvents,
  apiClient,
  onOpenNote,
  onNoteChanged,
}: {
  runEvents: readonly RunEvent[];
  apiClient: ApiClient;
  onOpenNote: (noteId: string) => void;
  onNoteChanged: (noteId: string) => void;
}) {
  const metadata = useMemo(() => noteRunMetadataFromEvents(runEvents), [runEvents]);
  if (metadata.readNotes.length === 0 && metadata.proposalIds.length === 0) return null;
  return (
    <div className="chat-answer-extra gap-4">
      {metadata.proposalIds.map((proposalId) => (
        <NoteAppendProposalCard
          key={proposalId}
          proposalId={proposalId}
          apiClient={apiClient}
          onOpenNote={onOpenNote}
          onNoteChanged={onNoteChanged}
        />
      ))}
      <NotesUsedFooter reads={metadata.readNotes} apiClient={apiClient} onOpenNote={onOpenNote} />
    </div>
  );
}
