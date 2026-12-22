import { X } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Tip } from "@/components/ui/tooltip";

type QueuedFollowupProps = {
  text: string;
  notes: { note_id: string; title: string }[];
  /** The queued message may search every Note, not only the ones named. */
  searchesNotes: boolean;
  onCancel: () => void;
  onRemoveNote: (noteId: string) => void;
  onRemoveNoteSearch: () => void;
};

function QueuedNote({
  name,
  removeLabel,
  onRemove,
}: {
  name: string;
  removeLabel: string;
  onRemove: () => void;
}) {
  return (
    <span className="inline-flex max-w-full items-center rounded-(--corner) bg-(--fill-1) pl-3 text-small text-ink-secondary">
      <span className="max-w-56 min-w-0 truncate">{name}</span>
      <Button type="button" variant="ghost" size="icon" aria-label={removeLabel} onClick={onRemove}>
        <X aria-hidden="true" />
      </Button>
    </span>
  );
}

/* The next question, written while an answer is still coming: the bubble it will become, not yet
   filled in. Cancelling puts the words back in the composer. */
export function QueuedFollowup({
  text,
  notes,
  searchesNotes,
  onCancel,
  onRemoveNote,
  onRemoveNoteSearch,
}: QueuedFollowupProps) {
  return (
    <div className="chat-queued-followup">
      <div className="flex items-center gap-1 text-small text-muted-foreground">
        Queued — sends when this run finishes
        <Tip label="Cancel">
          <Button
            type="button"
            variant="ghost"
            size="icon"
            aria-label="Cancel queued follow-up"
            onClick={onCancel}
          >
            <X aria-hidden="true" />
          </Button>
        </Tip>
      </div>
      <div className="chat-queued-followup-text">{text}</div>
      {notes.length > 0 || searchesNotes ? (
        <div
          className="flex max-w-full flex-wrap justify-end gap-2"
          role="group"
          aria-label="Notes for queued message"
        >
          {searchesNotes ? (
            <QueuedNote
              name="Search Notes"
              removeLabel="Don’t search Notes for queued message"
              onRemove={onRemoveNoteSearch}
            />
          ) : null}
          {notes.map((note) => (
            <QueuedNote
              key={note.note_id}
              name={note.title}
              removeLabel={`Remove Note ${note.title} from queued message`}
              onRemove={() => onRemoveNote(note.note_id)}
            />
          ))}
        </div>
      ) : null}
    </div>
  );
}
