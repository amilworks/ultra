package store

import (
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

var noteContract = []contractCase{
	{"a proposal that is accepted too late is refused, and its text is gone", func(c contract) {
		run := c.newRun(c.newThread(domain.NewID("user")))
		now := domain.Now()
		note, err := c.store.CreateNote(c.Context(), domain.NoteRecord{
			NoteID: domain.NewID("note"), UserID: run.UserID, Title: "Protocol", BodyMarkdown: "Fix for ten minutes.", CreatedAt: now,
		})
		c.must(err)
		readToken := domain.NewID("token")
		c.must(c.store.CreateNoteReadGrant(c.Context(), domain.NoteReadGrantRecord{
			TokenHash: readToken, RunID: run.RunID, UserID: run.UserID, NoteID: note.NoteID, Revision: note.Revision,
			CreatedAt: now, ExpiresAt: now.Add(time.Minute),
		}))
		proposal, err := c.store.CreateNoteAppendProposal(c.Context(), domain.CreateNoteAppendProposalInput{
			ProposalID: domain.NewID("proposal"), RunID: run.RunID, UserID: run.UserID, NoteID: note.NoteID,
			ExpectedRevision: note.Revision, BodyMarkdown: "Wash twice.", ReadTokenHash: readToken,
			IdempotencyKey: "append", RequestDigest: "append", Now: now, ExpiresAt: now.Add(-time.Minute),
		})
		c.must(err)
		_, err = c.store.CommitNoteAppendProposalForUser(c.Context(), domain.CommitNoteAppendProposalInput{
			ProposalID: proposal.ProposalID, OperationID: domain.NewID("operation"), UserID: run.UserID, Now: now,
		})
		c.refuses(err, ErrNoteProposalExpired)
		if text := c.storedProposalText(proposal); text != "" {
			c.Fatalf("stored text = %q", text)
		}
		kept, err := c.store.GetNoteForUser(c.Context(), note.NoteID, note.UserID)
		c.must(err)
		if kept.BodyMarkdown != note.BodyMarkdown || kept.Revision != note.Revision {
			c.Fatalf("note = %+v, want %+v", kept, note)
		}
	}},
}

// storedProposalText looks at the record itself: the method that reads a proposal also empties one that is too old.
func (c contract) storedProposalText(proposal domain.NoteAppendProposalRecord) string {
	c.Helper()
	if store, ok := c.store.(*PostgresStore); ok {
		var text string
		c.must(store.pool.QueryRow(c.Context(), `
SELECT body_markdown FROM control_note_append_proposals WHERE proposal_id = $1`, proposal.ProposalID).Scan(&text))
		return text
	}
	return c.store.(*MemoryStore).noteAppendProposals[proposal.ProposalID].BodyMarkdown
}
