package store

import (
	"context"
	"errors"
	"fmt"
	"reflect"
	"sort"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/testdb"
)

func newPostgresTestStore(t testing.TB) *PostgresStore {
	t.Helper()
	pool := testdb.Pool(t)
	if err := ApplyPostgresSchema(context.Background(), pool); err != nil {
		t.Fatal(err)
	}
	return NewPostgresStore(pool)
}

func TestPostgresResourceLifecycleMutationRollsBackWithoutAuditEvent(t *testing.T) {
	ctx := context.Background()
	store := newPostgresTestStore(t)
	suffix := strconv.FormatInt(time.Now().UnixNano(), 36)
	resourceID := "pg-lifecycle-atomic-" + suffix
	ownerID := "pg-lifecycle-owner-" + suffix
	if _, err := store.UpsertResource(ctx, domain.UpsertResourceInput{
		ResourceID: resourceID, OwnerUserID: ownerID, OwnerOrgID: "org-lifecycle",
		Status: domain.ResourceStatusActive,
	}); err != nil {
		t.Fatal(err)
	}
	duplicateEventID := "resource-event-lifecycle-conflict-" + suffix
	if _, err := store.CreateResourceEvent(ctx, domain.AppendResourceEventInput{
		EventID: duplicateEventID, ResourceID: resourceID, ActorUserID: ownerID,
		ActorOrgID: "org-lifecycle", EventType: "resource.seeded",
	}); err != nil {
		t.Fatal(err)
	}
	if _, err := store.SoftDeleteResourceForUserWithEvent(
		ctx,
		domain.ResourceLifecycleMutationInput{
			ResourceID: resourceID, OwnerUserID: ownerID, OwnerOrgID: "org-lifecycle",
			ActorUserID: ownerID, ActorOrgID: "org-lifecycle", EventID: duplicateEventID,
		},
	); err == nil {
		t.Fatal("delete with duplicate audit identity unexpectedly committed")
	}
	current, err := store.GetResourceForOwner(ctx, resourceID, ownerID, "org-lifecycle")
	if err != nil || current.Status != domain.ResourceStatusActive {
		t.Fatalf("failed audit append changed lifecycle state: status=%q err=%v", current.Status, err)
	}
	deleted, err := store.SoftDeleteResourceForUserWithEvent(
		ctx,
		domain.ResourceLifecycleMutationInput{
			ResourceID: resourceID, OwnerUserID: ownerID, OwnerOrgID: "org-lifecycle",
			ActorUserID: ownerID, ActorOrgID: "org-lifecycle", EventID: "delete-" + suffix,
		},
	)
	if err != nil || deleted.Resource.Status != domain.ResourceStatusDeleted ||
		deleted.Event.EventType != "resource.deleted" {
		t.Fatalf("atomic lifecycle delete = %+v err=%v", deleted, err)
	}
}

func TestPostgresViewerCalibrationCASAllowsExactlyOneConcurrentWriter(t *testing.T) {
	ctx := context.Background()
	store := newPostgresTestStore(t)
	resourceID := "pg-viewer-cas-" + strconv.FormatInt(time.Now().UnixNano(), 36)
	ownerUserID := "pg-viewer-owner-" + strconv.FormatInt(time.Now().UnixNano(), 36)
	if _, err := store.UpsertResource(ctx, domain.UpsertResourceInput{
		ResourceID:   resourceID,
		OriginalName: "mask.ome.tiff",
		SHA256:       "source-sha",
		OwnerUserID:  ownerUserID,
		OwnerOrgID:   "org-viewer-cas",
		Status:       "active",
	}); err != nil {
		t.Fatalf("UpsertResource: %v", err)
	}

	start := make(chan struct{})
	results := make(chan error, 2)
	var ready sync.WaitGroup
	ready.Add(2)
	for _, threshold := range []int{120, 220} {
		threshold := threshold
		go func() {
			ready.Done()
			<-start
			_, err := store.MergeResourceMetadataForUser(
				ctx,
				domain.MergeResourceMetadataInput{
					ResourceID:                 resourceID,
					UserID:                     ownerUserID,
					OrgID:                      "org-viewer-cas",
					Patch:                      viewerCalibrationPatch("source-sha", 1, threshold),
					ExpectedSourceSHA256:       "source-sha",
					SelectionExpectedRevisions: map[string]int{"c0:t0": 0},
				},
			)
			results <- err
		}()
	}
	ready.Wait()
	close(start)

	successes := 0
	conflicts := 0
	for range 2 {
		switch err := <-results; {
		case err == nil:
			successes++
		case errors.Is(err, ErrConflict):
			conflicts++
		default:
			t.Fatalf("concurrent calibration write: %v", err)
		}
	}
	if successes != 1 || conflicts != 1 {
		t.Fatalf("concurrent results successes=%d conflicts=%d, want 1/1", successes, conflicts)
	}

	resource, err := store.GetResourceForUser(ctx, resourceID, ownerUserID, "org-viewer-cas")
	if err != nil {
		t.Fatalf("GetResourceForUser: %v", err)
	}
	calibration, _ := resourceMetadataMap(resource.Metadata["ultra_viewer_calibration_v1"])
	selections, _ := resourceMetadataMap(calibration["selections"])
	selection, _ := resourceMetadataMap(selections["c0:t0"])
	revision, valid := resourceMetadataInteger(selection["revision"])
	threshold, thresholdValid := resourceMetadataInteger(selection["threshold_value"])
	if !valid || revision != 1 || !thresholdValid || (threshold != 120 && threshold != 220) {
		t.Fatalf("persisted selection = %#v, want revision 1 from one winner", selection)
	}
}

func TestPostgresNoteProposalCommitUndoAndHardDeleteCascade(t *testing.T) {
	ctx := context.Background()
	store := newPostgresTestStore(t)
	suffix := strconv.FormatInt(time.Now().UnixNano(), 36)
	userID := "pg-note-user-" + suffix
	thread, err := store.CreateThread(ctx, domain.CreateThreadInput{UserID: userID, Title: "note proposal"})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := store.CreateRun(ctx, domain.CreateRunInput{ThreadID: thread.ThreadID, UserID: userID, Goal: "use note"})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	now := domain.Now()
	note, err := store.CreateNote(ctx, domain.NoteRecord{
		NoteID: "pg-note-" + suffix, UserID: userID, Title: "Protocol",
		BodyMarkdown: "baseline", EditorMode: domain.NoteEditorModeMarkdown, CreatedAt: now,
	})
	if err != nil {
		t.Fatalf("CreateNote: %v", err)
	}
	hits, err := store.SearchNotesForUser(ctx, domain.NoteSearchInput{UserID: userID, Query: "Protocol", Limit: 10})
	if err != nil || len(hits.Notes) != 1 || hits.Notes[0].NoteID != note.NoteID {
		t.Fatalf("SearchNotesForUser = %+v err=%v", hits.Notes, err)
	}
	foreignMarker := "xeno-" + suffix
	if _, err := store.CreateNote(ctx, domain.NoteRecord{
		NoteID: "pg-note-foreign-" + suffix, UserID: "mallory-" + suffix, Title: foreignMarker,
		BodyMarkdown: foreignMarker, EditorMode: domain.NoteEditorModeMarkdown, CreatedAt: now,
	}); err != nil {
		t.Fatalf("CreateNote foreign: %v", err)
	}
	if hits, err := store.SearchNotesForUser(ctx, domain.NoteSearchInput{UserID: userID, Query: foreignMarker, Limit: 10}); err != nil || len(hits.Notes) != 0 {
		t.Fatalf("foreign owner search = %+v err=%v", hits.Notes, err)
	}
	readToken := "read-token-" + suffix
	if err := store.CreateNoteReadGrant(ctx, domain.NoteReadGrantRecord{
		TokenHash: domain.NoteBodySHA256(readToken), RunID: run.RunID, UserID: userID,
		NoteID: note.NoteID, Revision: note.Revision, CreatedAt: now, ExpiresAt: now.Add(time.Minute),
	}); err != nil {
		t.Fatalf("CreateNoteReadGrant: %v", err)
	}
	expiredReadToken := "expired-read-token-" + suffix
	if err := store.CreateNoteReadGrant(ctx, domain.NoteReadGrantRecord{
		TokenHash: domain.NoteBodySHA256(expiredReadToken), RunID: run.RunID, UserID: userID,
		NoteID: note.NoteID, Revision: note.Revision, CreatedAt: now, ExpiresAt: now.Add(-time.Minute),
	}); err != nil {
		t.Fatalf("CreateNoteReadGrant expired seed: %v", err)
	}
	for {
		expired, err := store.ExpireNoteReadGrants(ctx, now, 200)
		if err != nil {
			t.Fatalf("ExpireNoteReadGrants: %v", err)
		}
		if expired < 200 {
			break
		}
	}
	var expiredGrantCount int
	if err := store.pool.QueryRow(ctx, `SELECT COUNT(*) FROM control_note_read_grants WHERE token_hash = $1`, domain.NoteBodySHA256(expiredReadToken)).Scan(&expiredGrantCount); err != nil || expiredGrantCount != 0 {
		t.Fatalf("expired read grant count = %d err=%v", expiredGrantCount, err)
	}
	expiredInput := domain.CreateNoteAppendProposalInput{
		ProposalID: "pg-nprop-expired-" + suffix, RunID: run.RunID, UserID: userID,
		NoteID: note.NoteID, ExpectedRevision: note.Revision, BodyMarkdown: "replace after expiry",
		ReadTokenHash: domain.NoteBodySHA256(readToken), IdempotencyKey: "expired-tool-" + suffix,
		RequestDigest: domain.ComputeNoteContentDigest(note.NoteID+":1", "replace after expiry"),
		Now:           now, ExpiresAt: now.Add(-time.Minute),
	}
	if _, err := store.CreateNoteAppendProposal(ctx, expiredInput); err != nil {
		t.Fatalf("CreateNoteAppendProposal expired seed: %v", err)
	}
	if count, err := store.ExpireNoteAppendProposals(ctx, now, 200); err != nil || count < 1 {
		t.Fatalf("ExpireNoteAppendProposals = %d err=%v", count, err)
	}
	expired, err := store.GetNoteAppendProposalForUser(ctx, expiredInput.ProposalID, userID)
	if err != nil || expired.Status != domain.NoteAppendProposalStatusExpired || expired.BodyMarkdown != "" {
		t.Fatalf("expired proposal retained exact text: %+v err=%v", expired, err)
	}
	replacementInput := expiredInput
	replacementInput.ProposalID = "pg-nprop-replacement-" + suffix
	replacementInput.IdempotencyKey = "replacement-tool-" + suffix
	replacementInput.ExpiresAt = now.Add(time.Minute)
	replacement, err := store.CreateNoteAppendProposal(ctx, replacementInput)
	if err != nil || replacement.ProposalID != replacementInput.ProposalID || replacement.Status != domain.NoteAppendProposalStatusPending {
		t.Fatalf("replacement after expiry = %+v err=%v", replacement, err)
	}
	proposalInput := domain.CreateNoteAppendProposalInput{
		ProposalID: "pg-nprop-" + suffix, RunID: run.RunID, UserID: userID,
		NoteID: note.NoteID, ExpectedRevision: note.Revision, BodyMarkdown: "new fact",
		ReadTokenHash: domain.NoteBodySHA256(readToken), IdempotencyKey: "tool-" + suffix,
		RequestDigest: domain.ComputeNoteContentDigest(note.NoteID+":1", "new fact"),
		Now:           now, ExpiresAt: now.Add(time.Minute),
	}
	proposal, err := store.CreateNoteAppendProposal(ctx, proposalInput)
	if err != nil {
		t.Fatalf("CreateNoteAppendProposal: %v", err)
	}
	replayed, err := store.CreateNoteAppendProposal(ctx, proposalInput)
	if err != nil || replayed.ProposalID != proposal.ProposalID {
		t.Fatalf("proposal replay = %+v err=%v", replayed, err)
	}
	semanticReplay := proposalInput
	semanticReplay.ProposalID = "pg-nprop-semantic-replay-" + suffix
	semanticReplay.IdempotencyKey = "semantic-tool-" + suffix
	if replayed, err := store.CreateNoteAppendProposal(ctx, semanticReplay); err != nil || replayed.ProposalID != proposal.ProposalID {
		t.Fatalf("semantic proposal replay = %+v err=%v", replayed, err)
	}
	conflictingReplay := proposalInput
	conflictingReplay.ProposalID = "pg-nprop-conflict-" + suffix
	conflictingReplay.BodyMarkdown = "different fact"
	conflictingReplay.RequestDigest = domain.ComputeNoteContentDigest(note.NoteID+":1", conflictingReplay.BodyMarkdown)
	if _, err := store.CreateNoteAppendProposal(ctx, conflictingReplay); !errors.Is(err, ErrNoteAppendIdempotencyConflict) {
		t.Fatalf("same key with different proposal err = %v, want typed idempotency conflict", err)
	}
	receipt, err := store.CommitNoteAppendProposalForUser(ctx, domain.CommitNoteAppendProposalInput{
		ProposalID: proposal.ProposalID, OperationID: "pg-nop-" + suffix, UserID: userID, Now: now,
	})
	if err != nil {
		t.Fatalf("CommitNoteAppendProposalForUser: %v", err)
	}
	if receipt.AfterRevision != 2 || receipt.NoteTitle != "Protocol" {
		t.Fatalf("receipt = %+v", receipt)
	}
	committedProposal, err := store.GetNoteAppendProposalForUser(ctx, proposal.ProposalID, userID)
	if err != nil || committedProposal.Status != domain.NoteAppendProposalStatusCommitted ||
		committedProposal.BodyMarkdown != "" || committedProposal.OperationID != receipt.OperationID {
		t.Fatalf("committed proposal = %+v err=%v", committedProposal, err)
	}
	loadedReceipt, err := store.GetNoteAppendOperationForUser(ctx, receipt.OperationID, userID)
	if err != nil || loadedReceipt.OperationID != receipt.OperationID || loadedReceipt.NoteTitle != note.Title {
		t.Fatalf("loaded receipt = %+v err=%v", loadedReceipt, err)
	}
	committed, err := store.GetNoteForUser(ctx, note.NoteID, userID)
	if err != nil || committed.BodyMarkdown != "baseline\n\nnew fact" || committed.Revision != 2 {
		t.Fatalf("committed note = %+v err=%v", committed, err)
	}
	undone, err := store.UndoNoteAppendOperationForUser(ctx, domain.UndoNoteAppendOperationInput{
		OperationID: receipt.OperationID, UserID: userID, Now: now.Add(time.Second),
	})
	if err != nil || undone.UndoRevision != 3 {
		t.Fatalf("UndoNoteAppendOperationForUser = %+v err=%v", undone, err)
	}
	if err := store.DeleteNoteForUser(ctx, note.NoteID, userID); err != nil {
		t.Fatalf("DeleteNoteForUser: %v", err)
	}
	for table, key := range map[string][2]string{
		"control_note_read_grants":       {"note_id", note.NoteID},
		"control_note_append_proposals":  {"note_id", note.NoteID},
		"control_note_append_operations": {"operation_id", receipt.OperationID},
	} {
		var count int
		if err := store.pool.QueryRow(ctx, "SELECT COUNT(*) FROM "+table+" WHERE "+key[0]+" = $1", key[1]).Scan(&count); err != nil {
			t.Fatalf("count %s: %v", table, err)
		}
		if count != 0 {
			t.Fatalf("%s retained %d rows after hard delete", table, count)
		}
	}
}

func TestPostgresCheckpointRowsCascadeOnRunAndThreadHardDelete(t *testing.T) {
	ctx := context.Background()
	control := newPostgresTestStore(t)
	suffix := strconv.FormatInt(time.Now().UnixNano(), 36)
	userID := "pg-checkpoint-user-" + suffix
	thread, err := control.CreateThread(ctx, domain.CreateThreadInput{UserID: userID, Title: "checkpoint cascade"})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	createRun := func(goal string) domain.RunRecord {
		run, err := control.CreateRun(ctx, domain.CreateRunInput{
			ThreadID: thread.ThreadID, UserID: userID, Goal: goal,
		})
		if err != nil {
			t.Fatalf("CreateRun(%q): %v", goal, err)
		}
		if _, err := control.pool.Exec(ctx, `
INSERT INTO deepagents_checkpoint_threads (thread_id, state, updated_at)
VALUES ($1, $2, now())`, run.RunID, []byte("temporary Note-bearing run context")); err != nil {
			t.Fatalf("insert checkpoint for %s: %v", run.RunID, err)
		}
		return run
	}
	countCheckpoint := func(runID string) int {
		var count int
		if err := control.pool.QueryRow(ctx, `
SELECT COUNT(*) FROM deepagents_checkpoint_threads WHERE thread_id = $1`, runID).Scan(&count); err != nil {
			t.Fatalf("count checkpoint for %s: %v", runID, err)
		}
		return count
	}

	directRun := createRun("direct run delete")
	if _, err := control.pool.Exec(ctx, `DELETE FROM control_runs WHERE run_id = $1`, directRun.RunID); err != nil {
		t.Fatalf("delete run: %v", err)
	}
	if count := countCheckpoint(directRun.RunID); count != 0 {
		t.Fatalf("direct run hard delete retained %d checkpoint rows", count)
	}

	threadRun := createRun("thread delete")
	if _, err := control.HardDeleteThreadForUser(ctx, thread.ThreadID, userID); err != nil {
		t.Fatalf("HardDeleteThreadForUser: %v", err)
	}
	if count := countCheckpoint(threadRun.RunID); count != 0 {
		t.Fatalf("thread hard delete retained %d checkpoint rows", count)
	}
	if _, err := control.pool.Exec(ctx, `
INSERT INTO deepagents_checkpoint_threads (thread_id, state, updated_at)
VALUES ($1, $2, now())`, threadRun.RunID, []byte("late worker write")); err == nil {
		t.Fatal("late checkpoint write resurrected a hard-deleted run")
	}
}

func TestPostgresNoteDerivedRunStaysInSourceButNotCrossConversationHistory(t *testing.T) {
	ctx := context.Background()
	history := newPostgresTestStore(t)
	suffix := strconv.FormatInt(time.Now().UnixNano(), 36)
	userID := "pg-note-history-owner-" + suffix
	createSucceededRun := func(title, goal, response string, metadata domain.JSONMap) domain.RunRecord {
		thread, err := history.CreateThread(ctx, domain.CreateThreadInput{UserID: userID, Title: title})
		if err != nil {
			t.Fatalf("CreateThread(%q): %v", title, err)
		}
		run, err := history.CreateRun(ctx, domain.CreateRunInput{
			ThreadID: thread.ThreadID, UserID: userID, Goal: goal, Metadata: metadata,
		})
		if err != nil {
			t.Fatalf("CreateRun(%q): %v", goal, err)
		}
		completed, err := history.CompleteRun(ctx, domain.CompleteRunInput{RunID: run.RunID, ResponseText: response})
		if err != nil {
			t.Fatalf("CompleteRun(%q): %v", goal, err)
		}
		return completed
	}

	noteSentinel := "pg-note-derived-history-" + suffix
	noteRun := createSucceededRun("Private Note result", "Use my Note for "+noteSentinel, "Answer copied from "+noteSentinel,
		domain.JSONMap{"selection_context": domain.JSONMap{
			domain.NoteAccessSelectionKey: domain.JSONMap{"mode": "search", "notes": []any{}},
		}})
	ordinarySentinel := "pg-ordinary-history-" + suffix
	ordinaryRun := createSucceededRun("Ordinary result", "Analyze "+ordinarySentinel, "Independent answer "+ordinarySentinel, nil)

	hits, err := history.SearchRunHistoryForUser(ctx, userID, domain.RunHistorySearchOptions{Query: noteSentinel})
	if err != nil {
		t.Fatalf("SearchRunHistoryForUser(Note sentinel): %v", err)
	}
	if len(hits) != 0 {
		t.Fatalf("Postgres episodic search returned Note-derived content: %+v", hits)
	}
	hits, err = history.SearchRunHistoryForUser(ctx, userID, domain.RunHistorySearchOptions{Query: ordinarySentinel})
	if err != nil || len(hits) != 1 || hits[0].RunID != ordinaryRun.RunID {
		t.Fatalf("ordinary Postgres episodic history = %+v err=%v", hits, err)
	}
	hits, err = history.SearchRunHistoryForUser(ctx, userID, domain.RunHistorySearchOptions{})
	if err != nil || len(hits) != 1 || hits[0].RunID != ordinaryRun.RunID {
		t.Fatalf("Postgres recency history = %+v err=%v, want only ordinary run", hits, err)
	}

	stored, err := history.GetRunForUser(ctx, noteRun.RunID, userID)
	if err != nil || stored.ResponseText != "Answer copied from "+noteSentinel {
		t.Fatalf("source Postgres Note run response = %q err=%v, want preserved", stored.ResponseText, err)
	}
	allRuns, err := history.ListRuns(ctx, domain.RunListInput{Limit: 500})
	if err != nil {
		t.Fatalf("ListRuns unscoped: %v", err)
	}
	seenNote := false
	for _, run := range allRuns {
		if run.RunID == noteRun.RunID {
			seenNote = true
			if run.ResponseText != "" {
				t.Fatalf("unscoped internal run list copied Note-derived response %q", run.ResponseText)
			}
		}
	}
	if !seenNote {
		t.Fatal("unscoped internal run list omitted Note run lifecycle record")
	}
}

func TestPostgresNoteCASAllowsExactlyOneConcurrentWriter(t *testing.T) {
	ctx := context.Background()
	notes := newPostgresTestStore(t)
	suffix := strconv.FormatInt(time.Now().UnixNano(), 36)
	userID := "pg-note-cas-user-" + suffix
	note, err := notes.CreateNote(ctx, domain.NoteRecord{
		NoteID: "pg-note-cas-" + suffix, UserID: userID, Title: "CAS",
		BodyMarkdown: "original", EditorMode: domain.NoteEditorModeMarkdown, CreatedAt: domain.Now(),
	})
	if err != nil {
		t.Fatalf("CreateNote: %v", err)
	}

	start := make(chan struct{})
	results := make(chan error, 2)
	var ready sync.WaitGroup
	ready.Add(2)
	for _, body := range []string{"writer one", "writer two"} {
		body := body
		go func() {
			ready.Done()
			<-start
			_, err := notes.UpdateNoteForUser(ctx, note.NoteID, userID, domain.NoteUpdateInput{
				ExpectedRevision: note.Revision,
				BodyMarkdown:     &body,
			})
			results <- err
		}()
	}
	ready.Wait()
	close(start)
	succeeded, conflicted := 0, 0
	for index := 0; index < 2; index++ {
		switch err := <-results; {
		case err == nil:
			succeeded++
		case errors.Is(err, ErrNoteRevisionConflict):
			conflicted++
		default:
			t.Fatalf("concurrent Note update returned %v", err)
		}
	}
	if succeeded != 1 || conflicted != 1 {
		t.Fatalf("concurrent Note updates succeeded=%d conflicted=%d, want 1/1", succeeded, conflicted)
	}
	current, err := notes.GetNoteForUser(ctx, note.NoteID, userID)
	if err != nil || current.Revision != note.Revision+1 || current.ContentDigest == note.ContentDigest {
		t.Fatalf("current Note = %+v err=%v, want exactly one durable revision", current, err)
	}
}

func TestPostgresNoteRecencySearchAndDirectAppendMatchMemoryContract(t *testing.T) {
	ctx := context.Background()
	notes := newPostgresTestStore(t)
	suffix := strconv.FormatInt(time.Now().UnixNano(), 36)
	userID := "pg-note-recency-" + suffix
	base := domain.Now().Add(-4 * time.Hour)
	createRecord := domain.NoteRecord{
		NoteID: "pg-note-create-first-" + suffix, UserID: userID,
		Title: "Private title", BodyMarkdown: "private low entropy body",
		EditorMode: domain.NoteEditorModeMarkdown, CreatedAt: base,
	}
	createInput := domain.CreateNoteIdempotentInput{
		Record: createRecord, IdempotencyKey: "pg-create-key-" + suffix,
		RequestDigest: domain.ComputeNoteCreateRequestDigest(
			createRecord.UserID, createRecord.OrgID, createRecord.Title, createRecord.BodyMarkdown,
			createRecord.Pinned, createRecord.EditorMode,
		),
	}
	createdNote, firstCreate, err := notes.CreateNoteForUserIdempotent(ctx, createInput)
	if err != nil || !firstCreate {
		t.Fatalf("first idempotent create = %+v first=%t err=%v", createdNote, firstCreate, err)
	}
	createRetry := createInput
	createRetry.Record.NoteID = "pg-note-create-retry-" + suffix
	replayedNote, firstCreate, err := notes.CreateNoteForUserIdempotent(ctx, createRetry)
	if err != nil || firstCreate || replayedNote.NoteID != createdNote.NoteID {
		t.Fatalf("lost-response create replay = %+v first=%t err=%v", replayedNote, firstCreate, err)
	}
	if foundReplay, found, err := notes.FindNoteCreateReplayForUser(ctx, userID, createInput.IdempotencyKey, createInput.RequestDigest); err != nil || !found || foundReplay.NoteID != createdNote.NoteID {
		t.Fatalf("read-only PG create replay = %+v found=%t err=%v", foundReplay, found, err)
	}
	if _, found, err := notes.FindNoteCreateReplayForUser(ctx, userID+"-foreign", createInput.IdempotencyKey, createInput.RequestDigest); err != nil || found {
		t.Fatalf("foreign PG create replay found=%t err=%v", found, err)
	}
	createConflict := createRetry
	createConflict.RequestDigest = domain.ComputeNoteCreateRequestDigest(
		createRecord.UserID, createRecord.OrgID, "different", createRecord.BodyMarkdown,
		createRecord.Pinned, createRecord.EditorMode,
	)
	if _, _, err := notes.CreateNoteForUserIdempotent(ctx, createConflict); !errors.Is(err, ErrNoteCreateIdempotencyConflict) {
		t.Fatalf("create idempotency conflict err = %v", err)
	}
	if _, found, err := notes.FindNoteCreateReplayForUser(ctx, userID, createInput.IdempotencyKey, createConflict.RequestDigest); !found || !errors.Is(err, ErrNoteCreateIdempotencyConflict) {
		t.Fatalf("different PG create replay found=%t err=%v", found, err)
	}
	if err := notes.DeleteNoteForUser(ctx, createdNote.NoteID, userID); err != nil {
		t.Fatalf("delete idempotently-created Note: %v", err)
	}
	var tombstoneNoteID, tombstoneDigest *string
	if err := notes.pool.QueryRow(ctx, `
SELECT note_id, request_digest FROM control_note_create_receipts
WHERE user_id = $1 AND idempotency_key = $2`, userID, createInput.IdempotencyKey).Scan(&tombstoneNoteID, &tombstoneDigest); err != nil {
		t.Fatalf("inspect create tombstone: %v", err)
	}
	if tombstoneNoteID != nil || tombstoneDigest != nil {
		t.Fatalf("create tombstone retained note_id=%v request_digest=%v", tombstoneNoteID, tombstoneDigest)
	}
	for name, retry := range map[string]domain.CreateNoteIdempotentInput{
		"same request":      createRetry,
		"different request": createConflict,
	} {
		if _, _, err := notes.CreateNoteForUserIdempotent(ctx, retry); !errors.Is(err, ErrNoteCreateReplayDeleted) {
			t.Fatalf("%s after deletion error = %v, want terminal replay-deleted error", name, err)
		}
	}
	if _, found, err := notes.FindNoteCreateReplayForUser(ctx, userID, createInput.IdempotencyKey, createInput.RequestDigest); !found || !errors.Is(err, ErrNoteCreateReplayDeleted) {
		t.Fatalf("deleted PG create lookup found=%t err=%v, want terminal replay-deleted error", found, err)
	}
	pageUserID := userID + "-page"
	var paged []domain.NoteRecord
	for index := 0; index < 3; index++ {
		note, err := notes.CreateNote(ctx, domain.NoteRecord{
			NoteID: fmt.Sprintf("pg-note-page-%d-%s", index, suffix), UserID: pageUserID,
			Title: fmt.Sprintf("Page %d", index), BodyMarkdown: "paged",
			EditorMode: domain.NoteEditorModeMarkdown, CreatedAt: base,
		})
		if err != nil {
			t.Fatalf("seed keyset Note %d: %v", index, err)
		}
		paged = append(paged, note)
	}
	firstPage, err := notes.SearchNotesForUser(ctx, domain.NoteSearchInput{
		UserID: pageUserID, Sort: domain.NoteSearchSortRecent, Limit: 1,
	})
	if err != nil || len(firstPage.Notes) != 1 || firstPage.Notes[0].NoteID != paged[2].NoteID {
		t.Fatalf("first PG keyset page = %+v err=%v", firstPage, err)
	}
	mutatedBody := "mutated after snapshot"
	if _, err := notes.UpdateNoteForUser(ctx, paged[2].NoteID, pageUserID, domain.NoteUpdateInput{
		ExpectedRevision: paged[2].Revision, BodyMarkdown: &mutatedBody,
	}); err != nil {
		t.Fatalf("mutate returned keyset Note: %v", err)
	}
	if _, err := notes.CreateNote(ctx, domain.NoteRecord{
		NoteID: "pg-note-page-new-" + suffix, UserID: pageUserID, Title: "Concurrent new",
		BodyMarkdown: "created after snapshot", EditorMode: domain.NoteEditorModeMarkdown, CreatedAt: base,
	}); err != nil {
		t.Fatalf("create concurrent keyset Note: %v", err)
	}
	secondPage, err := notes.SearchNotesForUser(ctx, domain.NoteSearchInput{
		UserID: pageUserID, Sort: domain.NoteSearchSortRecent, Limit: 1,
		SnapshotAt: firstPage.SnapshotAt,
		After: &domain.NoteSearchPageAnchor{
			Rank: firstPage.Notes[0].SortRank, ContentUpdatedAt: firstPage.Notes[0].ContentUpdatedAt,
			NoteID: firstPage.Notes[0].NoteID,
		},
	})
	if err != nil || len(secondPage.Notes) != 1 || secondPage.Notes[0].NoteID != paged[1].NoteID {
		t.Fatalf("second PG keyset page after mutation = %+v err=%v", secondPage, err)
	}
	oldPinned, err := notes.CreateNote(ctx, domain.NoteRecord{
		NoteID: "pg-note-old-" + suffix, UserID: userID, Title: "Archive",
		BodyMarkdown: "old marker-" + suffix, EditorMode: domain.NoteEditorModeMarkdown,
		CreatedAt: base,
	})
	if err != nil {
		t.Fatalf("CreateNote old: %v", err)
	}
	newer, err := notes.CreateNote(ctx, domain.NoteRecord{
		NoteID: "pg-note-new-" + suffix, UserID: userID, Title: "Current",
		BodyMarkdown: "new marker-" + suffix, EditorMode: domain.NoteEditorModeMarkdown,
		CreatedAt: base.Add(time.Hour),
	})
	if err != nil {
		t.Fatalf("CreateNote newer: %v", err)
	}
	oldContentUpdatedAt := oldPinned.ContentUpdatedAt
	pinned := true
	oldPinned, err = notes.UpdateNoteForUser(ctx, oldPinned.NoteID, userID, domain.NoteUpdateInput{
		ExpectedRevision: oldPinned.Revision, Pinned: &pinned,
	})
	if err != nil {
		t.Fatalf("pin old Note: %v", err)
	}
	if !oldPinned.ContentUpdatedAt.Equal(oldContentUpdatedAt) || !oldPinned.UpdatedAt.After(oldPinned.ContentUpdatedAt) {
		t.Fatalf("metadata update changed content recency: %+v", oldPinned)
	}
	browse, err := notes.ListNotesForUser(ctx, domain.NoteListInput{UserID: userID, Sort: domain.NoteListSortBrowse})
	if err != nil || len(browse.Notes) != 2 || browse.Notes[0].NoteID != oldPinned.NoteID {
		t.Fatalf("browse list = %+v err=%v", browse.Notes, err)
	}
	recentList, err := notes.ListNotesForUser(ctx, domain.NoteListInput{UserID: userID, Sort: domain.NoteListSortRecent})
	if err != nil || len(recentList.Notes) != 2 || recentList.Notes[0].NoteID != newer.NoteID {
		t.Fatalf("recent list = %+v err=%v", recentList.Notes, err)
	}
	recentHits, err := notes.SearchNotesForUser(ctx, domain.NoteSearchInput{
		UserID: userID, Sort: domain.NoteSearchSortRecent, Limit: 1,
	})
	if err != nil || len(recentHits.Notes) != 1 || recentHits.Notes[0].NoteID != newer.NoteID {
		t.Fatalf("blank recent search = %+v err=%v", recentHits.Notes, err)
	}

	marker := "lexical-" + suffix
	exact, err := notes.CreateNote(ctx, domain.NoteRecord{
		NoteID: "pg-note-exact-" + suffix, UserID: userID, Title: marker,
		BodyMarkdown: "older", EditorMode: domain.NoteEditorModeMarkdown, CreatedAt: base.Add(-2 * time.Hour),
	})
	if err != nil {
		t.Fatalf("CreateNote exact: %v", err)
	}
	bodyMatch, err := notes.CreateNote(ctx, domain.NoteRecord{
		NoteID: "pg-note-body-" + suffix, UserID: userID, Title: "Other",
		BodyMarkdown: "newest " + marker, Pinned: true,
		EditorMode: domain.NoteEditorModeMarkdown, CreatedAt: base.Add(2 * time.Hour),
	})
	if err != nil {
		t.Fatalf("CreateNote body match: %v", err)
	}
	relevance, err := notes.SearchNotesForUser(ctx, domain.NoteSearchInput{
		UserID: userID, Query: marker, Sort: domain.NoteSearchSortRelevance, Limit: 10,
	})
	if err != nil || len(relevance.Notes) != 2 || relevance.Notes[0].NoteID != exact.NoteID {
		t.Fatalf("relevance search = %+v err=%v", relevance.Notes, err)
	}
	filteredRecent, err := notes.SearchNotesForUser(ctx, domain.NoteSearchInput{
		UserID: userID, Query: marker, Sort: domain.NoteSearchSortRecent, Limit: 10,
	})
	if err != nil || len(filteredRecent.Notes) != 2 || filteredRecent.Notes[0].NoteID != bodyMatch.NoteID {
		t.Fatalf("filtered recent search = %+v err=%v", filteredRecent.Notes, err)
	}

	directInput := domain.DirectNoteAppendInput{
		OperationID: "pg-ndop-a-" + suffix, UserID: userID, NoteID: newer.NoteID,
		ExpectedRevision: newer.Revision, BodyMarkdown: "captured exact text",
		IdempotencyKey: "pg-direct-key-" + suffix, Now: domain.Now(),
	}
	directInput.RequestDigest = domain.ComputeNoteDirectAppendRequestDigest(
		directInput.UserID, directInput.NoteID, directInput.ExpectedRevision, directInput.BodyMarkdown,
	)
	type appendResult struct {
		receipt domain.NoteDirectAppendOperationRecord
		created bool
		err     error
	}
	start := make(chan struct{})
	results := make(chan appendResult, 2)
	for index := 0; index < 2; index++ {
		input := directInput
		input.OperationID = fmt.Sprintf("pg-ndop-%d-%s", index, suffix)
		go func() {
			<-start
			receipt, created, err := notes.DirectAppendNoteForUser(ctx, input)
			results <- appendResult{receipt: receipt, created: created, err: err}
		}()
	}
	close(start)
	first, second := <-results, <-results
	if first.err != nil || second.err != nil || first.created == second.created || first.receipt.OperationID != second.receipt.OperationID {
		t.Fatalf("concurrent direct replay first=%+v second=%+v", first, second)
	}
	receipt := first.receipt
	if foundReplay, found, err := notes.FindNoteDirectAppendReplayForUser(ctx, userID, directInput.IdempotencyKey, directInput.RequestDigest); err != nil || !found || foundReplay.OperationID != receipt.OperationID {
		t.Fatalf("read-only PG direct replay = %+v found=%t err=%v", foundReplay, found, err)
	}
	if _, found, err := notes.FindNoteDirectAppendReplayForUser(ctx, userID+"-foreign", directInput.IdempotencyKey, directInput.RequestDigest); err != nil || found {
		t.Fatalf("foreign PG direct replay found=%t err=%v", found, err)
	}
	current, err := notes.GetNoteForUser(ctx, newer.NoteID, userID)
	if err != nil || current.BodyMarkdown != newer.BodyMarkdown+"\n\ncaptured exact text" || current.Revision != newer.Revision+1 {
		t.Fatalf("direct appended Note = %+v err=%v", current, err)
	}
	conflicting := directInput
	conflicting.BodyMarkdown = "different"
	conflicting.RequestDigest = domain.ComputeNoteDirectAppendRequestDigest(
		conflicting.UserID, conflicting.NoteID, conflicting.ExpectedRevision, conflicting.BodyMarkdown,
	)
	if _, _, err := notes.DirectAppendNoteForUser(ctx, conflicting); !errors.Is(err, ErrNoteAppendIdempotencyConflict) {
		t.Fatalf("direct idempotency conflict err = %v", err)
	}
	if _, found, err := notes.FindNoteDirectAppendReplayForUser(ctx, userID, directInput.IdempotencyKey, conflicting.RequestDigest); !found || !errors.Is(err, ErrNoteAppendIdempotencyConflict) {
		t.Fatalf("different PG direct replay found=%t err=%v", found, err)
	}
	fullNote, err := notes.CreateNote(ctx, domain.NoteRecord{
		NoteID: "pg-note-full-" + suffix, UserID: userID, Title: "Full",
		BodyMarkdown: strings.Repeat("x", maxStoredNoteBodyBytes),
		EditorMode:   domain.NoteEditorModeMarkdown, CreatedAt: base,
	})
	if err != nil {
		t.Fatalf("create full Note: %v", err)
	}
	fullInput := domain.DirectNoteAppendInput{
		OperationID: "pg-ndop-full-" + suffix, UserID: userID, NoteID: fullNote.NoteID,
		ExpectedRevision: fullNote.Revision, BodyMarkdown: "capture",
		IdempotencyKey: "pg-direct-full-key-" + suffix, Now: domain.Now(),
	}
	fullInput.RequestDigest = domain.ComputeNoteDirectAppendRequestDigest(
		fullInput.UserID, fullInput.NoteID, fullInput.ExpectedRevision, fullInput.BodyMarkdown,
	)
	if _, created, err := notes.DirectAppendNoteForUser(ctx, fullInput); created || !errors.Is(err, ErrNoteAppendNotCommitted) {
		t.Fatalf("PG oversize direct append created=%t err=%v, want definitively uncommitted", created, err)
	}
	fullCurrent, err := notes.GetNoteForUser(ctx, fullNote.NoteID, userID)
	if err != nil || fullCurrent.Revision != fullNote.Revision || fullCurrent.BodyMarkdown != fullNote.BodyMarkdown {
		t.Fatalf("PG oversize direct append mutated Note: revision=%d body=%d err=%v", fullCurrent.Revision, len(fullCurrent.BodyMarkdown), err)
	}
	var fullReceiptCount int
	if err := notes.pool.QueryRow(ctx, `SELECT COUNT(*) FROM control_note_direct_append_operations WHERE operation_id = $1`, fullInput.OperationID).Scan(&fullReceiptCount); err != nil || fullReceiptCount != 0 {
		t.Fatalf("PG oversize direct append receipt count = %d err=%v", fullReceiptCount, err)
	}
	undone, err := notes.UndoDirectNoteAppendForUser(ctx, domain.UndoDirectNoteAppendInput{
		OperationID: receipt.OperationID, UserID: userID, Now: domain.Now(),
	})
	if err != nil || undone.UndoRevision != receipt.AfterRevision+1 {
		t.Fatalf("direct undo = %+v err=%v", undone, err)
	}
	if err := notes.DeleteNoteForUser(ctx, newer.NoteID, userID); err != nil {
		t.Fatalf("DeleteNoteForUser: %v", err)
	}
	var receiptCount int
	if err := notes.pool.QueryRow(ctx, `SELECT COUNT(*) FROM control_note_direct_append_operations WHERE note_id = $1`, newer.NoteID).Scan(&receiptCount); err != nil || receiptCount != 0 {
		t.Fatalf("direct receipt count after hard delete = %d err=%v", receiptCount, err)
	}
	if _, found, err := notes.FindNoteDirectAppendReplayForUser(ctx, userID, directInput.IdempotencyKey, directInput.RequestDigest); err != nil || found {
		t.Fatalf("deleted PG direct replay found=%t err=%v, want no surviving effect", found, err)
	}
}

func TestPostgresNoteRetrievalBudgetIsDurableAndOwnerBound(t *testing.T) {
	ctx := context.Background()
	notes := newPostgresTestStore(t)
	suffix := strconv.FormatInt(time.Now().UnixNano(), 36)
	userID := "pg-note-budget-user-" + suffix
	thread, err := notes.CreateThread(ctx, domain.CreateThreadInput{UserID: userID, Title: "budget"})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	newRun := func(goal string) domain.RunRecord {
		run, err := notes.CreateRun(ctx, domain.CreateRunInput{ThreadID: thread.ThreadID, UserID: userID, Goal: goal})
		if err != nil {
			t.Fatalf("CreateRun(%s): %v", goal, err)
		}
		return run
	}
	searchRun := newRun("search budget")
	for index := 0; index < maxNoteSearchCalls; index++ {
		if err := notes.ConsumeNoteSearchBudget(ctx, searchRun.RunID, userID); err != nil {
			t.Fatalf("search budget call %d: %v", index, err)
		}
	}
	if err := notes.ConsumeNoteSearchBudget(ctx, searchRun.RunID, userID); !errors.Is(err, ErrNoteRetrievalBudget) {
		t.Fatalf("search over budget err = %v", err)
	}

	readRun := newRun("read budget")
	for returned := 0; returned < maxNoteReadBytes; returned += maxNoteReadCallBytes {
		if err := notes.ConsumeNoteReadBudget(ctx, readRun.RunID, userID, maxNoteReadCallBytes); err != nil {
			t.Fatalf("read budget at %d bytes: %v", returned, err)
		}
	}
	if err := notes.ConsumeNoteReadBudget(ctx, readRun.RunID, userID, 1); !errors.Is(err, ErrNoteRetrievalBudget) {
		t.Fatalf("cumulative read over budget err = %v", err)
	}
	ownerRun := newRun("owner budget")
	if err := notes.ConsumeNoteSearchBudget(ctx, ownerRun.RunID, userID); err != nil {
		t.Fatalf("owner search budget: %v", err)
	}
	if err := notes.ConsumeNoteSearchBudget(ctx, ownerRun.RunID, "mallory"); !errors.Is(err, ErrNoteRetrievalBudget) {
		t.Fatalf("budget owner mismatch err = %v", err)
	}
	if err := notes.ConsumeNoteReadBudget(ctx, ownerRun.RunID, userID, maxNoteReadCallBytes+1); !errors.Is(err, ErrNoteRetrievalBudget) {
		t.Fatalf("per-call read over budget err = %v", err)
	}
}

func TestPostgresStoreResourceCatalogFiltersSoftDeletesAndRestores(t *testing.T) {
	ctx := context.Background()
	store := newPostgresTestStore(t)
	suffix := domain.NewID("resource")
	resourceID := "file_alice_" + suffix
	bobResourceID := "file_bob_" + suffix
	if _, err := store.UpsertResource(ctx, domain.UpsertResourceInput{
		ResourceID:   resourceID,
		OwnerUserID:  "alice-" + suffix,
		OwnerOrgID:   "org-a",
		OwnerRole:    "researcher",
		OriginalName: "cells.ome.tiff",
		ContentType:  "image/tiff",
		SizeBytes:    128,
		SHA256:       "abc123",
		StorageURI:   "file:///srv/ultra/shared/uploads/" + resourceID + "__cells.ome.tiff",
		StoragePath:  resourceID + "__cells.ome.tiff",
		SourceType:   "upload",
		ResourceKind: "image",
		ProjectID:    "project-ct",
		Status:       "active",
		Metadata: domain.JSONMap{
			"label": "NPH",
			"data_agent": domain.JSONMap{
				"caption_resources": domain.JSONMap{
					"caption": "Postgres deterministic metadata caption.",
					"status":  "succeeded",
				},
			},
		},
	}); err != nil {
		t.Fatalf("UpsertResource alice: %v", err)
	}
	if _, err := store.UpsertResource(ctx, domain.UpsertResourceInput{
		ResourceID:   bobResourceID,
		OwnerUserID:  "bob-" + suffix,
		OwnerOrgID:   "org-a",
		OriginalName: "other.csv",
		SizeBytes:    64,
		SourceType:   "upload",
		ResourceKind: "table",
		Status:       "active",
	}); err != nil {
		t.Fatalf("UpsertResource bob: %v", err)
	}

	page, err := store.ListResourcesForUser(ctx, domain.ResourceListInput{
		UserID:    "alice-" + suffix,
		OrgID:     "org-a",
		Query:     "ome",
		Kind:      "image",
		Source:    "upload",
		ProjectID: "project-ct",
		Limit:     20,
	})
	if err != nil {
		t.Fatalf("ListResourcesForUser alice: %v", err)
	}
	if page.TotalCount != 1 || len(page.Resources) != 1 || page.Resources[0].ResourceID != resourceID {
		t.Fatalf("alice resources = %+v, want only alice image", page)
	}
	if page.Resources[0].ProjectID != "project-ct" {
		t.Fatalf("alice project_id = %q, want project-ct", page.Resources[0].ProjectID)
	}
	metadataPage, err := store.ListResourcesForUser(ctx, domain.ResourceListInput{
		UserID: "alice-" + suffix,
		OrgID:  "org-a",
		Query:  "deterministic metadata caption",
		Limit:  20,
	})
	if err != nil {
		t.Fatalf("ListResourcesForUser metadata query: %v", err)
	}
	if metadataPage.TotalCount != 1 || len(metadataPage.Resources) != 1 || metadataPage.Resources[0].ResourceID != resourceID {
		t.Fatalf("metadata resources = %+v, want only captioned resource", metadataPage)
	}
	wrongProject, err := store.ListResourcesForUser(ctx, domain.ResourceListInput{
		UserID: "alice-" + suffix, OrgID: "org-a", ProjectID: "project-other", Limit: 20,
	})
	if err != nil {
		t.Fatalf("ListResourcesForUser wrong project: %v", err)
	}
	if wrongProject.TotalCount != 0 || len(wrongProject.Resources) != 0 {
		t.Fatalf("wrong project resources = %+v, want none", wrongProject)
	}
	if _, err := store.GetResourceForUser(ctx, resourceID, "bob-"+suffix, "org-a"); !errors.Is(err, ErrNotFound) {
		t.Fatalf("GetResourceForUser bob err = %v, want ErrNotFound", err)
	}
	deleted, err := store.SoftDeleteResourceForUser(ctx, resourceID, "alice-"+suffix, "org-a", time.Now())
	if err != nil {
		t.Fatalf("SoftDeleteResourceForUser: %v", err)
	}
	if deleted.Status != "deleted" || deleted.DeletedAt.IsZero() || deleted.RetentionExpiresAt.IsZero() {
		t.Fatalf("deleted = %+v, want deleted status with retention expiry", deleted)
	}
	deletedPage, err := store.ListResourcesForUser(ctx, domain.ResourceListInput{UserID: "alice-" + suffix, OrgID: "org-a", Limit: 20})
	if err != nil {
		t.Fatalf("ListResourcesForUser after delete: %v", err)
	}
	if deletedPage.TotalCount != 0 || len(deletedPage.Resources) != 0 {
		t.Fatalf("deleted resources = %+v, want no active rows", deletedPage)
	}
	restored, err := store.RestoreResourceForUser(ctx, resourceID, "alice-"+suffix, "org-a", time.Now())
	if err != nil {
		t.Fatalf("RestoreResourceForUser: %v", err)
	}
	if restored.Status != "active" || !restored.DeletedAt.IsZero() || !restored.RetentionExpiresAt.IsZero() {
		t.Fatalf("restored = %+v, want active with empty retention fields", restored)
	}
	if _, err := store.CreateResourceEvent(ctx, domain.AppendResourceEventInput{
		ResourceID:  resourceID,
		ActorUserID: "alice-" + suffix,
		ActorOrgID:  "org-a",
		EventType:   "resource.restored",
	}); err != nil {
		t.Fatalf("CreateResourceEvent: %v", err)
	}
}

func TestPostgresStoreListResourcesPastRetentionIncludesStorageURI(t *testing.T) {
	ctx := context.Background()
	store := newPostgresTestStore(t)
	suffix := domain.NewID("resource")
	resourceID := "file_expired_" + suffix
	storageURI := "file:///srv/ultra/shared/uploads/" + resourceID + "__cells.ome.tiff"
	storagePath := resourceID + "__cells.ome.tiff"
	if _, err := store.UpsertResource(ctx, domain.UpsertResourceInput{
		ResourceID:   resourceID,
		OwnerUserID:  "alice-" + suffix,
		OwnerOrgID:   "org-a",
		OriginalName: "cells.ome.tiff",
		ContentType:  "image/tiff",
		SizeBytes:    128,
		StorageURI:   storageURI,
		StoragePath:  storagePath,
		SourceType:   "upload",
		ResourceKind: "image",
		Status:       "active",
	}); err != nil {
		t.Fatalf("UpsertResource: %v", err)
	}
	if _, err := store.SoftDeleteResourceForUser(ctx, resourceID, "alice-"+suffix, "org-a", time.Now().Add(-31*24*time.Hour)); err != nil {
		t.Fatalf("SoftDeleteResourceForUser: %v", err)
	}

	expired, err := store.ListResourcesPastRetention(ctx, time.Now(), 10000)
	if err != nil {
		t.Fatalf("ListResourcesPastRetention: %v", err)
	}
	for _, resource := range expired {
		if resource.ResourceID != resourceID {
			continue
		}
		if resource.StorageURI != storageURI {
			t.Fatalf("expired StorageURI = %q, want %q", resource.StorageURI, storageURI)
		}
		if resource.StoragePath != storagePath {
			t.Fatalf("expired StoragePath = %q, want %q", resource.StoragePath, storagePath)
		}
		return
	}
	t.Fatalf("expired resources missing %s: %+v", resourceID, expired)
}

func TestPostgresStoreRetentionClaimPrioritizesManagedBeforeLimit(t *testing.T) {
	ctx := context.Background()
	resourceStore := newPostgresTestStore(t)
	suffix := strconv.FormatInt(time.Now().UnixNano(), 36)
	poisonID := "file_claim_poison_" + suffix
	managedID := "file_claim_managed_" + suffix
	resourceIDs := []string{poisonID, managedID}
	defer func() {
		_, _ = resourceStore.pool.Exec(context.Background(), `DELETE FROM control_resources WHERE resource_id = ANY($1::text[])`, resourceIDs)
	}()
	for _, input := range []domain.UpsertResourceInput{
		{
			ResourceID: poisonID, OwnerUserID: "claim-owner-" + suffix, OwnerOrgID: "org-claim",
			StorageURI: "s3://external/older.tif", StoragePath: poisonID + "__misleading.tif", Status: domain.ResourceStatusActive,
		},
		{
			ResourceID: managedID, OwnerUserID: "claim-owner-" + suffix, OwnerOrgID: "org-claim",
			StoragePath: managedID + "__managed.tif", Status: domain.ResourceStatusActive,
		},
	} {
		if _, err := resourceStore.UpsertResource(ctx, input); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := resourceStore.SoftDeleteResourceForUser(
		ctx, poisonID, "claim-owner-"+suffix, "org-claim", time.Date(1900, 1, 1, 0, 0, 0, 0, time.UTC),
	); err != nil {
		t.Fatal(err)
	}
	if _, err := resourceStore.SoftDeleteResourceForUser(
		ctx, managedID, "claim-owner-"+suffix, "org-claim", time.Date(2000, 1, 1, 0, 0, 0, 0, time.UTC),
	); err != nil {
		t.Fatal(err)
	}
	claims, err := resourceStore.ClaimResourcesPastRetention(ctx, time.Minute, 1)
	if err != nil {
		t.Fatal(err)
	}
	for _, claim := range claims {
		_, _ = resourceStore.ReleaseResourceRetentionClaim(ctx, claim.ResourceID, claim.UpdatedAt)
	}
	if len(claims) != 1 || claims[0].ResourceID != managedID {
		t.Fatalf("limit-one retention claim = %+v, want newer managed resource %s ahead of older poison %s", claims, managedID, poisonID)
	}
}

func TestPostgresStoreLifecycleFenceCandidatesAreStable(t *testing.T) {
	ctx := context.Background()
	resourceStore := newPostgresTestStore(t)
	prefix := "zzzz_file_lifecycle_fence_" + strconv.FormatInt(time.Now().UnixNano(), 36) + "_"
	terminalIDs := []string{
		prefix + " legacy ",
		prefix + "-dash",
		prefix + ".dot",
		prefix + ":colon",
		prefix + "A",
		prefix + "a",
	}
	activeID := prefix + "z_active"
	resourceIDs := append(append([]string{}, terminalIDs...), activeID)
	defer func() {
		_, _ = resourceStore.pool.Exec(context.Background(), `DELETE FROM control_resources WHERE resource_id = ANY($1::text[])`, resourceIDs)
	}()
	for index, resourceID := range terminalIDs[1:] {
		statuses := []string{
			domain.ResourceStatusDeleted,
			domain.ResourceStatusPurging,
			domain.ResourceStatusRetentionBlocked,
		}
		if _, err := resourceStore.UpsertResource(ctx, domain.UpsertResourceInput{
			ResourceID: resourceID, OwnerUserID: "fence-owner", OwnerOrgID: "fence-org", Status: statuses[index%len(statuses)],
		}); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := resourceStore.UpsertResource(ctx, domain.UpsertResourceInput{
		ResourceID: activeID, OwnerUserID: "fence-owner", OwnerOrgID: "fence-org", Status: domain.ResourceStatusActive,
	}); err != nil {
		t.Fatal(err)
	}
	if _, err := resourceStore.pool.Exec(ctx, `
		INSERT INTO control_resources (
			resource_id, owner_user_id, original_name, status, created_at, updated_at
		) VALUES ($1, 'fence-owner', 'legacy', 'deleted', clock_timestamp(), clock_timestamp())`, terminalIDs[0]); err != nil {
		t.Fatal(err)
	}
	expected := append([]string(nil), terminalIDs...)
	sort.Strings(expected)
	var got []string
	cursor := prefix
	for {
		page, err := resourceStore.ListResourceLifecycleFenceCandidates(ctx, cursor, 1)
		if err != nil {
			t.Fatal(err)
		}
		if len(page) == 0 {
			break
		}
		got = append(got, page[0].ResourceID)
		cursor = page[0].ResourceID
	}
	if !reflect.DeepEqual(got, expected) {
		t.Fatalf("C-collated lifecycle pages = %q, want %q", got, expected)
	}
	if status, found, err := resourceStore.GetResourceLifecycleStatus(ctx, terminalIDs[3]); err != nil || !found || status != domain.ResourceStatusRetentionBlocked {
		t.Fatalf("lifecycle status = %q found=%v err=%v", status, found, err)
	}
	if status, found, err := resourceStore.GetResourceLifecycleStatus(ctx, terminalIDs[0]); err != nil || !found || status != domain.ResourceStatusDeleted {
		t.Fatalf("raw legacy lifecycle status = %q found=%v err=%v", status, found, err)
	}
	if status, found, err := resourceStore.GetResourceLifecycleStatus(ctx, strings.TrimSpace(terminalIDs[0])); err != nil || found || status != "" {
		t.Fatalf("trimmed legacy alias status = %q found=%v err=%v, want absent", status, found, err)
	}
	if status, found, err := resourceStore.GetResourceLifecycleStatus(ctx, prefix+"missing"); err != nil || found || status != "" {
		t.Fatalf("missing lifecycle status = %q found=%v err=%v", status, found, err)
	}
}

func TestPostgresSchemaReapplyPreservesPurgeTombstones(t *testing.T) {
	ctx := context.Background()
	pool := testdb.Pool(t)
	if err := ApplyPostgresSchema(ctx, pool); err != nil {
		t.Fatal(err)
	}
	resourceID := "file_irreversible_" + domain.NewID("test")
	if _, err := pool.Exec(ctx, `INSERT INTO control_resource_purge_tombstones (resource_id, purged_at) VALUES ($1, now())`, resourceID); err != nil {
		t.Fatal(err)
	}
	if err := ApplyPostgresSchema(ctx, pool); err != nil {
		t.Fatalf("reapply schema: %v", err)
	}
	var count int
	if err := pool.QueryRow(ctx, `SELECT count(*) FROM control_resource_purge_tombstones WHERE resource_id = $1`, resourceID).Scan(&count); err != nil {
		t.Fatal(err)
	}
	if count != 1 {
		t.Fatalf("purge tombstones after reapply = %d, want 1", count)
	}
}

func TestPostgresStoreUploadSessionOperationalMetrics(t *testing.T) {
	ctx := context.Background()

	store := newPostgresTestStore(t)
	before, err := store.UploadSessionOperationalMetrics(ctx)
	if err != nil {
		t.Fatalf("UploadSessionOperationalMetrics before: %v", err)
	}

	suffix := strings.ReplaceAll(domain.NewID("test"), "-", "_")
	for _, input := range []domain.CreateUploadSessionInput{
		{
			SessionID:     "upload_session_metrics_active_" + suffix,
			OwnerUserID:   "metrics-user-" + suffix,
			Status:        "active",
			TotalBytes:    100,
			BytesReceived: 64,
			BytesVerified: 32,
		},
		{
			SessionID:     "upload_session_metrics_paused_" + suffix,
			OwnerUserID:   "metrics-user-" + suffix,
			Status:        "paused",
			TotalBytes:    200,
			BytesReceived: 128,
			BytesVerified: 128,
		},
		{
			SessionID:      "upload_session_metrics_completed_" + suffix,
			OwnerUserID:    "metrics-user-" + suffix,
			Status:         "completed",
			TotalBytes:     300,
			BytesReceived:  300,
			BytesVerified:  300,
			BytesCommitted: 300,
		},
	} {
		if _, err := store.CreateUploadSession(ctx, input); err != nil {
			t.Fatalf("CreateUploadSession(%s): %v", input.SessionID, err)
		}
	}

	after, err := store.UploadSessionOperationalMetrics(ctx)
	if err != nil {
		t.Fatalf("UploadSessionOperationalMetrics after: %v", err)
	}
	delta := domain.UploadSessionOperationalMetrics{
		Total:          after.Total - before.Total,
		Active:         after.Active - before.Active,
		Paused:         after.Paused - before.Paused,
		Completed:      after.Completed - before.Completed,
		Failed:         after.Failed - before.Failed,
		Canceled:       after.Canceled - before.Canceled,
		Other:          after.Other - before.Other,
		BytesTotal:     after.BytesTotal - before.BytesTotal,
		BytesReceived:  after.BytesReceived - before.BytesReceived,
		BytesVerified:  after.BytesVerified - before.BytesVerified,
		BytesCommitted: after.BytesCommitted - before.BytesCommitted,
	}
	if delta.Total != 3 || delta.Active != 1 || delta.Paused != 1 || delta.Completed != 1 || delta.Failed != 0 || delta.Canceled != 0 || delta.Other != 0 {
		t.Fatalf("upload session metrics delta = %+v, want active/paused/completed session counts", delta)
	}
	if delta.BytesTotal != 600 || delta.BytesReceived != 492 || delta.BytesVerified != 460 || delta.BytesCommitted != 300 {
		t.Fatalf("upload session metrics byte delta = %+v, want summed bytes", delta)
	}
}

func TestPostgresStoreResourceCatalogFiltersByTags(t *testing.T) {
	ctx := context.Background()

	store := newPostgresTestStore(t)
	suffix := strings.ReplaceAll(domain.NewID("tags"), "-", "_")
	userID := "tag-user-" + suffix
	orgID := "tag-org-" + suffix
	now := domain.Now()
	for _, resource := range []domain.UpsertResourceInput{
		{
			ResourceID:   "file_tag_nph_" + suffix,
			OwnerUserID:  userID,
			OwnerOrgID:   orgID,
			OriginalName: "tagged-nph.nii.gz",
			ContentType:  "application/gzip",
			SizeBytes:    128,
			SourceType:   "upload",
			ResourceKind: "file",
			Status:       "active",
			CreatedAt:    now,
			Tags:         []string{"NPH", "Under 70", "MRI"},
		},
		{
			ResourceID:   "file_tag_control_" + suffix,
			OwnerUserID:  userID,
			OwnerOrgID:   orgID,
			OriginalName: "tagged-control.nii.gz",
			ContentType:  "application/gzip",
			SizeBytes:    64,
			SourceType:   "upload",
			ResourceKind: "file",
			Status:       "active",
			CreatedAt:    now.Add(time.Second),
			Tags:         []string{"control", "MRI"},
		},
	} {
		if _, err := store.UpsertResource(ctx, resource); err != nil {
			t.Fatalf("UpsertResource(%s): %v", resource.ResourceID, err)
		}
	}

	matches, err := store.ListResourcesForUser(ctx, domain.ResourceListInput{
		UserID: userID,
		OrgID:  orgID,
		Tags:   []string{"nph", "under 70"},
		Limit:  20,
	})
	if err != nil {
		t.Fatalf("ListResourcesForUser tag filter: %v", err)
	}
	if matches.TotalCount != 1 || len(matches.Resources) != 1 || matches.Resources[0].ResourceID != "file_tag_nph_"+suffix {
		t.Fatalf("tag-filtered resources = %+v, want only NPH under-70 resource", matches)
	}
	if got := matches.Resources[0].Tags; !reflect.DeepEqual(got, []string{"NPH", "Under 70", "MRI"}) {
		t.Fatalf("resource tags = %#v, want persisted display tags", got)
	}

	result, err := store.BulkTagResourcesForUser(ctx, domain.BulkTagResourcesInput{
		OwnerUserID: userID,
		OwnerOrgID:  orgID,
		ActorUserID: userID,
		ActorOrgID:  orgID,
		ResourceIDs: []string{"file_tag_nph_" + suffix, "file_tag_control_" + suffix},
		Tags:        []string{"reviewed", "NPH"},
	})
	if err != nil {
		t.Fatalf("BulkTagResourcesForUser: %v", err)
	}
	if result.UpdatedCount != 2 || len(result.Events) != 2 {
		t.Fatalf("bulk tag result = %+v, want two resources and audit events", result)
	}
	reviewed, err := store.ListResourcesForUser(ctx, domain.ResourceListInput{
		UserID: userID,
		OrgID:  orgID,
		Tags:   []string{"reviewed"},
		Limit:  20,
	})
	if err != nil {
		t.Fatalf("ListResourcesForUser reviewed tag: %v", err)
	}
	if reviewed.TotalCount != 2 || len(reviewed.Resources) != 2 {
		t.Fatalf("reviewed resources = %+v, want both tagged resources", reviewed)
	}
}

func TestPostgresStoreResourceCatalogFiltersScientificMetadata(t *testing.T) {
	ctx := context.Background()

	store := newPostgresTestStore(t)
	suffix := strings.ReplaceAll(domain.NewID("metadata"), "-", "_")
	userID := "metadata-user-" + suffix
	orgID := "metadata-org-" + suffix
	now := domain.Now()
	for _, resource := range []domain.UpsertResourceInput{
		{
			ResourceID:   "file_metadata_nph_under_70_" + suffix,
			OwnerUserID:  userID,
			OwnerOrgID:   orgID,
			OriginalName: "sub-001.nii.gz",
			ContentType:  "application/gzip",
			SizeBytes:    128,
			SourceType:   "upload",
			ResourceKind: "file",
			Status:       "active",
			CreatedAt:    now,
			Metadata: domain.JSONMap{
				"label":       "NPH",
				"format":      "nifti",
				"subject_age": float64(68),
			},
		},
		{
			ResourceID:   "file_metadata_nph_over_70_" + suffix,
			OwnerUserID:  userID,
			OwnerOrgID:   orgID,
			OriginalName: "sub-002.nii.gz",
			ContentType:  "application/gzip",
			SizeBytes:    128,
			SourceType:   "upload",
			ResourceKind: "file",
			Status:       "active",
			CreatedAt:    now.Add(time.Second),
			Metadata: domain.JSONMap{
				"label":       "NPH",
				"format":      "nifti",
				"subject_age": float64(74),
			},
		},
		{
			ResourceID:   "file_metadata_control_under_70_" + suffix,
			OwnerUserID:  userID,
			OwnerOrgID:   orgID,
			OriginalName: "sub-003.nii.gz",
			ContentType:  "application/gzip",
			SizeBytes:    128,
			SourceType:   "upload",
			ResourceKind: "file",
			Status:       "active",
			CreatedAt:    now.Add(2 * time.Second),
			Metadata: domain.JSONMap{
				"label":       "control",
				"format":      "nifti",
				"subject_age": float64(64),
			},
		},
	} {
		if _, err := store.UpsertResource(ctx, resource); err != nil {
			t.Fatalf("UpsertResource(%s): %v", resource.ResourceID, err)
		}
	}

	matches, err := store.ListResourcesForUser(ctx, domain.ResourceListInput{
		UserID: userID,
		OrgID:  orgID,
		MetadataFilters: []domain.ResourceMetadataFilter{
			{Path: "label", Operator: "eq", Value: "NPH"},
			{Path: "format", Operator: "eq", Value: "nifti"},
			{Path: "subject_age", Operator: "lt", Value: "70"},
		},
		Limit: 20,
	})
	if err != nil {
		t.Fatalf("ListResourcesForUser metadata filters: %v", err)
	}
	if matches.TotalCount != 1 || len(matches.Resources) != 1 || matches.Resources[0].ResourceID != "file_metadata_nph_under_70_"+suffix {
		t.Fatalf("metadata-filtered resources = %+v, want only NPH under-70 NIfTI", matches)
	}
}

func TestPostgresStoreResourceSearchParsesScientificPredicatesAndFilePatterns(t *testing.T) {
	ctx := context.Background()

	store := newPostgresTestStore(t)
	suffix := strconv.FormatInt(time.Now().UnixNano(), 36)
	userID := "pg-search-" + suffix
	orgID := "org-search-" + suffix
	now := time.Date(2026, 6, 27, 9, 0, 0, 0, time.UTC)
	for _, resource := range []domain.UpsertResourceInput{
		{
			ResourceID:   "file_old_64_" + suffix,
			OwnerUserID:  userID,
			OwnerOrgID:   orgID,
			OriginalName: "Norm_old_004_64yo.nii.gz",
			ContentType:  "application/gzip",
			SizeBytes:    128,
			SourceType:   "upload",
			ResourceKind: "file",
			Status:       "active",
			CreatedAt:    now,
			Metadata: domain.JSONMap{
				"label": "NPH",
				"image_header": domain.JSONMap{
					"reader":      "nifti-1",
					"array_dtype": "float32",
					"width":       float64(256),
				},
			},
		},
		{
			ResourceID:   "file_old_81_" + suffix,
			OwnerUserID:  userID,
			OwnerOrgID:   orgID,
			OriginalName: "Norm_old_001_81yo.nii.gz",
			ContentType:  "application/gzip",
			SizeBytes:    128,
			SourceType:   "upload",
			ResourceKind: "file",
			Status:       "active",
			CreatedAt:    now.Add(time.Second),
			Metadata: domain.JSONMap{
				"label": "control",
				"image_header": domain.JSONMap{
					"reader":      "nifti-1",
					"array_dtype": "uint16",
					"width":       float64(512),
				},
			},
		},
		{
			ResourceID:   "file_young_40_" + suffix,
			OwnerUserID:  userID,
			OwnerOrgID:   orgID,
			OriginalName: "Norm_young_005_40yo.nii.gz",
			ContentType:  "application/gzip",
			SizeBytes:    128,
			SourceType:   "upload",
			ResourceKind: "file",
			Status:       "active",
			CreatedAt:    now.Add(2 * time.Second),
			Metadata:     domain.JSONMap{"label": "NPH"},
		},
		{
			ResourceID:   "file_old_plain_72_" + suffix,
			OwnerUserID:  userID,
			OwnerOrgID:   orgID,
			OriginalName: "Norm_old_008_72.nii.gz",
			ContentType:  "application/gzip",
			SizeBytes:    128,
			SourceType:   "upload",
			ResourceKind: "file",
			Status:       "active",
			CreatedAt:    now.Add(-time.Second),
			Metadata:     domain.JSONMap{"label": "NPH"},
		},
		{
			ResourceID:   "file_photo_" + suffix,
			OwnerUserID:  userID,
			OwnerOrgID:   orgID,
			OriginalName: "prairie-camera.jpg",
			ContentType:  "image/jpeg",
			SizeBytes:    128,
			SourceType:   "upload",
			ResourceKind: "image",
			Status:       "active",
			CreatedAt:    now.Add(3 * time.Second),
			Metadata: domain.JSONMap{
				"exif": domain.JSONMap{
					"camera_model":    "Sony A1",
					"focal_length_mm": float64(35),
					"iso":             float64(800),
				},
				"image_header": domain.JSONMap{
					"format": "jpeg",
					"width":  float64(2048),
					"height": float64(1024),
				},
			},
		},
	} {
		if _, err := store.UpsertResource(ctx, resource); err != nil {
			t.Fatalf("UpsertResource(%s): %v", resource.ResourceID, err)
		}
	}

	ageMatches, err := store.ListResourcesForUser(ctx, domain.ResourceListInput{
		UserID: userID,
		OrgID:  orgID,
		Query:  "age > 60",
		Limit:  20,
	})
	if err != nil {
		t.Fatalf("ListResourcesForUser age query: %v", err)
	}
	if got := resourceIDs(ageMatches.Resources); !reflect.DeepEqual(got, []string{"file_old_81_" + suffix, "file_old_64_" + suffix, "file_old_plain_72_" + suffix}) {
		t.Fatalf("age query resources = %v, want filename-derived old subjects", got)
	}

	combined, err := store.ListResourcesForUser(ctx, domain.ResourceListInput{
		UserID: userID,
		OrgID:  orgID,
		Query:  "NPH age > 60",
		Limit:  20,
	})
	if err != nil {
		t.Fatalf("ListResourcesForUser combined query: %v", err)
	}
	if got := resourceIDs(combined.Resources); !reflect.DeepEqual(got, []string{"file_old_64_" + suffix, "file_old_plain_72_" + suffix}) {
		t.Fatalf("combined query resources = %v, want only NPH subject over 60", got)
	}

	nifti, err := store.ListResourcesForUser(ctx, domain.ResourceListInput{
		UserID: userID,
		OrgID:  orgID,
		Query:  "*.nii.gz",
		Limit:  20,
	})
	if err != nil {
		t.Fatalf("ListResourcesForUser glob query: %v", err)
	}
	if got := resourceIDs(nifti.Resources); !reflect.DeepEqual(got, []string{"file_young_40_" + suffix, "file_old_81_" + suffix, "file_old_64_" + suffix, "file_old_plain_72_" + suffix}) {
		t.Fatalf("glob query resources = %v, want NIfTI gz resources", got)
	}

	niftiFamily, err := store.ListResourcesForUser(ctx, domain.ResourceListInput{
		UserID: userID,
		OrgID:  orgID,
		Query:  "*.nii",
		Limit:  20,
	})
	if err != nil {
		t.Fatalf("ListResourcesForUser NIfTI-family glob query: %v", err)
	}
	if got := resourceIDs(niftiFamily.Resources); !reflect.DeepEqual(got, []string{"file_young_40_" + suffix, "file_old_81_" + suffix, "file_old_64_" + suffix, "file_old_plain_72_" + suffix}) {
		t.Fatalf("*.nii query resources = %v, want all NIfTI resources including .nii.gz", got)
	}

	headerMatches, err := store.ListResourcesForUser(ctx, domain.ResourceListInput{
		UserID: userID,
		OrgID:  orgID,
		Query:  "width > 1000",
		Limit:  20,
	})
	if err != nil {
		t.Fatalf("ListResourcesForUser header query: %v", err)
	}
	if got := resourceIDs(headerMatches.Resources); !reflect.DeepEqual(got, []string{"file_photo_" + suffix}) {
		t.Fatalf("header query resources = %v, want image header width match", got)
	}

	exifMatches, err := store.ListResourcesForUser(ctx, domain.ResourceListInput{
		UserID: userID,
		OrgID:  orgID,
		Query:  "focal_length > 30",
		Limit:  20,
	})
	if err != nil {
		t.Fatalf("ListResourcesForUser exif query: %v", err)
	}
	if got := resourceIDs(exifMatches.Resources); !reflect.DeepEqual(got, []string{"file_photo_" + suffix}) {
		t.Fatalf("EXIF query resources = %v, want focal-length match", got)
	}
}

func TestPostgresStoreBackfillsResourceSearchFactsForExistingResources(t *testing.T) {
	ctx := context.Background()

	store := newPostgresTestStore(t)
	suffix := strconv.FormatInt(time.Now().UnixNano(), 36)
	userID := "pg-search-backfill-" + suffix
	orgID := "org-search-backfill-" + suffix
	now := time.Date(2026, 6, 27, 11, 0, 0, 0, time.UTC)
	for _, resource := range []struct {
		id       string
		name     string
		metadata string
		created  time.Time
	}{
		{
			id:       "legacy_old_72_" + suffix,
			name:     "NPH_shunt_013_72yo.nii.gz",
			metadata: `{"label":"NPH"}`,
			created:  now,
		},
		{
			id:       "legacy_old_40_" + suffix,
			name:     "Norm_young_005_40yo.nii.gz",
			metadata: `{"label":"control"}`,
			created:  now.Add(time.Second),
		},
	} {
		_, err := store.pool.Exec(ctx, `
INSERT INTO control_resources (
  resource_id, owner_user_id, owner_org_id, original_name, content_type, size_bytes, source_type,
  resource_kind, status, created_at, updated_at, metadata
)
VALUES ($1, $2, $3, $4, 'application/gzip', 128, 'upload', 'file', 'active', $5, $5, $6::jsonb)`,
			resource.id,
			userID,
			orgID,
			resource.name,
			resource.created,
			resource.metadata,
		)
		if err != nil {
			t.Fatalf("insert legacy resource %s: %v", resource.id, err)
		}
	}

	if err := BackfillPostgresResourceSearchIndexes(ctx, store.pool); err != nil {
		t.Fatalf("BackfillPostgresResourceSearchIndexes: %v", err)
	}

	ageMatches, err := store.ListResourcesForUser(ctx, domain.ResourceListInput{
		UserID: userID,
		OrgID:  orgID,
		Query:  "age > 60",
		Limit:  20,
	})
	if err != nil {
		t.Fatalf("ListResourcesForUser age query: %v", err)
	}
	if got := resourceIDs(ageMatches.Resources); !reflect.DeepEqual(got, []string{"legacy_old_72_" + suffix}) {
		t.Fatalf("backfilled age query resources = %v, want legacy old subject", got)
	}

	niftiMatches, err := store.ListResourcesForUser(ctx, domain.ResourceListInput{
		UserID: userID,
		OrgID:  orgID,
		Query:  "*.nii",
		Limit:  20,
	})
	if err != nil {
		t.Fatalf("ListResourcesForUser NIfTI query: %v", err)
	}
	if got := resourceIDs(niftiMatches.Resources); !reflect.DeepEqual(got, []string{"legacy_old_40_" + suffix, "legacy_old_72_" + suffix}) {
		t.Fatalf("backfilled *.nii query resources = %v, want all legacy NIfTI resources", got)
	}
}

func TestPostgresStoreResourceCollectionBulkMembership(t *testing.T) {
	ctx := context.Background()

	store := newPostgresTestStore(t)
	suffix := strings.ReplaceAll(domain.NewID("test"), "-", "_")
	userID := "collection-user-" + suffix
	orgID := "collection-org-" + suffix
	now := domain.Now()
	resourceIDs := []string{"file_collection_a_" + suffix, "file_collection_b_" + suffix}
	for index, resourceID := range resourceIDs {
		if _, err := store.UpsertResource(ctx, domain.UpsertResourceInput{
			ResourceID:   resourceID,
			OriginalName: "collection-" + strconv.Itoa(index) + ".nii.gz",
			ResourceKind: "image",
			SourceType:   "upload",
			SizeBytes:    int64(10 + index),
			OwnerUserID:  userID,
			OwnerOrgID:   orgID,
			ProjectID:    "collection-project-" + suffix,
			Status:       "active",
			CreatedAt:    now.Add(time.Duration(index) * time.Second),
			UpdatedAt:    now.Add(time.Duration(index) * time.Second),
			Tags:         []string{[]string{"NPH", "MRI"}[index]},
			Metadata: domain.JSONMap{
				"data_agent": domain.JSONMap{
					"caption_resources": domain.JSONMap{
						"caption": "Folder searchable shunt imaging metadata.",
						"status":  "succeeded",
					},
				},
			},
		}); err != nil {
			t.Fatalf("UpsertResource(%s): %v", resourceID, err)
		}
	}

	collection, err := store.CreateResourceCollection(ctx, domain.CreateResourceCollectionInput{
		CollectionID:   "collection_" + suffix,
		OwnerUserID:    userID,
		OwnerOrgID:     orgID,
		ProjectID:      "collection-project-" + suffix,
		Name:           "Postgres NPH folder",
		CollectionType: "folder",
		CreatedAt:      now,
		UpdatedAt:      now,
	})
	if err != nil {
		t.Fatalf("CreateResourceCollection: %v", err)
	}
	added, err := store.AddResourcesToCollection(ctx, domain.AddResourcesToCollectionInput{
		CollectionID:  collection.CollectionID,
		OwnerUserID:   userID,
		OwnerOrgID:    orgID,
		ResourceIDs:   resourceIDs,
		AddedByUserID: userID,
		AddedAt:       now.Add(2 * time.Second),
	})
	if err != nil {
		t.Fatalf("AddResourcesToCollection: %v", err)
	}
	if added.AddedCount != 2 || added.Collection.ResourceCount != 2 {
		t.Fatalf("added = %+v, want two resource memberships", added)
	}
	page, err := store.ListResourceCollectionsForUser(ctx, domain.ResourceCollectionListInput{
		UserID: userID,
		OrgID:  orgID,
		Type:   "folder",
		Limit:  10,
	})
	if err != nil {
		t.Fatalf("ListResourceCollectionsForUser: %v", err)
	}
	if page.TotalCount != 1 || len(page.Collections) != 1 || page.Collections[0].ResourceCount != 2 {
		t.Fatalf("collection page = %+v, want one folder with two members", page)
	}
	members, err := store.ListResourcesForCollectionForUser(ctx, domain.ResourceCollectionResourceListInput{
		CollectionID: collection.CollectionID,
		UserID:       userID,
		OrgID:        orgID,
		Limit:        10,
	})
	if err != nil {
		t.Fatalf("ListResourcesForCollectionForUser: %v", err)
	}
	if members.TotalCount != 2 || len(members.Resources) != 2 || members.Resources[0].ResourceID != resourceIDs[0] || members.Resources[1].ResourceID != resourceIDs[1] {
		t.Fatalf("members = %+v, want inserted resources in collection order", members)
	}
	metadataMembers, err := store.ListResourcesForCollectionForUser(ctx, domain.ResourceCollectionResourceListInput{
		CollectionID: collection.CollectionID,
		UserID:       userID,
		OrgID:        orgID,
		Query:        "shunt imaging metadata",
		Limit:        10,
	})
	if err != nil {
		t.Fatalf("ListResourcesForCollectionForUser metadata query: %v", err)
	}
	if metadataMembers.TotalCount != 2 || len(metadataMembers.Resources) != 2 {
		t.Fatalf("metadata members = %+v, want both captioned collection resources", metadataMembers)
	}
	taggedMembers, err := store.ListResourcesForCollectionForUser(ctx, domain.ResourceCollectionResourceListInput{
		CollectionID: collection.CollectionID,
		UserID:       userID,
		OrgID:        orgID,
		Tags:         []string{"nph"},
		Limit:        10,
	})
	if err != nil {
		t.Fatalf("ListResourcesForCollectionForUser tag filter: %v", err)
	}
	if taggedMembers.TotalCount != 1 || len(taggedMembers.Resources) != 1 || taggedMembers.Resources[0].ResourceID != resourceIDs[0] {
		t.Fatalf("tagged members = %+v, want only NPH-tagged collection resource", taggedMembers)
	}
	if got := taggedMembers.Resources[0].Tags; !reflect.DeepEqual(got, []string{"NPH"}) {
		t.Fatalf("tagged member tags = %#v, want display tag from resource metadata", got)
	}
}

func uploadSessionEventRecordsContain(events []domain.UploadSessionEventRecord, eventType string) bool {
	for _, event := range events {
		if event.EventType == eventType {
			return true
		}
	}
	return false
}
