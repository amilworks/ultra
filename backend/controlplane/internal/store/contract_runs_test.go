package store

import (
	"maps"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

func runID(run domain.RunRecord) string { return run.RunID }

func artifactID(artifact domain.ArtifactRecord) string { return artifact.ArtifactID }

func hitRunID(hit domain.RunHistoryHit) string { return hit.RunID }

var runContract = []contractCase{
	{"a run starts queued and keeps its artifacts", func(c contract) {
		run := c.newRun(c.newThread(domain.NewID("user")))
		if run.RunID == "" || run.Status != domain.RunStatusQueued || run.StartedAt != nil {
			c.Fatalf("run = %+v", run)
		}
		created, err := c.store.CreateArtifact(c.Context(), domain.CreateArtifactInput{
			RunID: run.RunID, ThreadID: run.ThreadID, Kind: "report", Path: "outputs/report.md", Title: "Report",
			MimeType: "text/markdown", SizeBytes: 42, SHA256: "abc123", Metadata: domain.JSONMap{"source": "stub"},
		})
		c.must(err)
		listed, err := c.store.ListRunArtifactsForUser(c.Context(), run.RunID, run.UserID, 10)
		c.must(err)
		c.lists(idsOf(listed, artifactID), created.ArtifactID)
		if listed[0].Path != "outputs/report.md" || listed[0].SizeBytes != 42 || listed[0].Metadata["source"] != "stub" {
			c.Fatalf("artifact = %+v", listed[0])
		}
	}},

	{"a request key starts one run", func(c contract) {
		thread := c.newThread(domain.NewID("user"))
		start := func(goal string, key string) (domain.RunRecord, error) {
			return c.store.CreateRun(c.Context(), domain.CreateRunInput{
				ThreadID: thread.ThreadID, UserID: thread.UserID, Goal: goal, Metadata: domain.JSONMap{"idempotency_key": key},
			})
		}
		first, err := start("first", "same-key")
		c.must(err)
		_, err = start("again", "same-key")
		c.refuses(err, ErrConflict)
		_, err = start("without a key", "")
		c.must(err)
		_, err = start("without a key", "")
		c.must(err)
		found, ok, err := c.store.FindRunByIdempotencyKey(c.Context(), thread.ThreadID, thread.UserID, "same-key")
		c.must(err)
		if !ok || found.RunID != first.RunID || found.Goal != "first" {
			c.Fatalf("run of the key = %+v, %v", found, ok)
		}
	}},

	{"sending a job does not change a run that was read before", func(c contract) {
		run := c.newRun(c.newThread(domain.NewID("user")))
		sent, err := c.store.MarkRunDispatched(c.Context(), run.RunID, time.Time{})
		c.must(err)
		if sent.Metadata["job_dispatched_at"] == nil || run.Metadata["job_dispatched_at"] != nil {
			c.Fatalf("sent run = %+v, read before = %+v", sent.Metadata, run.Metadata)
		}
	}},

	{"runs of the same moment are listed by id", func(c contract) {
		thread := c.newThread(domain.NewID("user"))
		ids := make([]string, 0, 5)
		for range cap(ids) {
			ids = append(ids, c.finishedRun(thread, "42 cells").RunID)
		}
		c.sameMoment("runs", ids)
		ofThread, err := c.store.ListRuns(c.Context(), thread.ThreadID, "", 0, 0)
		c.must(err)
		c.listsByID(idsOf(ofThread, runID), ids)
		found, err := c.store.SearchRunHistoryForUser(c.Context(), thread.UserID, domain.RunHistorySearchOptions{})
		c.must(err)
		c.listsByID(idsOf(found, hitRunID), ids)
	}},

	{"without a limit, a list of runs has a first page", func(c contract) {
		thread := c.newThread(domain.NewID("user"))
		for range threadPageSize + 1 {
			c.newRun(thread)
		}
		runs, err := c.store.ListRuns(c.Context(), thread.ThreadID, "", 0, 0)
		c.must(err)
		if len(runs) != threadPageSize {
			c.Fatalf("listed %d runs, want %d", len(runs), threadPageSize)
		}
	}},

	{"artifacts of the same moment are listed by id", func(c contract) {
		run := c.newRun(c.newThread(domain.NewID("user")))
		ids := make([]string, 0, 5)
		for range cap(ids) {
			ids = append(ids, c.newArtifact(run, "report.md").ArtifactID)
		}
		c.sameMoment("artifacts", ids)
		listed, err := c.store.ListRunArtifactsForUser(c.Context(), run.RunID, run.UserID, 0)
		c.must(err)
		c.listsByID(idsOf(listed, artifactID), ids)
	}},

	{"a run ends once", func(c contract) {
		run := c.newRun(c.newThread(domain.NewID("user")))
		ended, err := c.store.UpdateRunStatus(c.Context(), run.RunID, domain.RunStatusSucceeded, "final answer", "")
		c.must(err)
		if ended.CompletedAt == nil {
			c.Fatalf("ended run = %+v", ended)
		}
		for status, text := range map[domain.RunStatus]string{domain.RunStatusRunning: "", domain.RunStatusFailed: "late failure"} {
			after, err := c.store.UpdateRunStatus(c.Context(), run.RunID, status, "", text)
			c.must(err)
			if after.Status != domain.RunStatusSucceeded || after.ResponseText != "final answer" || after.Error != "" || !after.CompletedAt.Equal(*ended.CompletedAt) {
				c.Fatalf("after a late %q: %+v", status, after)
			}
		}
	}},

	{"a late answer completes a run that ended without one", func(c contract) {
		run := c.newRun(c.newThread(domain.NewID("user")))
		_, err := c.store.UpdateRunStatus(c.Context(), run.RunID, domain.RunStatusSucceeded, "", "")
		c.must(err)
		for range 2 {
			completed, err := c.store.CompleteRun(c.Context(), domain.CompleteRunInput{RunID: run.RunID, ResponseText: "42 cells"})
			c.must(err)
			if completed.Status != domain.RunStatusSucceeded || completed.ResponseText != "42 cells" {
				c.Fatalf("completed run = %+v", completed)
			}
		}
		messages, err := c.store.ListThreadMessages(c.Context(), run.ThreadID)
		c.must(err)
		c.lists(idsOf(messages, messageContent), run.Goal, "42 cells")
		if messages[1].Role != "assistant" || messages[1].RunID != run.RunID {
			c.Fatalf("answer = %+v", messages[1])
		}
	}},

	{"a lease keeps other workers out until it expires", func(c contract) {
		run := c.newRun(c.newThread(domain.NewID("user")))
		now := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
		take := func(worker string, after time.Duration) (domain.RunLeaseRecord, error) {
			return c.store.AcquireRunLease(c.Context(), domain.AcquireRunLeaseInput{
				RunID: run.RunID, WorkerID: worker, TTL: time.Minute, Now: now.Add(after),
			})
		}
		first, err := take("worker-a", 0)
		c.must(err)
		if first.LeaseToken == "" || first.WorkerID != "worker-a" || !first.LeaseExpiresAt.Equal(now.Add(time.Minute)) {
			c.Fatalf("lease = %+v", first)
		}
		leased, err := c.store.GetRun(c.Context(), run.RunID)
		c.must(err)
		if leased.Status != domain.RunStatusRunning || leased.StartedAt == nil {
			c.Fatalf("leased run = %+v", leased)
		}
		_, err = take("worker-b", 30*time.Second)
		c.refuses(err, ErrConflict)

		second, err := take("worker-b", 2*time.Minute)
		c.must(err)
		if second.WorkerID != "worker-b" || second.LeaseToken == first.LeaseToken || !second.LeaseExpiresAt.Equal(now.Add(3*time.Minute)) {
			c.Fatalf("second lease = %+v", second)
		}
		if !second.CreatedAt.Equal(first.CreatedAt) {
			c.Fatalf("the run was first leased at %s, not %s", first.CreatedAt, second.CreatedAt)
		}
		_, err = c.store.RenewRunLease(c.Context(), domain.RenewRunLeaseInput{
			RunID: run.RunID, LeaseToken: first.LeaseToken, TTL: time.Minute, Now: now.Add(2 * time.Minute),
		})
		c.refuses(err, ErrConflict)
	}},

	{"only its token renews and releases a lease", func(c contract) {
		run := c.newRun(c.newThread(domain.NewID("user")))
		now := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
		lease, err := c.store.AcquireRunLease(c.Context(), domain.AcquireRunLeaseInput{RunID: run.RunID, WorkerID: "worker-a", TTL: time.Minute, Now: now})
		c.must(err)
		renew := func(token string, after time.Duration) (domain.RunLeaseRecord, error) {
			return c.store.RenewRunLease(c.Context(), domain.RenewRunLeaseInput{
				RunID: run.RunID, LeaseToken: token, TTL: time.Minute, Now: now.Add(after),
			})
		}
		_, err = renew("wrong-token", 30*time.Second)
		c.refuses(err, ErrConflict)
		// Nobody took the run over while the control plane was away: the worker goes on.
		renewed, err := renew(lease.LeaseToken, time.Hour)
		c.must(err)
		if !renewed.LeaseExpiresAt.Equal(now.Add(time.Hour + time.Minute)) {
			c.Fatalf("renewed lease = %+v", renewed)
		}
		c.refuses(c.store.ReleaseRunLease(c.Context(), domain.ReleaseRunLeaseInput{RunID: run.RunID, LeaseToken: "wrong-token"}), ErrConflict)
		c.must(c.store.ReleaseRunLease(c.Context(), domain.ReleaseRunLeaseInput{RunID: run.RunID, LeaseToken: lease.LeaseToken}))
		_, err = c.store.AcquireRunLease(c.Context(), domain.AcquireRunLeaseInput{RunID: run.RunID, WorkerID: "worker-b", TTL: time.Minute, Now: now.Add(time.Hour)})
		c.must(err)
	}},

	{"clearing a lease ends it for its holder", func(c contract) {
		run := c.newRun(c.newThread(domain.NewID("user")))
		lease, err := c.store.AcquireRunLease(c.Context(), domain.AcquireRunLeaseInput{RunID: run.RunID, WorkerID: "worker-a", TTL: time.Hour})
		c.must(err)
		cleared, ok, err := c.store.ClearRunLease(c.Context(), run.RunID)
		c.must(err)
		if !ok || cleared.LeaseToken != lease.LeaseToken || cleared.WorkerID != "worker-a" {
			c.Fatalf("cleared lease = %+v, %v", cleared, ok)
		}
		_, err = c.store.RenewRunLease(c.Context(), domain.RenewRunLeaseInput{RunID: run.RunID, LeaseToken: lease.LeaseToken, TTL: time.Hour})
		c.refuses(err, ErrConflict)
		_, err = c.store.AcquireRunLease(c.Context(), domain.AcquireRunLeaseInput{RunID: run.RunID, WorkerID: "worker-b", TTL: time.Hour})
		c.must(err)
	}},

	{"the history search finds every word, as it is written", func(c contract) {
		thread := c.newThread(domain.NewID("user"))
		snake := c.finishedRun(thread, "The column is cell_count.")
		c.finishedRun(thread, "The column is cellxcount.")
		percent := c.finishedRun(thread, "50% of the cells")
		c.finishedRun(thread, "50 of the cells")
		// Longer than the part of a word that the search compares, in a script
		// that takes three bytes a character.
		word := strings.Repeat("細胞計數", 20)
		long := c.finishedRun(thread, word)
		for query, want := range map[string]domain.RunRecord{"CELL_COUNT column": snake, "50%": percent, word: long} {
			hits, err := c.store.SearchRunHistoryForUser(c.Context(), thread.UserID, domain.RunHistorySearchOptions{Query: query})
			c.must(err)
			c.lists(idsOf(hits, hitRunID), want.RunID)
		}
	}},

	{"the history search quotes whole characters", func(c contract) {
		thread := c.newThread(domain.NewID("user"))
		c.finishedRun(thread, "a"+strings.Repeat("細", runHistorySnippetChars))
		hits, err := c.store.SearchRunHistoryForUser(c.Context(), thread.UserID, domain.RunHistorySearchOptions{})
		c.must(err)
		if want := "a" + strings.Repeat("細", runHistorySnippetChars-1); len(hits) != 1 || hits[0].ResponseSnippet != want {
			c.Fatalf("hits = %+v", hits)
		}
	}},

	{"the history search never returns more than a page", func(c contract) {
		thread := c.newThread(domain.NewID("user"))
		for range runHistoryPageSize + 1 {
			c.finishedRun(thread, "42 cells")
		}
		for _, limit := range []int{0, 1000} {
			hits, err := c.store.SearchRunHistoryForUser(c.Context(), thread.UserID, domain.RunHistorySearchOptions{Limit: limit})
			c.must(err)
			if len(hits) != runHistoryPageSize {
				c.Fatalf("limit %d returned %d runs, want %d", limit, len(hits), runHistoryPageSize)
			}
		}
	}},

	{"what a run read in the notes stays in its conversation", func(c contract) {
		userID := domain.NewID("user")
		private := c.newThread(userID)
		withNote, err := c.store.CreateRun(c.Context(), domain.CreateRunInput{
			ThreadID: private.ThreadID, UserID: userID, Goal: "Use my note",
			Metadata: domain.JSONMap{"selection_context": domain.JSONMap{
				domain.NoteAccessSelectionKey: domain.JSONMap{"mode": "search", "notes": []any{}},
			}},
		})
		c.must(err)
		if withNote.Metadata[domain.NotePrivacyLineageMetadataKey] != true {
			c.Fatalf("metadata of the run with a note = %+v", withNote.Metadata)
		}
		withNote, err = c.store.CompleteRun(c.Context(), domain.CompleteRunInput{RunID: withNote.RunID, ResponseText: domain.NewID("private")})
		c.must(err)
		// A run written before the mark existed has only the selection of the
		// note, and what came after it nothing at all.
		c.unmarkNoteLineage(withNote)
		followUp := c.newRun(private)
		if !domain.RunHasNotePrivacyLineage(followUp) || domain.RunHasNoteAccessSelection(followUp) {
			c.Fatalf("metadata of the follow-up = %+v", followUp.Metadata)
		}
		followUp, err = c.store.CompleteRun(c.Context(), domain.CompleteRunInput{RunID: followUp.RunID, ResponseText: domain.NewID("private")})
		c.must(err)
		c.unmarkNoteLineage(followUp)

		claimed := domain.JSONMap{domain.NotePrivacyLineageMetadataKey: true}
		ordinary, err := c.store.CreateRun(c.Context(), domain.CreateRunInput{
			ThreadID: c.newThread(userID).ThreadID, UserID: userID, Goal: "Other work", Metadata: claimed,
		})
		c.must(err)
		if domain.RunHasNotePrivacyLineage(ordinary) || claimed[domain.NotePrivacyLineageMetadataKey] != true {
			c.Fatalf("the caller marked the run (%+v), or its metadata were changed (%+v)", ordinary.Metadata, claimed)
		}
		ordinary, err = c.store.CompleteRun(c.Context(), domain.CompleteRunInput{RunID: ordinary.RunID, ResponseText: domain.NewID("ordinary")})
		c.must(err)

		for _, run := range []domain.RunRecord{withNote, followUp} {
			hits, err := c.store.SearchRunHistoryForUser(c.Context(), userID, domain.RunHistorySearchOptions{Query: run.ResponseText})
			c.must(err)
			c.lists(idsOf(hits, hitRunID))
		}
		hits, err := c.store.SearchRunHistoryForUser(c.Context(), userID, domain.RunHistorySearchOptions{Query: ordinary.ResponseText})
		c.must(err)
		c.lists(idsOf(hits, hitRunID), ordinary.RunID)

		want := map[string]string{withNote.RunID: "", followUp.RunID: "", ordinary.RunID: ordinary.ResponseText}
		quoted := map[string]string{}
		everybodys, err := c.store.ListRuns(c.Context(), "", "", 0, 0)
		c.must(err)
		for _, run := range everybodys {
			if _, mine := want[run.RunID]; mine {
				quoted[run.RunID] = run.ResponseText
			}
		}
		if !maps.Equal(quoted, want) {
			c.Fatalf("a list over all conversations quotes %v, want %v", quoted, want)
		}
		inside, err := c.store.ListRuns(c.Context(), private.ThreadID, "", 0, 0)
		c.must(err)
		if len(inside) != 2 || inside[0].ResponseText != followUp.ResponseText || inside[1].ResponseText != withNote.ResponseText {
			c.Fatalf("runs in their conversation = %+v", inside)
		}
	}},
}

func (c contract) unmarkNoteLineage(run domain.RunRecord) {
	c.Helper()
	switch store := c.store.(type) {
	case *MemoryStore:
		store.mu.Lock()
		defer store.mu.Unlock()
		delete(store.runs[run.RunID].Metadata, domain.NotePrivacyLineageMetadataKey)
	case *PostgresStore:
		_, err := store.pool.Exec(c.Context(), `UPDATE control_runs SET metadata = metadata - $2 WHERE run_id = $1`, run.RunID, domain.NotePrivacyLineageMetadataKey)
		c.must(err)
	}
}
