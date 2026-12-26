package store

import (
	"slices"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

func eventKind(event domain.RunEventRecord) string { return event.EventKind }

func eventSequences(events []domain.RunEventRecord) []int64 {
	sequences := make([]int64, 0, len(events))
	for _, event := range events {
		sequences = append(sequences, event.Sequence)
	}
	return sequences
}

func workerEvent(run domain.RunRecord, number int64, message string) domain.AppendRunEventInput {
	return domain.AppendRunEventInput{
		EventID: domain.NewID("event"), RunID: run.RunID, ThreadID: run.ThreadID, EventKind: "message.delta",
		SourceSequence: number, Message: message,
	}
}

var eventContract = []contractCase{
	{"events are numbered in the order in which they are stored", func(c contract) {
		run := c.newRun(c.newThread(domain.NewID("user")))
		for number := range 5 {
			event, err := c.store.AppendRunEvent(c.Context(), domain.AppendRunEventInput{
				RunID: run.RunID, ThreadID: run.ThreadID, EventKind: "message.delta", Payload: domain.JSONMap{"text": "word"},
			})
			c.must(err)
			if event.EventID == "" || event.Sequence != int64(number+1) || event.Payload["text"] != "word" {
				c.Fatalf("event %d = %+v", number+1, event)
			}
		}
		for name, page := range map[string]struct {
			after int64
			limit int
			want  []int64
		}{
			"the middle":      {after: 2, limit: 2, want: []int64{3, 4}},
			"the end":         {after: 4, limit: 10, want: []int64{5}},
			"nothing is left": {after: 5, limit: 10, want: []int64{}},
		} {
			c.Run(name, func(t *testing.T) {
				c := contract{t, c.store}
				for _, list := range []func() ([]domain.RunEventRecord, error){
					func() ([]domain.RunEventRecord, error) {
						return c.store.ListRunEventsAfter(c.Context(), run.RunID, page.after, page.limit)
					},
					func() ([]domain.RunEventRecord, error) {
						return c.store.ListRunEventsAfterForUser(c.Context(), run.RunID, run.UserID, page.after, page.limit)
					},
				} {
					events, err := list()
					c.must(err)
					if got := eventSequences(events); !slices.Equal(got, page.want) {
						c.Fatalf("listed %v, want %v", got, page.want)
					}
				}
			})
		}
	}},

	{"without a limit, a list of events has a first page", func(c contract) {
		run := c.newRun(c.newThread(domain.NewID("user")))
		for range runRecordPageSize + 1 {
			c.newEvent(run, "message.delta")
		}
		after, err := c.store.ListRunEventsAfterForUser(c.Context(), run.RunID, run.UserID, 0, 0)
		c.must(err)
		if len(after) != runRecordPageSize || after[0].Sequence != 1 {
			c.Fatalf("listed %d events from number %d, want %d from 1", len(after), after[0].Sequence, runRecordPageSize)
		}
		// The list for a page shows the latest events.
		latest, err := c.store.ListRunEventsForUser(c.Context(), run.RunID, run.UserID, 0)
		c.must(err)
		if len(latest) != runRecordPageSize || latest[0].Sequence != 2 {
			c.Fatalf("listed %d events from number %d, want %d from 2", len(latest), latest[0].Sequence, runRecordPageSize)
		}
	}},

	{"an event id is stored once, whichever run it names", func(c contract) {
		thread := c.newThread(domain.NewID("user"))
		run, other := c.newRun(thread), c.newRun(thread)
		event := workerEvent(run, 10, "as it was")
		first, err := c.store.AppendRunEvent(c.Context(), event)
		c.must(err)
		for _, named := range []domain.RunRecord{run, other} {
			again := workerEvent(named, 11, "changed")
			again.EventID = event.EventID
			_, err = c.store.AppendRunEvent(c.Context(), again)
			c.refuses(err, ErrConflict)
			stored, outcome, err := c.store.AppendRunEventIfRunActive(c.Context(), again)
			c.must(err)
			if outcome != RunEventAppendOutcomeDuplicate || stored.RunID != run.RunID || stored.Message != "as it was" {
				c.Fatalf("outcome = %v, event = %+v", outcome, stored)
			}
		}
		stored, found, err := c.store.GetRunEvent(c.Context(), event.EventID)
		c.must(err)
		if !found || stored.RunID != run.RunID || stored.Sequence != first.Sequence {
			c.Fatalf("event = %+v, %v", stored, found)
		}
		next := c.newEvent(run, "run.canceled")
		if next.Sequence != first.Sequence+1 {
			c.Fatalf("a refused event took a number: %d follows %d", next.Sequence, first.Sequence)
		}
	}},

	{"a worker's number is stored once", func(c contract) {
		run := c.newRun(c.newThread(domain.NewID("user")))
		first, err := c.store.AppendRunEvent(c.Context(), workerEvent(run, 10, "as it was"))
		c.must(err)
		_, err = c.store.AppendRunEvent(c.Context(), workerEvent(run, 10, "another"))
		c.refuses(err, ErrConflict)
		_, _, err = c.store.AppendRunEventIfRunActive(c.Context(), workerEvent(run, 10, "another"))
		c.refuses(err, ErrConflict)
		stored, found, err := c.store.GetRunEventBySourceSequence(c.Context(), run.RunID, 10)
		c.must(err)
		if !found || stored.EventID != first.EventID || stored.SourceSequence != 10 {
			c.Fatalf("event = %+v, %v", stored, found)
		}
		_, err = c.store.AppendRunEvent(c.Context(), workerEvent(c.newRun(c.newThread(domain.NewID("user"))), 10, "of another run"))
		c.must(err)
	}},

	{"an event of the control plane takes no worker's number", func(c contract) {
		run := c.newRun(c.newThread(domain.NewID("user")))
		// The second event of the worker is the first that arrives.
		_, err := c.store.AppendRunEvent(c.Context(), workerEvent(run, 2, "second"))
		c.must(err)
		own := c.newEvent(run, "run.requeued")
		if own.Sequence != 2 {
			c.Fatalf("event = %+v", own)
		}
		_, outcome, err := c.store.AppendRunEventIfRunActive(c.Context(), workerEvent(run, 3, "third"))
		c.must(err)
		if outcome != RunEventAppendOutcomeAppended {
			c.Fatalf("outcome of the worker's next event = %v", outcome)
		}
		for name, list := range map[string]func() ([]domain.RunEventRecord, error){
			"the latest": func() ([]domain.RunEventRecord, error) { return c.store.ListRunEvents(c.Context(), run.RunID, 10) },
			"the latest for its user": func() ([]domain.RunEventRecord, error) {
				return c.store.ListRunEventsForUser(c.Context(), run.RunID, run.UserID, 10)
			},
			"after": func() ([]domain.RunEventRecord, error) {
				return c.store.ListRunEventsAfter(c.Context(), run.RunID, 0, 10)
			},
			"after for its user": func() ([]domain.RunEventRecord, error) {
				return c.store.ListRunEventsAfterForUser(c.Context(), run.RunID, run.UserID, 0, 10)
			},
		} {
			events, err := list()
			c.must(err)
			numbers := make([]int64, 0, len(events))
			for _, event := range events {
				numbers = append(numbers, event.SourceSequence)
			}
			if !slices.Equal(numbers, []int64{2, 0, 3}) {
				c.Fatalf("%s: the worker's numbers are %v", name, numbers)
			}
		}
	}},

	{"a run that ended takes no more events", func(c contract) {
		run := c.newRun(c.newThread(domain.NewID("user")))
		event := workerEvent(run, 10, "in time")
		if _, outcome, err := c.store.AppendRunEventIfRunActive(c.Context(), event); err != nil || outcome != RunEventAppendOutcomeAppended {
			c.Fatalf("outcome = %v, %v", outcome, err)
		}
		_, err := c.store.UpdateRunStatus(c.Context(), run.RunID, domain.RunStatusCanceled, "", "stopped")
		c.must(err)
		if _, outcome, err := c.store.AppendRunEventIfRunActive(c.Context(), workerEvent(run, 11, "late")); err != nil || outcome != RunEventAppendOutcomeDropped {
			c.Fatalf("outcome of a late event = %v, %v", outcome, err)
		}
		// A worker that got no answer sends the event again: what follows from it
		// can then be done again too.
		if stored, outcome, err := c.store.AppendRunEventIfRunActive(c.Context(), event); err != nil || outcome != RunEventAppendOutcomeDuplicate || stored.Message != "in time" {
			c.Fatalf("outcome of a repeated event = %v, %v, %+v", outcome, err, stored)
		}
		unknown := workerEvent(domain.RunRecord{RunID: domain.NewID("run")}, 1, "")
		if _, outcome, err := c.store.AppendRunEventIfRunActive(c.Context(), unknown); err != nil || outcome != RunEventAppendOutcomeDropped {
			c.Fatalf("outcome of an event without a run = %v, %v", outcome, err)
		}
	}},

	{"pruning removes the text of ended runs and no number is given twice", func(c contract) {
		thread := c.newThread(domain.NewID("user"))
		kinds := []string{"message.delta", "subagent.message.delta"}
		ended, active := c.newRun(thread), c.newRun(thread)
		for _, kind := range []string{"tool_call.started", "message.delta", "run.token_usage", "subagent.message.delta", "message.delta"} {
			c.newEvent(ended, kind)
			c.newEvent(active, kind)
		}
		_, err := c.store.UpdateRunStatus(c.Context(), ended.RunID, domain.RunStatusSucceeded, "done", "")
		c.must(err)

		_, err = c.store.PruneRunEventDeltas(c.Context(), time.Now().Add(-time.Hour), kinds, 1000)
		c.must(err)
		events, err := c.store.ListRunEvents(c.Context(), ended.RunID, 10)
		c.must(err)
		if len(events) != 5 {
			c.Fatalf("a run that just ended has %d events, want all 5", len(events))
		}
		pruned, err := c.store.PruneRunEventDeltas(c.Context(), time.Now().Add(time.Hour), kinds, 1000)
		c.must(err)
		if pruned < 3 {
			c.Fatalf("pruned %d events, want these 3", pruned)
		}
		events, err = c.store.ListRunEvents(c.Context(), ended.RunID, 10)
		c.must(err)
		c.lists(idsOf(events, eventKind), "tool_call.started", "run.token_usage")
		events, err = c.store.ListRunEvents(c.Context(), active.RunID, 10)
		c.must(err)
		if len(events) != 5 {
			c.Fatalf("an active run has %d events, want all 5", len(events))
		}
		if next := c.newEvent(ended, "run.completed"); next.Sequence != 6 {
			c.Fatalf("number after pruning = %d, want 6", next.Sequence)
		}
	}},

	{"pruning takes no more than its share", func(c contract) {
		run := c.newRun(c.newThread(domain.NewID("user")))
		kind := domain.NewID("message")
		for range 10 {
			c.newEvent(run, kind)
		}
		_, err := c.store.UpdateRunStatus(c.Context(), run.RunID, domain.RunStatusFailed, "", "boom")
		c.must(err)
		pruned, err := c.store.PruneRunEventDeltas(c.Context(), time.Now().Add(time.Hour), []string{kind}, 4)
		c.must(err)
		events, err := c.store.ListRunEvents(c.Context(), run.RunID, 10)
		c.must(err)
		if pruned != 4 || len(events) != 6 {
			c.Fatalf("pruned %d events, %d are left", pruned, len(events))
		}
	}},
}
