package store

import (
	"slices"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

func threadID(thread domain.ThreadRecord) string { return thread.ThreadID }

func messageContent(message domain.ThreadMessage) string { return message.Content }

var threadContract = []contractCase{
	{"only its owner sees a conversation and what is in it", func(c contract) {
		alice, bob := domain.NewID("user"), domain.NewID("user")
		thread := c.newThread(alice, "Segment these images.")
		run := c.newRun(thread)
		event := c.newEvent(run, "message.delta")
		artifact := c.newArtifact(run, "report.md")
		c.newRun(c.newThread(bob))

		threads, err := c.store.ListThreadsForUser(c.Context(), alice, 10, 0, "")
		c.must(err)
		c.lists(idsOf(threads.Threads, threadID), thread.ThreadID)

		for what, read := range map[string]func(userID string) error{
			"thread": func(userID string) error {
				_, err := c.store.GetThreadForUser(c.Context(), thread.ThreadID, userID)
				return err
			},
			"messages": func(userID string) error {
				_, err := c.store.ListThreadMessagesForUser(c.Context(), thread.ThreadID, userID)
				return err
			},
			"run": func(userID string) error { _, err := c.store.GetRunForUser(c.Context(), run.RunID, userID); return err },
			"events": func(userID string) error {
				_, err := c.store.ListRunEventsForUser(c.Context(), run.RunID, userID, 10)
				return err
			},
			"events after": func(userID string) error {
				_, err := c.store.ListRunEventsAfterForUser(c.Context(), run.RunID, userID, event.Sequence-1, 10)
				return err
			},
			"artifacts": func(userID string) error {
				_, err := c.store.ListRunArtifactsForUser(c.Context(), run.RunID, userID, 10)
				return err
			},
			"artifact": func(userID string) error {
				_, err := c.store.GetArtifactForUser(c.Context(), artifact.ArtifactID, userID)
				return err
			},
		} {
			c.Run(what, func(t *testing.T) {
				contract{t, c.store}.must(read(alice))
				contract{t, c.store}.refuses(read(bob), ErrNotFound)
			})
		}
	}},

	{"conversations are listed from the one that was used last", func(c contract) {
		userID := domain.NewID("user")
		var ids []string
		for range 4 {
			ids = append(ids, c.newThread(userID).ThreadID)
			time.Sleep(time.Millisecond)
		}
		page, err := c.store.ListThreadsForUser(c.Context(), userID, 2, 1, "")
		c.must(err)
		c.lists(idsOf(page.Threads, threadID), ids[2], ids[1])
		if page.TotalCount != len(ids) || page.Limit != 2 || page.Offset != 1 {
			c.Fatalf("page = %d conversations, limit %d, offset %d", page.TotalCount, page.Limit, page.Offset)
		}
	}},

	{"conversations of the same moment are listed by id", func(c contract) {
		userID := domain.NewID("user")
		ids := make([]string, 0, 5)
		for range cap(ids) {
			ids = append(ids, c.newThread(userID).ThreadID)
		}
		c.sameMoment("threads", ids)
		mine, err := c.store.ListThreadsForUser(c.Context(), userID, 0, 0, "")
		c.must(err)
		c.listsByID(idsOf(mine.Threads, threadID), ids)
		page, err := c.store.ListThreadsForUser(c.Context(), userID, 2, 1, "")
		c.must(err)
		c.lists(idsOf(page.Threads, threadID), slices.Sorted(slices.Values(ids))[1:3]...)
	}},

	{"without a limit, a list of conversations has a first page", func(c contract) {
		userID := domain.NewID("user")
		for range threadPageSize + 1 {
			c.newThread(userID)
		}
		page, err := c.store.ListThreadsForUser(c.Context(), userID, 0, -1, "")
		c.must(err)
		if len(page.Threads) != threadPageSize || page.TotalCount != threadPageSize+1 || page.Limit != threadPageSize || page.Offset != 0 {
			c.Fatalf("page = %d of %d conversations, limit %d, offset %d", len(page.Threads), page.TotalCount, page.Limit, page.Offset)
		}
	}},

	{"messages keep the order in which they were written", func(c contract) {
		opening := []string{"one", "two", "three", "four", "five", "six"}
		thread := c.newThread(domain.NewID("user"), opening...)
		run, err := c.store.CreateRun(c.Context(), domain.CreateRunInput{
			ThreadID: thread.ThreadID, UserID: thread.UserID, Goal: "seven", Messages: userMessages("seven", "eight"),
		})
		c.must(err)
		messages, err := c.store.ListThreadMessages(c.Context(), thread.ThreadID)
		c.must(err)
		c.lists(idsOf(messages, messageContent), append(opening, "seven", "eight")...)
		for index, message := range messages {
			// They are read back by time, so two of one call must not share it.
			if index > 0 && index != len(opening) && !message.CreatedAt.After(messages[index-1].CreatedAt) {
				c.Fatalf("message %d is not later than the one before it: %s, %s", index, messages[index-1].CreatedAt, message.CreatedAt)
			}
			if want := map[bool]string{true: run.RunID}[index >= len(opening)]; message.RunID != want {
				c.Fatalf("message %d belongs to run %q, want %q", index, message.RunID, want)
			}
		}
	}},

	{"what a person removed from a conversation is no longer listed", func(c contract) {
		thread := c.newThread(domain.NewID("user"), "one", "two", "three")
		stored, err := c.store.ListThreadMessages(c.Context(), thread.ThreadID)
		c.must(err)
		elsewhere := c.newThread(thread.UserID, "one")
		other, err := c.store.ListThreadMessages(c.Context(), elsewhere.ThreadID)
		c.must(err)
		run, err := c.store.CreateRun(c.Context(), domain.CreateRunInput{
			ThreadID: thread.ThreadID, UserID: thread.UserID, Goal: "four", Messages: userMessages("four"),
			RemovedMessageIDs: []string{stored[1].MessageID, other[0].MessageID},
		})
		c.must(err)

		listed, err := c.store.ListThreadMessagesForUser(c.Context(), thread.ThreadID, thread.UserID)
		c.must(err)
		c.lists(idsOf(listed, messageContent), "one", "three", "four")
		page, more, err := c.store.ListThreadMessagePageForUser(c.Context(), thread.ThreadID, thread.UserID, listed[2].MessageID, 1)
		c.must(err)
		c.lists(idsOf(page, messageContent), "three")
		if !more {
			c.Fatal("the page does not say that there is an older message")
		}
		stored, err = c.store.ListThreadMessages(c.Context(), thread.ThreadID)
		c.must(err)
		c.lists(idsOf(stored, messageContent), "one", "two", "three", "four")
		for index, message := range stored {
			if want := map[bool]time.Time{true: run.CreatedAt}[index == 1]; !message.RemovedAt.Equal(want) {
				c.Fatalf("%q was removed at %s, want %s", message.Content, message.RemovedAt, want)
			}
		}
		other, err = c.store.ListThreadMessagesForUser(c.Context(), elsewhere.ThreadID, thread.UserID)
		c.must(err)
		c.lists(idsOf(other, messageContent), "one") // a message of another conversation stays
	}},

	{"a new conversation has no run yet", func(c contract) {
		thread, err := c.store.CreateThread(c.Context(), domain.CreateThreadInput{
			UserID: domain.NewID("user"), InitialMessages: []domain.ThreadMessage{{Role: "assistant", Content: "Hello.", RunID: "run_elsewhere"}},
		})
		c.must(err)
		messages, err := c.store.ListThreadMessages(c.Context(), thread.ThreadID)
		c.must(err)
		if len(messages) != 1 || messages[0].RunID != "" {
			c.Fatalf("messages = %+v", messages)
		}
	}},

	{"deleting a conversation leaves nothing behind", func(c contract) {
		userID := domain.NewID("user")
		thread := c.newThread(userID, "Something that has to go.")
		run := c.newRun(thread)
		event := c.newEvent(run, "run.started")
		artifact := c.newArtifact(run, "figure.png")
		usage := domain.RecordRunTokenUsageInput{RunID: run.RunID, UsageEventID: "usage-1", UserID: userID, InputTokens: 100, OutputTokens: 20}
		_, _, err := c.store.RecordRunTokenUsage(c.Context(), usage)
		c.must(err)
		_, _, err = c.store.FinalizeRunTokenUsage(c.Context(), domain.FinalizeRunTokenUsageInput{RunID: run.RunID})
		c.must(err)
		steer := steerMessage(run, "Look at the second channel.")
		_, err = c.store.CreateRunSteerMessage(c.Context(), steer)
		c.must(err)
		kept := c.newRun(c.newThread(userID))
		file := c.newFile(someone{userID: userID}, domain.UpsertResourceInput{})

		_, err = c.store.HardDeleteThreadForUser(c.Context(), thread.ThreadID, domain.NewID("user"))
		c.refuses(err, ErrNotFound)
		_, err = c.store.GetThreadForUser(c.Context(), thread.ThreadID, userID)
		c.must(err)

		// The files of the runs are not in the store: the caller removes them.
		erased, err := c.store.HardDeleteThreadForUser(c.Context(), thread.ThreadID, userID)
		c.must(err)
		c.lists(erased.RunIDs, run.RunID)
		c.lists(erased.ArtifactURIs, artifact.StorageURI)

		_, err = c.store.GetThread(c.Context(), thread.ThreadID)
		c.refuses(err, ErrNotFound)
		_, err = c.store.GetRun(c.Context(), run.RunID)
		c.refuses(err, ErrNotFound)
		_, err = c.store.GetArtifactForUser(c.Context(), artifact.ArtifactID, userID)
		c.refuses(err, ErrNotFound)
		if _, found, err := c.store.GetRunEvent(c.Context(), event.EventID); err != nil || found {
			c.Fatalf("event found = %v, %v", found, err)
		}
		if messages, err := c.store.ListThreadMessages(c.Context(), thread.ThreadID); err == nil && len(messages) > 0 {
			c.Fatalf("messages = %+v", messages)
		}
		// These two have no foreign key to the run, so nothing removes them on its
		// own. A record that is gone can be written again.
		if _, inserted, err := c.store.RecordRunTokenUsage(c.Context(), usage); err != nil || !inserted {
			c.Fatalf("token usage was left behind (%v)", err)
		}
		if _, finalized, err := c.store.FinalizeRunTokenUsage(c.Context(), domain.FinalizeRunTokenUsageInput{RunID: run.RunID}); err != nil || !finalized {
			c.Fatalf("the mark of the counted run was left behind (%v)", err)
		}
		steer.RunID, steer.ThreadID = kept.RunID, kept.ThreadID
		_, err = c.store.CreateRunSteerMessage(c.Context(), steer)
		c.must(err)

		_, err = c.store.GetResourceForUser(c.Context(), file.ResourceID, userID, "")
		c.must(err)
		_, err = c.store.HardDeleteThreadForUser(c.Context(), thread.ThreadID, userID)
		c.refuses(err, ErrNotFound)
	}},

	{"steering ends when the barrier closes", func(c contract) {
		run := c.newRun(c.newThread(domain.NewID("user")))
		first, second := steerMessage(run, "Look at the second channel."), steerMessage(run, "And count them.")
		first.FileIDs = []string{"file_a", "file_b"}
		second.CreatedAt = first.CreatedAt.Add(time.Second)
		for _, input := range []domain.CreateRunSteerMessageInput{first, second, first} {
			stored, err := c.store.CreateRunSteerMessage(c.Context(), input)
			c.must(err)
			if stored.SteerID != input.SteerID || stored.Content != input.Content || !slices.Equal(stored.FileIDs, input.FileIDs) || stored.Status != domain.RunSteerStatusPending {
				c.Fatalf("stored = %+v, want %+v", stored, input)
			}
		}
		elsewhere := steerMessage(c.newRun(c.newThread(domain.NewID("user"))), "Not yours.")
		elsewhere.SteerID = first.SteerID
		_, err := c.store.CreateRunSteerMessage(c.Context(), elsewhere)
		c.refuses(err, ErrConflict)

		for _, first := range []bool{true, false} {
			record, changed, err := c.store.MarkRunSteerMessageApplied(c.Context(), run.RunID, second.SteerID, second.CreatedAt)
			c.must(err)
			if changed != first || record.Status != domain.RunSteerStatusApplied || record.AppliedAt == nil {
				c.Fatalf("applied = %+v, changed %v, want %v", record, changed, first)
			}
		}
		pending, err := c.store.CloseRunSteerBarrier(c.Context(), run.RunID, time.Time{})
		c.must(err)
		c.lists(idsOf(pending, steerID), first.SteerID)
		late := steerMessage(run, "Too late.")
		late.CreatedAt = second.CreatedAt.Add(time.Second)
		_, err = c.store.CreateRunSteerMessage(c.Context(), late)
		c.refuses(err, ErrSteeringClosed)

		c.must(c.store.OpenRunSteerBarrier(c.Context(), run.RunID))
		_, err = c.store.CreateRunSteerMessage(c.Context(), late)
		c.must(err)
		missed, err := c.store.MarkPendingRunSteerMessagesMissed(c.Context(), run.RunID, time.Time{})
		c.must(err)
		if len(missed) != 2 {
			c.Fatalf("missed = %+v", missed)
		}
		all, err := c.store.ListRunSteerMessages(c.Context(), run.RunID)
		c.must(err)
		c.lists(idsOf(all, steerID), first.SteerID, second.SteerID, late.SteerID)
		messages, err := c.store.ListThreadMessages(c.Context(), run.ThreadID)
		c.must(err)
		c.lists(idsOf(messages, messageContent), run.Goal, first.Content, second.Content, late.Content)
	}},
}

func steerID(message domain.RunSteerMessageRecord) string { return message.SteerID }

func steerMessage(run domain.RunRecord, content string) domain.CreateRunSteerMessageInput {
	return domain.CreateRunSteerMessageInput{
		SteerID: domain.NewID("steer"), RunID: run.RunID, ThreadID: run.ThreadID, UserID: run.UserID,
		MessageID: domain.NewID("msg"), Content: content, CreatedAt: domain.Now(),
	}
}
