package runcontrol

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/testdb"
)

// The jobs of a run say what the run stores, the first one as well as a repeated one.
func TestEveryJobOfARunHasTheInputsOfTheRun(t *testing.T) {
	onEachStore(t, func(t *testing.T, db Store) {
		ctx := context.Background()
		bus := eventbus.NewMemoryBus()
		service := NewService(db, bus)
		owner := domain.NewID("owner")
		thread, err := service.CreateThread(ctx, CreateThreadRequest{UserID: owner, Title: "Cells"})
		if err != nil {
			t.Fatal(err)
		}
		run, err := service.CreateRun(ctx, CreateRunRequest{
			ThreadID:              thread.ThreadID,
			UserID:                owner,
			Goal:                  "Count the cells.",
			RemoteMutationIntents: []domain.RemoteMutationIntent{domain.RemoteMutationIntentBisqueUpload},
			Messages:              []domain.ThreadMessage{{Role: "user", Content: "Count the cells."}},
			FileIDs:               []string{"file-1"},
			KnowledgeContext:      domain.JSONMap{"paper": "arxiv:2509.26626"},
			SelectionContext:      domain.JSONMap{"source": "sidebar"},
			ReasoningMode:         "deep",
			Budgets:               domain.JSONMap{"max_tool_calls": 3},
			ResourceDescriptors:   []domain.JSONMap{{"type": "upload", "resource_id": "file-1"}},
			Metadata: domain.JSONMap{
				"user_timezone":       "Europe/Berlin",
				"dataset_uris":        []string{"bisque://dataset/2"},
				"resource_uris":       []string{"bisque://resource/2"},
				"selected_tool_names": []string{"python"},
				"workflow_hint":       domain.JSONMap{"id": "cells"},
				"benchmark":           domain.JSONMap{"suite": "cells"},
			},
		})
		if err != nil {
			t.Fatal(err)
		}
		first := jobFields(t, <-bus.Jobs())

		if _, err := service.RequeueRun(ctx, RequeueRunRequest{
			RunID: run.RunID,
			Metadata: domain.JSONMap{
				"recovery":            "worker_lost",
				"user_timezone":       "Asia/Tokyo",
				"file_ids":            []string{"file-2"},
				"resource_uris":       []string{"bisque://resource/2"},
				"selected_tool_names": []string{"python"},
				"reasoning_mode":      "fast",
			},
		}); err != nil {
			t.Fatal(err)
		}
		repeated := jobFields(t, <-bus.Jobs())

		if !reflect.DeepEqual(first["file_ids"], []any{"file-1"}) || first["resource_uris"] != nil ||
			first["reasoning_mode"] != "deep" {
			t.Errorf("first job = %v, want the inputs of the request", first)
		}
		metadata := repeated["metadata"].(map[string]any)
		if metadata["recovery"] != "worker_lost" {
			t.Errorf("metadata of the repeated job = %v, want what the dispatch added", metadata)
		}
		for _, own := range []string{"recovery", "requeue_reason", "requeue_dispatch_id", "job_dispatched_at"} {
			delete(metadata, own)
		}
		// The conversation comes from the request first and from the thread later, where
		// its messages have an id and a time.
		for _, own := range []string{"dispatch_id", "messages"} {
			delete(first, own)
			delete(repeated, own)
		}
		if !reflect.DeepEqual(first, repeated) {
			t.Errorf("first job    %v\nrepeated job %v", first, repeated)
		}
	})
}

// The first job of a run holds the chat as it was sent, a later one is built from the thread.
func TestARepeatedJobHoldsTheChatThatWasSent(t *testing.T) {
	onEachStore(t, func(t *testing.T, db Store) {
		ctx := t.Context()
		bus := eventbus.NewMemoryBus()
		service := NewService(db, bus)
		owner := domain.NewID("owner")
		thread, err := service.CreateThread(ctx, CreateThreadRequest{UserID: owner, Title: "Cells"})
		if err != nil {
			t.Fatal(err)
		}
		for _, chat := range [][]string{ // a question and an answer in turn
			{"one"},
			{"one", "answer to one", "two"},
			{"one", "answer to one", "three"}, // "two" was changed
			{"one", "answer to one", "three", "answer to three", "four"},
			{"one", "answer to one", "three", "answer to three", "four"},   // asked again
			{"three", "answer to three", "four", "answer to four", "five"}, // the first question was removed
			{"three", "answer to three", "four", "answer to four", "five", "answer to five", "six"},
		} {
			question := chat[len(chat)-1]
			var messages []domain.ThreadMessage
			for index, text := range chat {
				messages = append(messages, domain.ThreadMessage{Role: []string{"user", "assistant"}[index%2], Content: text})
			}
			run, err := service.CreateRun(ctx, CreateRunRequest{ThreadID: thread.ThreadID, UserID: owner, Goal: question, Messages: messages})
			if err != nil {
				t.Fatal(err)
			}
			if _, err := service.RequeueRun(ctx, RequeueRunRequest{RunID: run.RunID}); err != nil {
				t.Fatal(err)
			}
			for _, name := range []string{"first", "repeated"} {
				if got := contents((<-bus.Jobs()).Messages); !slices.Equal(got, chat) {
					t.Errorf("%s job of %q holds %q", name, chat, got)
				}
			}
			if _, err := service.IngestRunEvent(ctx, domain.AppendRunEventInput{
				RunID: run.RunID, ThreadID: thread.ThreadID, EventKind: domain.EventRunCompleted,
				Payload: domain.JSONMap{"response_text": "answer to " + question},
			}); err != nil {
				t.Fatal(err)
			}
			current, err := db.ListThreadMessagesForUser(ctx, thread.ThreadID, owner)
			if err != nil {
				t.Fatal(err)
			}
			if got, want := contents(current), append(chat, "answer to "+question); !slices.Equal(got, want) {
				t.Errorf("the thread lists %q after %q", got, want)
			}
		}
		stored, err := db.ListThreadMessages(ctx, thread.ThreadID)
		if err != nil {
			t.Fatal(err)
		}
		if got, want := contents(stored), []string{
			"one", "answer to one", "two", "answer to two", "three", "answer to three", "four", "answer to four",
			"answer to four", "five", "answer to five", "six", "answer to six",
		}; !slices.Equal(got, want) {
			t.Errorf("the thread keeps %q, want everything that was said once: %q", got, want)
		}
	})
}

func contents(messages []domain.ThreadMessage) []string {
	texts := make([]string, 0, len(messages))
	for _, message := range messages {
		texts = append(texts, message.Content)
	}
	return texts
}

// queueWithLimit takes a job up to this size, as NATS does.
type queueWithLimit struct {
	*eventbus.MemoryBus
	bytes int
}

func (q queueWithLimit) PublishJob(ctx context.Context, job eventbus.Job) error {
	if encoded, err := json.Marshal(job); err != nil || len(encoded) > q.bytes {
		return errors.Join(err, eventbus.ErrMessageTooLarge)
	}
	return q.MemoryBus.PublishJob(ctx, job)
}

func TestAChatThatIsTooLongForTheQueueStaysOutOfTheJob(t *testing.T) {
	onEachStore(t, func(t *testing.T, db Store) {
		ctx := t.Context()
		bus := queueWithLimit{eventbus.NewMemoryBus(), 20_000}
		service := NewService(db, bus)
		owner := domain.NewID("owner")
		start := func(messages ...domain.ThreadMessage) (domain.RunRecord, error) {
			thread, err := service.CreateThread(ctx, CreateThreadRequest{UserID: owner, Title: "Cells"})
			if err != nil {
				t.Fatal(err)
			}
			return service.CreateRun(ctx, CreateRunRequest{
				ThreadID: thread.ThreadID, UserID: owner, Goal: "And now?", FileIDs: []string{"file-1"}, Messages: messages,
			})
		}
		question := domain.ThreadMessage{Role: "user", Content: "And now?"}
		long := domain.ThreadMessage{Role: "user", Content: strings.Repeat("a", bus.bytes)}

		if _, err := start(question); err != nil {
			t.Fatal(err)
		}
		if job := <-bus.Jobs(); job.MessagesOmitted || len(job.Messages) != 1 {
			t.Errorf("job of a short chat = %+v, want the message in it", job)
		}

		run, err := start(long, domain.ThreadMessage{Role: "assistant", Content: "That is long."}, question)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := service.RequeueRun(ctx, RequeueRunRequest{RunID: run.RunID}); err != nil {
			t.Fatal(err)
		}
		whole, err := service.RunJob(ctx, run)
		if err != nil {
			t.Fatal(err)
		}
		if len(whole.Messages) != 3 || whole.Messages[0].Content != long.Content || whole.Messages[2].Content != question.Content {
			t.Errorf("the worker can ask for %d messages, want the whole chat", len(whole.Messages))
		}
		for _, name := range []string{"first", "repeated"} {
			job := <-bus.Jobs()
			if !job.MessagesOmitted || len(job.Messages) != 0 {
				t.Errorf("%s job of a long chat has %d messages, omitted = %v", name, len(job.Messages), job.MessagesOmitted)
			}
			if job.RunID != run.RunID || job.Goal != "And now?" || !slices.Equal(job.FileIDs, []string{"file-1"}) {
				t.Errorf("%s job of a long chat = %+v, want everything but the messages", name, job)
			}
		}

		// The thread does not hold the messages of an internal run, so nobody could ask for them.
		long.Role = "tool"
		if run, err := start(long); !errors.Is(err, ErrJobTooLarge) || run.Status != domain.RunStatusFailed {
			t.Errorf("internal run = %s, %v, want ErrJobTooLarge", run.Status, err)
		}
	})
}

func onEachStore(t *testing.T, test func(*testing.T, Store)) {
	t.Run("memory", func(t *testing.T) { test(t, store.NewMemoryStore()) })
	t.Run("postgres", func(t *testing.T) {
		pool := testdb.Pool(t)
		if err := store.ApplyPostgresSchema(context.Background(), pool); err != nil {
			t.Fatal(err)
		}
		test(t, store.NewPostgresStore(pool))
	})
}

// jobFields is a job as the worker reads it.
func jobFields(t *testing.T, job eventbus.Job) map[string]any {
	t.Helper()
	encoded, err := json.Marshal(job)
	if err != nil {
		t.Fatal(err)
	}
	var fields map[string]any
	if err := json.Unmarshal(encoded, &fields); err != nil {
		t.Fatal(err)
	}
	return fields
}

// A new input of a run fails this test until it has a value here and its key is reserved.
func TestFreeFormMetadataCannotSetAnInputOfARun(t *testing.T) {
	t.Parallel()
	request := CreateRunRequest{
		ThreadID:              "thread-1",
		UserID:                "ada",
		Goal:                  "Count the cells.",
		RemoteMutationIntents: []domain.RemoteMutationIntent{domain.RemoteMutationIntentBisqueUpload},
		Messages:              []domain.ThreadMessage{{Role: "user", Content: "Count the cells."}},
		FileIDs:               []string{"file-1"},
		ResourceURIs:          []string{"bisque://resource/1"},
		DatasetURIs:           []string{"bisque://dataset/1"},
		SelectedToolNames:     []string{"python"},
		KnowledgeContext:      domain.JSONMap{"paper": "arxiv:2509.26626"},
		WorkflowHint:          domain.JSONMap{"id": "cells"},
		SelectionContext: domain.CanonicalNoteAccessSelection(nil, domain.NoteAccessScope{
			Mode: domain.NoteAccessModeSearch,
		}),
		ReasoningMode:              "deep",
		Budgets:                    domain.JSONMap{"max_tool_calls": 3},
		Benchmark:                  domain.JSONMap{"suite": "cells"},
		ResourceDescriptors:        []domain.JSONMap{{"type": "upload", "resource_id": "file-1"}},
		BisqueAccountBinding:       domain.JSONMap{"session_sha256": "digest"},
		BisqueSessionID:            "session-1",
		ModelNotesProposalsEnabled: true,
		IdempotencyKey:             "key-1",
		Metadata:                   domain.JSONMap{"user_timezone": "Europe/Berlin"},
	}
	fields := reflect.ValueOf(request)
	for index := range fields.NumField() {
		if fields.Field(index).IsZero() {
			t.Errorf("%s has no value in this test", fields.Type().Field(index).Name)
		}
	}
	if free := withoutReservedMetadata(buildRunMetadata(request)); !reflect.DeepEqual(free, request.Metadata) {
		t.Errorf("free-form metadata can set %v, want only %v", free, request.Metadata)
	}
}

// A follow-up is often about the files of the messages before it. The worker chooses the
// helpers of a run by its files, so every job names these, too.
func TestAJobNamesTheFilesOfTheMessagesBefore(t *testing.T) {
	onEachStore(t, func(t *testing.T, db Store) {
		ctx := context.Background()
		bus := eventbus.NewMemoryBus()
		service := NewService(db, bus)
		owner := domain.NewID("owner")
		thread, err := service.CreateThread(ctx, CreateThreadRequest{UserID: owner, Title: "Cells"})
		if err != nil {
			t.Fatal(err)
		}
		chat := []domain.ThreadMessage{}
		ask := func(goal string, files ...domain.JSONMap) (domain.RunRecord, eventbus.Job) {
			t.Helper()
			chat = append(chat, domain.ThreadMessage{Role: "user", Content: goal})
			run, err := service.CreateRun(ctx, CreateRunRequest{
				ThreadID: thread.ThreadID, UserID: owner, Goal: goal, Messages: chat, ResourceDescriptors: files,
				Metadata: domain.JSONMap{"earlier_files": []domain.JSONMap{{"original_name": "invented.tif"}}},
			})
			if err != nil {
				t.Fatal(err)
			}
			chat = append(chat, domain.ThreadMessage{Role: "assistant", Content: "Answer to: " + goal})
			return run, <-bus.Jobs()
		}
		file := func(name, kind string) domain.JSONMap {
			return domain.JSONMap{
				"type": "selected_resource", "file_id": "file-" + name, "original_name": name, "resource_kind": kind,
				"metadata": domain.JSONMap{"path": "/uploads/" + name},
			}
		}
		plate, counts := file("plate.tif", "image"), file("counts.csv", "table")

		if _, job := ask("Describe the plate.", plate); job.EarlierFiles != nil {
			t.Errorf("the first message of a chat has earlier files: %v", job.EarlierFiles)
		}
		ask("Compare it with the counts.", counts, plate)
		run, job := ask("And the second well?")
		want := []domain.JSONMap{
			{"original_name": "counts.csv", "resource_kind": "table"},
			{"original_name": "plate.tif", "resource_kind": "image"},
		}
		if !reflect.DeepEqual(job.EarlierFiles, want) {
			t.Errorf("earlier files = %v, want %v", job.EarlierFiles, want)
		}
		if _, err := service.RequeueRun(ctx, RequeueRunRequest{RunID: run.RunID}); err != nil {
			t.Fatal(err)
		}
		if again := <-bus.Jobs(); !reflect.DeepEqual(again.EarlierFiles, want) {
			t.Errorf("earlier files of the repeated job = %v, want %v", again.EarlierFiles, want)
		}

		// The person removes the message with the counts, and all that came after it.
		chat = chat[:2]
		if _, job := ask("Only the plate, please."); !reflect.DeepEqual(job.EarlierFiles, want[1:]) {
			t.Errorf("earlier files after a message was removed = %v, want %v", job.EarlierFiles, want[1:])
		}

		many := make([]domain.JSONMap, 2*maxEarlierFiles)
		for index := range many {
			many[index] = file(fmt.Sprintf("tile-%d.tif", index), "image")
		}
		ask("Look at these tiles.", many...)
		if _, job := ask("Which one is the sharpest?"); len(job.EarlierFiles) != maxEarlierFiles {
			t.Errorf("a job names %d earlier files, want at most %d", len(job.EarlierFiles), maxEarlierFiles)
		}
	})
}
