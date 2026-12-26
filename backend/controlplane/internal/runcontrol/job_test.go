package runcontrol

import (
	"context"
	"encoding/json"
	"os"
	"reflect"
	"testing"

	"github.com/jackc/pgx/v5/pgxpool"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

// The jobs of a run say what the run stores, the first one as well as a repeated one.
func TestEveryJobOfARunHasTheInputsOfTheRun(t *testing.T) {
	test := func(t *testing.T, db Store) {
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
	}
	t.Run("memory", func(t *testing.T) { test(t, store.NewMemoryStore()) })
	t.Run("postgres", func(t *testing.T) {
		dsn := os.Getenv("ULTRA_CONTROL_TEST_DATABASE_URL")
		if dsn == "" {
			t.Skip("ULTRA_CONTROL_TEST_DATABASE_URL is not set")
		}
		pool, err := pgxpool.New(context.Background(), dsn)
		if err != nil {
			t.Fatal(err)
		}
		defer pool.Close()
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
