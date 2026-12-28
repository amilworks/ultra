package store

import (
	"context"
	"encoding/json"
	"errors"
	"reflect"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

func resourceIDs(resources []domain.ResourceRecord) []string {
	ids := make([]string, 0, len(resources))
	for _, resource := range resources {
		ids = append(ids, resource.ResourceID)
	}
	return ids
}

func TestMemoryStoreRunEventPayloadIsImmutableAcrossBoundaries(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	type namedStringSlice []string
	type namedStringMap map[string]string
	type cyclicPayloadMap map[string]any
	type definedPointerTarget struct {
		Value  string
		Values []string
	}
	type definedPointer *definedPointerTarget
	type definedPointerHolder struct {
		Pointer definedPointer
	}
	type pointerCycle struct {
		Next *pointerCycle
	}
	type payloadStruct struct {
		Values   []string
		Metadata map[string]string
	}
	type payloadWithHiddenReference struct {
		hidden []string
	}

	newStoreAndRun := func(t *testing.T) (*MemoryStore, domain.RunRecord) {
		t.Helper()
		store := NewMemoryStore()
		thread, err := store.CreateThread(ctx, domain.CreateThreadInput{
			UserID: "payload-owner",
			Title:  "Run-event payload isolation",
		})
		if err != nil {
			t.Fatalf("CreateThread: %v", err)
		}
		run, err := store.CreateRun(ctx, domain.CreateRunInput{
			ThreadID: thread.ThreadID,
			UserID:   "payload-owner",
			Goal:     "Verify run-event payload isolation",
		})
		if err != nil {
			t.Fatalf("CreateRun: %v", err)
		}
		return store, run
	}
	payloadFor := func(value string) domain.JSONMap {
		var nilSlice []string
		var nilMap map[string]string
		var nilNamedMap namedStringMap
		var nilRawMessage json.RawMessage
		var nilPointer *payloadStruct
		return domain.JSONMap{
			"domain_map": domain.JSONMap{
				"plain_map": map[string]any{
					"slice": []any{domain.JSONMap{"value": value}},
				},
			},
			"slice":            []any{map[string]any{"value": value}},
			"number":           float64(42.5),
			"boolean":          true,
			"null":             nil,
			"typed_slice":      []string{value},
			"named_slice":      namedStringSlice{value},
			"typed_map":        map[string]string{"value": value},
			"named_map":        namedStringMap{"value": value},
			"domain_map_slice": []domain.JSONMap{{"value": value}},
			"raw_message":      json.RawMessage(`{"stable":true}`),
			"pointer": &payloadStruct{
				Values:   []string{value},
				Metadata: map[string]string{"value": value},
			},
			"array":           [1][]string{{value}},
			"nil_slice":       nilSlice,
			"nil_map":         nilMap,
			"nil_named_map":   nilNamedMap,
			"nil_raw_message": nilRawMessage,
			"nil_pointer":     nilPointer,
		}
	}
	mutatePayload := func(t *testing.T, payload domain.JSONMap) {
		t.Helper()
		payload["domain_map"].(domain.JSONMap)["plain_map"].(map[string]any)["slice"].([]any)[0].(domain.JSONMap)["value"] = "mutated"
		payload["slice"].([]any)[0].(map[string]any)["value"] = "mutated"
		payload["number"] = float64(-1)
		payload["typed_slice"].([]string)[0] = "mutated"
		payload["named_slice"].(namedStringSlice)[0] = "mutated"
		payload["typed_map"].(map[string]string)["value"] = "mutated"
		payload["named_map"].(namedStringMap)["value"] = "mutated"
		payload["domain_map_slice"].([]domain.JSONMap)[0]["value"] = "mutated"
		payload["raw_message"].(json.RawMessage)[0] = '['
		payload["pointer"].(*payloadStruct).Values[0] = "mutated"
		payload["pointer"].(*payloadStruct).Metadata["value"] = "mutated"
		payload["array"].([1][]string)[0][0] = "mutated"
	}
	appendEvent := func(t *testing.T, store *MemoryStore, run domain.RunRecord, eventID string, sourceSequence int64, value string) domain.RunEventRecord {
		t.Helper()
		event, err := store.AppendRunEvent(ctx, domain.AppendRunEventInput{
			EventID:        eventID,
			SourceSequence: sourceSequence,
			RunID:          run.RunID,
			ThreadID:       run.ThreadID,
			EventKind:      "payload.test",
			Payload:        payloadFor(value),
		})
		if err != nil {
			t.Fatalf("AppendRunEvent: %v", err)
		}
		return event
	}
	assertStoredPayload := func(t *testing.T, store *MemoryStore, eventID string, value string) {
		t.Helper()
		event, ok, err := store.GetRunEvent(ctx, eventID)
		if err != nil {
			t.Fatalf("GetRunEvent: %v", err)
		}
		if !ok {
			t.Fatalf("GetRunEvent(%q) not found", eventID)
		}
		if want := payloadFor(value); !reflect.DeepEqual(event.Payload, want) {
			t.Fatalf("stored payload = %#v, want %#v", event.Payload, want)
		}
		if event.Payload["nil_slice"].([]string) != nil {
			t.Fatalf("nested typed nil slice = %#v, want nil", event.Payload["nil_slice"])
		}
		if event.Payload["nil_map"].(map[string]string) != nil {
			t.Fatalf("nested typed nil map = %#v, want nil", event.Payload["nil_map"])
		}
		if event.Payload["nil_named_map"].(namedStringMap) != nil {
			t.Fatalf("nested named nil map = %#v, want nil", event.Payload["nil_named_map"])
		}
		if event.Payload["nil_raw_message"].(json.RawMessage) != nil {
			t.Fatalf("nested nil raw message = %#v, want nil", event.Payload["nil_raw_message"])
		}
		if event.Payload["nil_pointer"].(*payloadStruct) != nil {
			t.Fatalf("nested typed nil pointer = %#v, want nil", event.Payload["nil_pointer"])
		}
		encoded, err := json.Marshal(event.Payload)
		if err != nil {
			t.Fatalf("json.Marshal payload: %v", err)
		}
		var encodedFields map[string]json.RawMessage
		if err := json.Unmarshal(encoded, &encodedFields); err != nil {
			t.Fatalf("json.Unmarshal encoded payload: %v", err)
		}
		for _, key := range []string{"nil_slice", "nil_map", "nil_named_map", "nil_raw_message", "nil_pointer"} {
			if got := string(encodedFields[key]); got != "null" {
				t.Fatalf("encoded %s = %s, want null", key, got)
			}
		}
	}
	findEvent := func(t *testing.T, events []domain.RunEventRecord, eventID string) domain.RunEventRecord {
		t.Helper()
		for _, event := range events {
			if event.EventID == eventID {
				return event
			}
		}
		t.Fatalf("event %q not found in page", eventID)
		return domain.RunEventRecord{}
	}

	t.Run("original input after append", func(t *testing.T) {
		store, run := newStoreAndRun(t)
		payload := payloadFor("input")
		event, err := store.AppendRunEvent(ctx, domain.AppendRunEventInput{
			EventID:   "event-input",
			RunID:     run.RunID,
			ThreadID:  run.ThreadID,
			EventKind: "payload.test",
			Payload:   payload,
		})
		if err != nil {
			t.Fatalf("AppendRunEvent: %v", err)
		}
		mutatePayload(t, payload)
		assertStoredPayload(t, store, event.EventID, "input")
	})

	t.Run("AppendRunEvent return", func(t *testing.T) {
		store, run := newStoreAndRun(t)
		event := appendEvent(t, store, run, "event-append", 0, "append")
		mutatePayload(t, event.Payload)
		assertStoredPayload(t, store, event.EventID, "append")
	})

	t.Run("AppendRunEventIfRunActive appended return", func(t *testing.T) {
		store, run := newStoreAndRun(t)
		event, outcome, err := store.AppendRunEventIfRunActive(ctx, domain.AppendRunEventInput{
			EventID:   "event-active",
			RunID:     run.RunID,
			ThreadID:  run.ThreadID,
			EventKind: "payload.test",
			Payload:   payloadFor("active"),
		})
		if err != nil {
			t.Fatalf("AppendRunEventIfRunActive: %v", err)
		}
		if outcome != RunEventAppendOutcomeAppended {
			t.Fatalf("outcome = %q, want %q", outcome, RunEventAppendOutcomeAppended)
		}
		mutatePayload(t, event.Payload)
		assertStoredPayload(t, store, event.EventID, "active")
	})

	t.Run("original input after AppendRunEventIfRunActive", func(t *testing.T) {
		store, run := newStoreAndRun(t)
		payload := payloadFor("active input")
		event, outcome, err := store.AppendRunEventIfRunActive(ctx, domain.AppendRunEventInput{
			EventID:   "event-active-input",
			RunID:     run.RunID,
			ThreadID:  run.ThreadID,
			EventKind: "payload.test",
			Payload:   payload,
		})
		if err != nil {
			t.Fatalf("AppendRunEventIfRunActive: %v", err)
		}
		if outcome != RunEventAppendOutcomeAppended {
			t.Fatalf("outcome = %q, want %q", outcome, RunEventAppendOutcomeAppended)
		}
		mutatePayload(t, payload)
		assertStoredPayload(t, store, event.EventID, "active input")
	})

	t.Run("AppendRunEventIfRunActive duplicate return", func(t *testing.T) {
		store, run := newStoreAndRun(t)
		original, outcome, err := store.AppendRunEventIfRunActive(ctx, domain.AppendRunEventInput{
			EventID:   "event-duplicate",
			RunID:     run.RunID,
			ThreadID:  run.ThreadID,
			EventKind: "payload.test",
			Payload:   payloadFor("duplicate"),
		})
		if err != nil {
			t.Fatalf("AppendRunEventIfRunActive append: %v", err)
		}
		if outcome != RunEventAppendOutcomeAppended {
			t.Fatalf("append outcome = %q, want %q", outcome, RunEventAppendOutcomeAppended)
		}
		duplicate, outcome, err := store.AppendRunEventIfRunActive(ctx, domain.AppendRunEventInput{
			EventID:   original.EventID,
			RunID:     run.RunID,
			ThreadID:  run.ThreadID,
			EventKind: "payload.test",
			Payload:   payloadFor("ignored duplicate input"),
		})
		if err != nil {
			t.Fatalf("AppendRunEventIfRunActive duplicate: %v", err)
		}
		if outcome != RunEventAppendOutcomeDuplicate {
			t.Fatalf("duplicate outcome = %q, want %q", outcome, RunEventAppendOutcomeDuplicate)
		}
		mutatePayload(t, duplicate.Payload)
		assertStoredPayload(t, store, original.EventID, "duplicate")
	})

	t.Run("GetRunEvent", func(t *testing.T) {
		store, run := newStoreAndRun(t)
		event := appendEvent(t, store, run, "event-get", 0, "get")
		got, ok, err := store.GetRunEvent(ctx, event.EventID)
		if err != nil {
			t.Fatalf("GetRunEvent: %v", err)
		}
		if !ok {
			t.Fatal("GetRunEvent not found")
		}
		mutatePayload(t, got.Payload)
		assertStoredPayload(t, store, event.EventID, "get")
	})

	t.Run("GetRunEventBySourceSequence", func(t *testing.T) {
		store, run := newStoreAndRun(t)
		event := appendEvent(t, store, run, "event-source-sequence", 41, "source sequence")
		got, ok, err := store.GetRunEventBySourceSequence(ctx, run.RunID, 41)
		if err != nil {
			t.Fatalf("GetRunEventBySourceSequence: %v", err)
		}
		if !ok {
			t.Fatal("GetRunEventBySourceSequence not found")
		}
		mutatePayload(t, got.Payload)
		assertStoredPayload(t, store, event.EventID, "source sequence")
	})

	listCases := []struct {
		name string
		list func(*testing.T, *MemoryStore, domain.RunRecord) []domain.RunEventRecord
	}{
		{
			name: "ListRunEvents",
			list: func(t *testing.T, store *MemoryStore, run domain.RunRecord) []domain.RunEventRecord {
				t.Helper()
				events, err := store.ListRunEvents(ctx, run.RunID, 10)
				if err != nil {
					t.Fatalf("ListRunEvents: %v", err)
				}
				return events
			},
		},
		{
			name: "ListRunEventsForUser",
			list: func(t *testing.T, store *MemoryStore, run domain.RunRecord) []domain.RunEventRecord {
				t.Helper()
				events, err := store.ListRunEventsForUser(ctx, run.RunID, run.UserID, 10)
				if err != nil {
					t.Fatalf("ListRunEventsForUser: %v", err)
				}
				return events
			},
		},
		{
			name: "ListRunEventsAfter",
			list: func(t *testing.T, store *MemoryStore, run domain.RunRecord) []domain.RunEventRecord {
				t.Helper()
				events, err := store.ListRunEventsAfter(ctx, run.RunID, 0, 10)
				if err != nil {
					t.Fatalf("ListRunEventsAfter: %v", err)
				}
				return events
			},
		},
		{
			name: "ListRunEventsAfterForUser",
			list: func(t *testing.T, store *MemoryStore, run domain.RunRecord) []domain.RunEventRecord {
				t.Helper()
				events, err := store.ListRunEventsAfterForUser(ctx, run.RunID, run.UserID, 0, 10)
				if err != nil {
					t.Fatalf("ListRunEventsAfterForUser: %v", err)
				}
				return events
			},
		},
	}
	for _, tc := range listCases {
		t.Run(tc.name, func(t *testing.T) {
			store, run := newStoreAndRun(t)
			event := appendEvent(t, store, run, "event-"+tc.name, 0, tc.name)
			listed := findEvent(t, tc.list(t, store, run), event.EventID)
			mutatePayload(t, listed.Payload)
			assertStoredPayload(t, store, event.EventID, tc.name)
		})
	}

	t.Run("nil payload remains non-nil empty map", func(t *testing.T) {
		store, run := newStoreAndRun(t)
		event, err := store.AppendRunEvent(ctx, domain.AppendRunEventInput{
			EventID:   "event-empty-payload",
			RunID:     run.RunID,
			ThreadID:  run.ThreadID,
			EventKind: "payload.test",
		})
		if err != nil {
			t.Fatalf("AppendRunEvent: %v", err)
		}
		if event.Payload == nil || len(event.Payload) != 0 {
			t.Fatalf("appended payload = %#v, want non-nil empty map", event.Payload)
		}
		stored, ok, err := store.GetRunEvent(ctx, event.EventID)
		if err != nil {
			t.Fatalf("GetRunEvent: %v", err)
		}
		if !ok {
			t.Fatal("GetRunEvent not found")
		}
		if stored.Payload == nil || len(stored.Payload) != 0 {
			t.Fatalf("stored payload = %#v, want non-nil empty map", stored.Payload)
		}
	})

	newDefinedPointer := func(value string) definedPointer {
		return definedPointer(&definedPointerTarget{Value: value, Values: []string{value}})
	}
	definedPointerPayload := func(value string) domain.JSONMap {
		return domain.JSONMap{
			"interface_pointer": any(newDefinedPointer(value)),
			"pointer_slice":     []definedPointer{newDefinedPointer(value)},
			"pointer_map":       map[string]definedPointer{"value": newDefinedPointer(value)},
			"pointer_struct":    definedPointerHolder{Pointer: newDefinedPointer(value)},
			"pointer_key_map":   map[definedPointer]string{newDefinedPointer(value): "value"},
		}
	}
	assertDefinedPointers := func(t *testing.T, payload domain.JSONMap, value string) {
		t.Helper()
		assertPointer := func(name string, pointer definedPointer) {
			t.Helper()
			if pointer == nil || pointer.Value != value || !reflect.DeepEqual(pointer.Values, []string{value}) {
				t.Fatalf("%s = %#v, want defined pointer containing %q", name, pointer, value)
			}
		}
		pointer, ok := payload["interface_pointer"].(definedPointer)
		if !ok {
			t.Fatalf("interface pointer dynamic type = %T, want definedPointer", payload["interface_pointer"])
		}
		assertPointer("interface pointer", pointer)
		assertPointer("typed slice pointer", payload["pointer_slice"].([]definedPointer)[0])
		assertPointer("typed map pointer", payload["pointer_map"].(map[string]definedPointer)["value"])
		assertPointer("struct pointer", payload["pointer_struct"].(definedPointerHolder).Pointer)
		keyMap := payload["pointer_key_map"].(map[definedPointer]string)
		if len(keyMap) != 1 {
			t.Fatalf("pointer key map = %#v, want one entry", keyMap)
		}
		for key, mapValue := range keyMap {
			if mapValue != "value" {
				t.Fatalf("pointer key map value = %q, want value", mapValue)
			}
			assertPointer("map key pointer", key)
		}
	}
	mutateDefinedPointers := func(payload domain.JSONMap) {
		mutate := func(pointer definedPointer) {
			pointer.Value = "mutated"
			pointer.Values[0] = "mutated"
		}
		mutate(payload["interface_pointer"].(definedPointer))
		mutate(payload["pointer_slice"].([]definedPointer)[0])
		mutate(payload["pointer_map"].(map[string]definedPointer)["value"])
		mutate(payload["pointer_struct"].(definedPointerHolder).Pointer)
		for key := range payload["pointer_key_map"].(map[definedPointer]string) {
			mutate(key)
		}
	}

	t.Run("defined pointers preserve dynamic type and isolation", func(t *testing.T) {
		store, run := newStoreAndRun(t)
		payload := definedPointerPayload("defined")
		var event domain.RunEventRecord
		var appendErr error
		var panicValue any
		func() {
			defer func() {
				panicValue = recover()
			}()
			event, appendErr = store.AppendRunEvent(ctx, domain.AppendRunEventInput{
				EventID:   "event-defined-pointers",
				RunID:     run.RunID,
				ThreadID:  run.ThreadID,
				EventKind: "payload.test",
				Payload:   payload,
			})
		}()
		if panicValue != nil {
			t.Fatalf("AppendRunEvent panicked cloning defined pointer: %v", panicValue)
		}
		if appendErr != nil {
			t.Fatalf("AppendRunEvent: %v", appendErr)
		}
		assertDefinedPointers(t, event.Payload, "defined")
		mutateDefinedPointers(payload)
		assertDefinedPointers(t, event.Payload, "defined")
		mutateDefinedPointers(event.Payload)
		stored, ok, err := store.GetRunEvent(ctx, event.EventID)
		if err != nil || !ok {
			t.Fatalf("GetRunEvent = (_, %v, %v), want record", ok, err)
		}
		assertDefinedPointers(t, stored.Payload, "defined")
	})

	t.Run("finite overlapping slice views clone without a false cycle", func(t *testing.T) {
		store, run := newStoreAndRun(t)
		outer := make([]any, 2)
		outer[0] = "x"
		outer[1] = outer[:1]
		event, err := store.AppendRunEvent(ctx, domain.AppendRunEventInput{
			EventID:   "event-overlapping-slice",
			RunID:     run.RunID,
			ThreadID:  run.ThreadID,
			EventKind: "payload.test",
			Payload:   domain.JSONMap{"overlap": outer},
		})
		if err != nil {
			t.Fatalf("AppendRunEvent: %v", err)
		}
		assertOverlap := func(t *testing.T, payload domain.JSONMap) {
			t.Helper()
			encoded, err := json.Marshal(payload["overlap"])
			if err != nil {
				t.Fatalf("json.Marshal overlap: %v", err)
			}
			if got := string(encoded); got != `["x",["x"]]` {
				t.Fatalf("overlap JSON = %s, want [\"x\",[\"x\"]]", got)
			}
		}
		assertOverlap(t, event.Payload)
		outer[0] = "mutated input"
		assertOverlap(t, event.Payload)
		returned := event.Payload["overlap"].([]any)
		returned[0] = "mutated return"
		returned[1].([]any)[0] = "mutated nested return"
		stored, ok, err := store.GetRunEvent(ctx, event.EventID)
		if err != nil || !ok {
			t.Fatalf("GetRunEvent = (_, %v, %v), want record", ok, err)
		}
		assertOverlap(t, stored.Payload)
	})

	invalidPayloadCases := []struct {
		name    string
		payload func() domain.JSONMap
		want    error
	}{
		{
			name: "cycle",
			payload: func() domain.JSONMap {
				cycle := cyclicPayloadMap{}
				cycle["self"] = cycle
				return domain.JSONMap{"cycle": cycle}
			},
			want: errRunEventPayloadCycle,
		},
		{
			name: "self-referential slice",
			payload: func() domain.JSONMap {
				cycle := make([]any, 1)
				cycle[0] = cycle
				return domain.JSONMap{"cycle": cycle}
			},
			want: errRunEventPayloadCycle,
		},
		{
			name: "self-referential pointer",
			payload: func() domain.JSONMap {
				cycle := &pointerCycle{}
				cycle.Next = cycle
				return domain.JSONMap{"cycle": cycle}
			},
			want: errRunEventPayloadCycle,
		},
		{
			name: "channel",
			payload: func() domain.JSONMap {
				return domain.JSONMap{"channel": make(chan int)}
			},
			want: errRunEventPayloadUnsupported,
		},
		{
			name: "struct with hidden reference",
			payload: func() domain.JSONMap {
				return domain.JSONMap{"struct": payloadWithHiddenReference{hidden: []string{"secret"}}}
			},
			want: errRunEventPayloadUnsupported,
		},
	}
	for _, tc := range invalidPayloadCases {
		t.Run("AppendRunEvent rejects "+tc.name, func(t *testing.T) {
			store, run := newStoreAndRun(t)
			eventID := "event-invalid-append-" + tc.name
			if _, err := store.AppendRunEvent(ctx, domain.AppendRunEventInput{
				EventID:   eventID,
				RunID:     run.RunID,
				ThreadID:  run.ThreadID,
				EventKind: "payload.test",
				Payload:   tc.payload(),
			}); !errors.Is(err, tc.want) {
				t.Fatalf("AppendRunEvent error = %v, want %v", err, tc.want)
			}
			if _, ok, err := store.GetRunEvent(ctx, eventID); err != nil || ok {
				t.Fatalf("GetRunEvent after rejected append = (_, %v, %v), want (_, false, nil)", ok, err)
			}
		})

		t.Run("AppendRunEventIfRunActive rejects "+tc.name, func(t *testing.T) {
			store, run := newStoreAndRun(t)
			eventID := "event-invalid-active-" + tc.name
			_, _, err := store.AppendRunEventIfRunActive(ctx, domain.AppendRunEventInput{
				EventID:   eventID,
				RunID:     run.RunID,
				ThreadID:  run.ThreadID,
				EventKind: "payload.test",
				Payload:   tc.payload(),
			})
			if !errors.Is(err, tc.want) {
				t.Fatalf("AppendRunEventIfRunActive error = %v, want %v", err, tc.want)
			}
			if _, ok, err := store.GetRunEvent(ctx, eventID); err != nil || ok {
				t.Fatalf("GetRunEvent after rejected active append = (_, %v, %v), want (_, false, nil)", ok, err)
			}
		})
	}

	t.Run("AppendRunEvent validates run existence before payload", func(t *testing.T) {
		store := NewMemoryStore()
		cycle := cyclicPayloadMap{}
		cycle["self"] = cycle
		if _, err := store.AppendRunEvent(ctx, domain.AppendRunEventInput{
			EventID:   "event-missing-run",
			RunID:     "missing-run",
			EventKind: "payload.test",
			Payload:   domain.JSONMap{"cycle": cycle},
		}); !errors.Is(err, ErrNotFound) {
			t.Fatalf("AppendRunEvent error = %v, want ErrNotFound", err)
		}
	})

	t.Run("AppendRunEventIfRunActive terminal duplicate ignores replacement payload", func(t *testing.T) {
		store, run := newStoreAndRun(t)
		original, outcome, err := store.AppendRunEventIfRunActive(ctx, domain.AppendRunEventInput{
			EventID:   "event-duplicate-cycle",
			RunID:     run.RunID,
			ThreadID:  run.ThreadID,
			EventKind: "payload.test",
			Payload:   payloadFor("duplicate cycle"),
		})
		if err != nil || outcome != RunEventAppendOutcomeAppended {
			t.Fatalf("initial append = (_, %q, %v), want appended", outcome, err)
		}
		if _, err := store.CompleteRun(ctx, domain.CompleteRunInput{RunID: run.RunID}); err != nil {
			t.Fatalf("CompleteRun: %v", err)
		}
		cycle := cyclicPayloadMap{}
		cycle["self"] = cycle
		duplicate, outcome, err := store.AppendRunEventIfRunActive(ctx, domain.AppendRunEventInput{
			EventID:   original.EventID,
			RunID:     run.RunID,
			ThreadID:  run.ThreadID,
			EventKind: "payload.test",
			Payload:   domain.JSONMap{"cycle": cycle},
		})
		if err != nil || outcome != RunEventAppendOutcomeDuplicate {
			t.Fatalf("duplicate replay = (_, %q, %v), want duplicate", outcome, err)
		}
		if !reflect.DeepEqual(duplicate.Payload, original.Payload) {
			t.Fatalf("duplicate payload = %#v, want %#v", duplicate.Payload, original.Payload)
		}
	})

	t.Run("AppendRunEventIfRunActive missing and terminal runs ignore payload", func(t *testing.T) {
		cyclePayload := func() domain.JSONMap {
			cycle := cyclicPayloadMap{}
			cycle["self"] = cycle
			return domain.JSONMap{"cycle": cycle}
		}
		store, run := newStoreAndRun(t)
		if _, outcome, err := store.AppendRunEventIfRunActive(ctx, domain.AppendRunEventInput{
			EventID:   "event-missing-active-run",
			RunID:     "missing-run",
			EventKind: "payload.test",
			Payload:   cyclePayload(),
		}); err != nil || outcome != RunEventAppendOutcomeDropped {
			t.Fatalf("missing run append = (_, %q, %v), want dropped", outcome, err)
		}
		if _, err := store.CompleteRun(ctx, domain.CompleteRunInput{RunID: run.RunID}); err != nil {
			t.Fatalf("CompleteRun: %v", err)
		}
		if _, outcome, err := store.AppendRunEventIfRunActive(ctx, domain.AppendRunEventInput{
			EventID:   "event-terminal-active-run",
			RunID:     run.RunID,
			ThreadID:  run.ThreadID,
			EventKind: "payload.test",
			Payload:   cyclePayload(),
		}); err != nil || outcome != RunEventAppendOutcomeDropped {
			t.Fatalf("terminal run append = (_, %q, %v), want dropped", outcome, err)
		}
	})
}

func TestMemoryResourceLifecycleMutationCommitsStateAndAuditAtomically(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	store := NewMemoryStore()
	resource, err := store.UpsertResource(ctx, domain.UpsertResourceInput{
		ResourceID: "file_atomic_lifecycle", OwnerUserID: "user-1", OwnerOrgID: "org-1",
		Status: domain.ResourceStatusActive,
	})
	if err != nil {
		t.Fatal(err)
	}
	canceled, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := store.SoftDeleteResourceForUserWithEvent(
		canceled,
		domain.ResourceLifecycleMutationInput{
			ResourceID: resource.ResourceID, OwnerUserID: "user-1", OwnerOrgID: "org-1",
			ActorUserID: "user-1", ActorOrgID: "org-1", EventID: "event-canceled",
		},
	); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled delete error = %v, want context canceled", err)
	}
	current, err := store.GetResourceForOwner(ctx, resource.ResourceID, "user-1", "org-1")
	if err != nil || current.Status != domain.ResourceStatusActive {
		t.Fatalf("canceled delete changed resource: status=%q err=%v", current.Status, err)
	}
	events, err := store.ListResourceEvents(ctx, resource.ResourceID, 10)
	if err != nil || len(events) != 0 {
		t.Fatalf("canceled delete created audit events: %+v err=%v", events, err)
	}
	deleted, err := store.SoftDeleteResourceForUserWithEvent(
		ctx,
		domain.ResourceLifecycleMutationInput{
			ResourceID: resource.ResourceID, OwnerUserID: "user-1", OwnerOrgID: "org-1",
			ActorUserID: "user-1", ActorOrgID: "org-1", EventID: "event-delete",
		},
	)
	if err != nil || deleted.Resource.Status != domain.ResourceStatusDeleted ||
		deleted.Event.EventID != "event-delete" || deleted.Event.EventType != "resource.deleted" {
		t.Fatalf("atomic delete = %+v err=%v", deleted, err)
	}
	restored, err := store.RestoreResourceForUserWithEvent(
		ctx,
		domain.ResourceLifecycleMutationInput{
			ResourceID: resource.ResourceID, OwnerUserID: "user-1", OwnerOrgID: "org-1",
			ActorUserID: "user-1", ActorOrgID: "org-1", EventID: "event-restore",
		},
	)
	if err != nil || restored.Resource.Status != domain.ResourceStatusActive ||
		restored.Event.EventID != "event-restore" || restored.Event.EventType != "resource.restored" {
		t.Fatalf("atomic restore = %+v err=%v", restored, err)
	}
	events, err = store.ListResourceEvents(ctx, resource.ResourceID, 10)
	if err != nil || len(events) != 2 {
		t.Fatalf("lifecycle audit events = %+v err=%v, want two", events, err)
	}
}

func TestMemoryStoreResourceCatalogFiltersSoftDeletesAndRestores(t *testing.T) {
	t.Parallel()

	ctx := context.Background()
	store := NewMemoryStore()
	createdAt := time.Now().Add(-time.Hour).UTC()
	resource, err := store.UpsertResource(ctx, domain.UpsertResourceInput{
		ResourceID:   "file_alice",
		OwnerUserID:  "alice",
		OwnerOrgID:   "org-a",
		OwnerRole:    "researcher",
		OriginalName: "cells.ome.tiff",
		ContentType:  "image/tiff",
		SizeBytes:    128,
		SHA256:       "abc123",
		StorageURI:   "file:///srv/ultra/shared/uploads/file_alice__cells.ome.tiff",
		StoragePath:  "file_alice__cells.ome.tiff",
		SourceType:   "upload",
		ResourceKind: "image",
		ProjectID:    "project-ct",
		Status:       "active",
		CreatedAt:    createdAt,
	})
	if err != nil {
		t.Fatalf("UpsertResource: %v", err)
	}
	if resource.ResourceID != "file_alice" || resource.Status != "active" {
		t.Fatalf("resource = %+v, want active file_alice", resource)
	}
	if _, err := store.UpsertResource(ctx, domain.UpsertResourceInput{
		ResourceID:   "file_bob",
		OwnerUserID:  "bob",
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
		UserID:    "alice",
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
	if page.TotalCount != 1 || len(page.Resources) != 1 || page.Resources[0].ResourceID != "file_alice" {
		t.Fatalf("alice resources = %+v, want only alice image", page)
	}
	if page.Resources[0].ProjectID != "project-ct" {
		t.Fatalf("alice project_id = %q, want project-ct", page.Resources[0].ProjectID)
	}
	wrongProject, err := store.ListResourcesForUser(ctx, domain.ResourceListInput{
		UserID: "alice", OrgID: "org-a", ProjectID: "project-other", Limit: 20,
	})
	if err != nil {
		t.Fatalf("ListResourcesForUser wrong project: %v", err)
	}
	if wrongProject.TotalCount != 0 || len(wrongProject.Resources) != 0 {
		t.Fatalf("wrong project resources = %+v, want none", wrongProject)
	}
	if _, err := store.GetResourceForUser(ctx, "file_alice", "bob", "org-a"); !errors.Is(err, ErrNotFound) {
		t.Fatalf("GetResourceForUser bob err = %v, want ErrNotFound", err)
	}

	deleted, err := store.SoftDeleteResourceForUser(ctx, "file_alice", "alice", "org-a", time.Now())
	if err != nil {
		t.Fatalf("SoftDeleteResourceForUser: %v", err)
	}
	if deleted.Status != "deleted" || deleted.DeletedAt.IsZero() || deleted.RetentionExpiresAt.IsZero() {
		t.Fatalf("deleted = %+v, want deleted status with retention expiry", deleted)
	}
	deletedPage, err := store.ListResourcesForUser(ctx, domain.ResourceListInput{UserID: "alice", OrgID: "org-a", Limit: 20})
	if err != nil {
		t.Fatalf("ListResourcesForUser after delete: %v", err)
	}
	if deletedPage.TotalCount != 0 || len(deletedPage.Resources) != 0 {
		t.Fatalf("deleted resources = %+v, want no active rows", deletedPage)
	}
	stats, err := store.ResourceStorageStats(ctx)
	if err != nil {
		t.Fatalf("ResourceStorageStats: %v", err)
	}
	if stats.TotalResources != 1 || stats.TotalBytes != 64 {
		t.Fatalf("stats = %+v, want only bob active resource", stats)
	}

	restored, err := store.RestoreResourceForUser(ctx, "file_alice", "alice", "org-a", time.Now())
	if err != nil {
		t.Fatalf("RestoreResourceForUser: %v", err)
	}
	if restored.Status != "active" || !restored.DeletedAt.IsZero() || !restored.RetentionExpiresAt.IsZero() {
		t.Fatalf("restored = %+v, want active with empty retention fields", restored)
	}
	if _, err := store.CreateResourceEvent(ctx, domain.AppendResourceEventInput{
		ResourceID:  "file_alice",
		ActorUserID: "alice",
		ActorOrgID:  "org-a",
		EventType:   "resource.restored",
	}); err != nil {
		t.Fatalf("CreateResourceEvent: %v", err)
	}
}

func TestMemoryRetentionClaimPriorityKeepsManagedStorageAheadOfPoisonRows(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name     string
		resource domain.ResourceRecord
		want     int
	}{
		{
			name: "managed relative path",
			resource: domain.ResourceRecord{
				ResourceID: "file_managed", StoragePath: "file_managed__image.tif",
			},
			want: 0,
		},
		{
			name: "legacy local URI",
			resource: domain.ResourceRecord{
				ResourceID: "file_legacy", StorageURI: "file:///uploads/file_legacy__image.tif",
			},
			want: 1,
		},
		{
			name: "authoritative external URI overrides path hint",
			resource: domain.ResourceRecord{
				ResourceID: "file_external", StorageURI: "s3://bucket/image.tif", StoragePath: "image.tif",
			},
			want: 2,
		},
		{
			name: "invalid legacy identity",
			resource: domain.ResourceRecord{
				ResourceID: " file_invalid", StoragePath: "file_invalid__image.tif",
			},
			want: 3,
		},
	}
	for _, test := range tests {
		test := test
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()
			if got := resourceRetentionClaimPriority(test.resource); got != test.want {
				t.Fatalf("resourceRetentionClaimPriority(%+v) = %d, want %d", test.resource, got, test.want)
			}
		})
	}
}

func TestMemoryStorePurgeClaimedResourceCascadesMutableChildren(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	resourceStore := NewMemoryStore()
	const resourceID = "file_purge_cascade"
	if _, err := resourceStore.UpsertResource(ctx, domain.UpsertResourceInput{
		ResourceID: resourceID, OwnerUserID: "alice", OwnerOrgID: "org-a", Status: "active",
	}); err != nil {
		t.Fatal(err)
	}
	if _, err := resourceStore.UpsertResource(ctx, domain.UpsertResourceInput{
		ResourceID: "file_neighbor", OwnerUserID: "bob", OwnerOrgID: "org-b", Status: "active",
	}); err != nil {
		t.Fatal(err)
	}
	if _, err := resourceStore.SoftDeleteResourceForUser(
		ctx, resourceID, "alice", "org-a", time.Now().Add(-31*24*time.Hour),
	); err != nil {
		t.Fatal(err)
	}
	claims, err := resourceStore.ClaimResourcesPastRetention(ctx, time.Minute, 10)
	if err != nil || len(claims) != 1 || claims[0].ResourceID != resourceID {
		t.Fatalf("claims = %+v err=%v, want target", claims, err)
	}

	resourceStore.mu.Lock()
	resourceStore.resourceEvents = append(resourceStore.resourceEvents,
		domain.ResourceEventRecord{EventID: "event-target", ResourceID: resourceID},
		domain.ResourceEventRecord{EventID: "event-neighbor", ResourceID: "file_neighbor"},
	)
	resourceStore.resourceGrants["grant-target"] = domain.ResourceShareGrantRecord{
		GrantID: "grant-target", ResourceID: resourceID, GranteeUserID: "old-grantee", Status: "active",
	}
	resourceStore.resourceGrants["grant-neighbor"] = domain.ResourceShareGrantRecord{
		GrantID: "grant-neighbor", ResourceID: "file_neighbor", GranteeUserID: "neighbor-grantee", Status: "active",
	}
	resourceStore.collectionMembers["collection-target"] = domain.ResourceCollectionMembershipRecord{
		CollectionID: "collection", ResourceID: resourceID,
	}
	resourceStore.collectionMembers["collection-neighbor"] = domain.ResourceCollectionMembershipRecord{
		CollectionID: "collection", ResourceID: "file_neighbor",
	}
	resourceStore.mu.Unlock()

	if purged, err := resourceStore.PurgeClaimedResource(ctx, resourceID, claims[0].UpdatedAt); err != nil || !purged {
		t.Fatalf("purge = %v err=%v, want true/nil", purged, err)
	}
	resourceStore.mu.RLock()
	for _, event := range resourceStore.resourceEvents {
		if event.ResourceID == resourceID {
			resourceStore.mu.RUnlock()
			t.Fatal("resource event survived purge")
		}
	}
	if _, ok := resourceStore.resourceGrants["grant-target"]; ok {
		resourceStore.mu.RUnlock()
		t.Fatal("resource grant survived purge")
	}
	if _, ok := resourceStore.collectionMembers["collection-target"]; ok {
		resourceStore.mu.RUnlock()
		t.Fatal("collection membership survived purge")
	}
	resourceStore.mu.RUnlock()

	if _, err := resourceStore.UpsertResource(ctx, domain.UpsertResourceInput{
		ResourceID: resourceID, OwnerUserID: "new-owner", OwnerOrgID: "org-new", Status: "active",
	}); !errors.Is(err, ErrConflict) {
		t.Fatalf("reusing a purged resource ID err = %v, want ErrConflict", err)
	}
	if _, err := resourceStore.GetResourceForUser(ctx, resourceID, "old-grantee", "org-old"); !errors.Is(err, ErrNotFound) {
		t.Fatalf("old grantee visibility after purge err = %v, want ErrNotFound", err)
	}
}

func TestMemoryStoreResourceCatalogSearchesDataAgentMetadata(t *testing.T) {
	t.Parallel()

	ctx := context.Background()
	store := NewMemoryStore()
	now := time.Date(2026, 6, 8, 15, 0, 0, 0, time.UTC)
	for _, resource := range []domain.UpsertResourceInput{
		{
			ResourceID:   "file_captioned",
			OwnerUserID:  "alice",
			OwnerOrgID:   "org-a",
			OriginalName: "image-001.png",
			ContentType:  "image/png",
			SizeBytes:    128,
			SourceType:   "upload",
			ResourceKind: "image",
			Status:       "active",
			CreatedAt:    now,
			UpdatedAt:    now,
			Metadata: domain.JSONMap{
				"label": "NPH",
				"data_agent": domain.JSONMap{
					"caption_resources": domain.JSONMap{
						"status":  "succeeded",
						"caption": "Prairie microscopy image with deterministic metadata caption.",
					},
				},
			},
		},
		{
			ResourceID:   "file_other",
			OwnerUserID:  "alice",
			OwnerOrgID:   "org-a",
			OriginalName: "control-image.png",
			ContentType:  "image/png",
			SizeBytes:    64,
			SourceType:   "upload",
			ResourceKind: "image",
			Status:       "active",
			CreatedAt:    now.Add(time.Second),
			UpdatedAt:    now.Add(time.Second),
			Metadata:     domain.JSONMap{"label": "Control"},
		},
	} {
		if _, err := store.UpsertResource(ctx, resource); err != nil {
			t.Fatalf("UpsertResource(%s): %v", resource.ResourceID, err)
		}
	}

	captionMatches, err := store.ListResourcesForUser(ctx, domain.ResourceListInput{
		UserID: "alice",
		OrgID:  "org-a",
		Query:  "deterministic metadata caption",
		Limit:  10,
	})
	if err != nil {
		t.Fatalf("ListResourcesForUser caption query: %v", err)
	}
	if captionMatches.TotalCount != 1 || len(captionMatches.Resources) != 1 || captionMatches.Resources[0].ResourceID != "file_captioned" {
		t.Fatalf("caption search resources = %+v, want captioned resource only", captionMatches)
	}

	labelMatches, err := store.ListResourcesForUser(ctx, domain.ResourceListInput{
		UserID: "alice",
		OrgID:  "org-a",
		Query:  "nph",
		Limit:  10,
	})
	if err != nil {
		t.Fatalf("ListResourcesForUser metadata label query: %v", err)
	}
	if labelMatches.TotalCount != 1 || len(labelMatches.Resources) != 1 || labelMatches.Resources[0].ResourceID != "file_captioned" {
		t.Fatalf("metadata label search resources = %+v, want NPH resource only", labelMatches)
	}

	internalKeyMatches, err := store.ListResourcesForUser(ctx, domain.ResourceListInput{
		UserID: "alice",
		OrgID:  "org-a",
		Query:  "caption_resources",
		Limit:  10,
	})
	if err != nil {
		t.Fatalf("ListResourcesForUser internal metadata key query: %v", err)
	}
	if internalKeyMatches.TotalCount != 0 || len(internalKeyMatches.Resources) != 0 {
		t.Fatalf("internal metadata key search resources = %+v, want no resources", internalKeyMatches)
	}
}

func TestMemoryStoreResourceCatalogFiltersByTags(t *testing.T) {
	t.Parallel()

	ctx := context.Background()
	store := NewMemoryStore()
	now := time.Date(2026, 6, 8, 16, 0, 0, 0, time.UTC)
	for _, resource := range []domain.UpsertResourceInput{
		{
			ResourceID:   "file_nph_a",
			OwnerUserID:  "alice",
			OwnerOrgID:   "org-a",
			OriginalName: "patient-a.nii.gz",
			ContentType:  "application/gzip",
			SizeBytes:    128,
			SourceType:   "upload",
			ResourceKind: "file",
			Status:       "active",
			CreatedAt:    now,
			Tags:         []string{"NPH", "Under 70", "MRI"},
		},
		{
			ResourceID:   "file_control",
			OwnerUserID:  "alice",
			OwnerOrgID:   "org-a",
			OriginalName: "control.nii.gz",
			ContentType:  "application/gzip",
			SizeBytes:    256,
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
		UserID: "alice",
		OrgID:  "org-a",
		Tags:   []string{"nph", "under 70"},
		Limit:  20,
	})
	if err != nil {
		t.Fatalf("ListResourcesForUser tag filter: %v", err)
	}
	if matches.TotalCount != 1 || len(matches.Resources) != 1 || matches.Resources[0].ResourceID != "file_nph_a" {
		t.Fatalf("tag-filtered resources = %+v, want only NPH under-70 resource", matches)
	}
	if got := matches.Resources[0].Tags; !reflect.DeepEqual(got, []string{"NPH", "Under 70", "MRI"}) {
		t.Fatalf("resource tags = %#v, want normalized persisted display tags", got)
	}

	queryMatches, err := store.ListResourcesForUser(ctx, domain.ResourceListInput{
		UserID: "alice",
		OrgID:  "org-a",
		Query:  "under 70",
		Limit:  20,
	})
	if err != nil {
		t.Fatalf("ListResourcesForUser tag query: %v", err)
	}
	if queryMatches.TotalCount != 1 || len(queryMatches.Resources) != 1 || queryMatches.Resources[0].ResourceID != "file_nph_a" {
		t.Fatalf("tag query resources = %+v, want tag-matched NPH resource", queryMatches)
	}
}

func TestMemoryStoreResourceCatalogFiltersScientificMetadata(t *testing.T) {
	t.Parallel()

	ctx := context.Background()
	store := NewMemoryStore()
	now := time.Date(2026, 6, 9, 12, 0, 0, 0, time.UTC)
	for _, resource := range []domain.UpsertResourceInput{
		{
			ResourceID:   "file_nph_under_70",
			OwnerUserID:  "metadata-user",
			OwnerOrgID:   "metadata-org",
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
			ResourceID:   "file_nph_over_70",
			OwnerUserID:  "metadata-user",
			OwnerOrgID:   "metadata-org",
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
			ResourceID:   "file_control_under_70",
			OwnerUserID:  "metadata-user",
			OwnerOrgID:   "metadata-org",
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
				"subject_age": float64(63),
			},
		},
	} {
		if _, err := store.UpsertResource(ctx, resource); err != nil {
			t.Fatalf("UpsertResource(%s): %v", resource.ResourceID, err)
		}
	}

	matches, err := store.ListResourcesForUser(ctx, domain.ResourceListInput{
		UserID: "metadata-user",
		OrgID:  "metadata-org",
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
	if matches.TotalCount != 1 || len(matches.Resources) != 1 || matches.Resources[0].ResourceID != "file_nph_under_70" {
		t.Fatalf("metadata-filtered resources = %+v, want only NPH under-70 NIfTI", matches)
	}
}

func TestMemoryStoreResourceSearchParsesScientificPredicatesAndFilePatterns(t *testing.T) {
	t.Parallel()

	ctx := context.Background()
	store := NewMemoryStore()
	now := time.Date(2026, 6, 27, 9, 0, 0, 0, time.UTC)
	for _, resource := range []domain.UpsertResourceInput{
		{
			ResourceID:   "file_old_64",
			OwnerUserID:  "search-user",
			OwnerOrgID:   "search-org",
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
			ResourceID:   "file_old_81",
			OwnerUserID:  "search-user",
			OwnerOrgID:   "search-org",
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
			ResourceID:   "file_young_40",
			OwnerUserID:  "search-user",
			OwnerOrgID:   "search-org",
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
			ResourceID:   "file_old_plain_72",
			OwnerUserID:  "search-user",
			OwnerOrgID:   "search-org",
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
			ResourceID:   "file_photo",
			OwnerUserID:  "search-user",
			OwnerOrgID:   "search-org",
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
		UserID: "search-user",
		OrgID:  "search-org",
		Query:  "age > 60",
		Limit:  20,
	})
	if err != nil {
		t.Fatalf("ListResourcesForUser age query: %v", err)
	}
	if got := resourceIDs(ageMatches.Resources); !reflect.DeepEqual(got, []string{"file_old_81", "file_old_64", "file_old_plain_72"}) {
		t.Fatalf("age query resources = %v, want filename-derived old subjects", got)
	}

	combined, err := store.ListResourcesForUser(ctx, domain.ResourceListInput{
		UserID: "search-user",
		OrgID:  "search-org",
		Query:  "NPH age > 60",
		Limit:  20,
	})
	if err != nil {
		t.Fatalf("ListResourcesForUser combined query: %v", err)
	}
	if got := resourceIDs(combined.Resources); !reflect.DeepEqual(got, []string{"file_old_64", "file_old_plain_72"}) {
		t.Fatalf("combined query resources = %v, want only NPH subject over 60", got)
	}

	nifti, err := store.ListResourcesForUser(ctx, domain.ResourceListInput{
		UserID: "search-user",
		OrgID:  "search-org",
		Query:  "*.nii.gz",
		Limit:  20,
	})
	if err != nil {
		t.Fatalf("ListResourcesForUser glob query: %v", err)
	}
	if got := resourceIDs(nifti.Resources); !reflect.DeepEqual(got, []string{"file_young_40", "file_old_81", "file_old_64", "file_old_plain_72"}) {
		t.Fatalf("glob query resources = %v, want NIfTI gz resources", got)
	}

	niftiFamily, err := store.ListResourcesForUser(ctx, domain.ResourceListInput{
		UserID: "search-user",
		OrgID:  "search-org",
		Query:  "*.nii",
		Limit:  20,
	})
	if err != nil {
		t.Fatalf("ListResourcesForUser NIfTI-family glob query: %v", err)
	}
	if got := resourceIDs(niftiFamily.Resources); !reflect.DeepEqual(got, []string{"file_young_40", "file_old_81", "file_old_64", "file_old_plain_72"}) {
		t.Fatalf("*.nii query resources = %v, want all NIfTI resources including .nii.gz", got)
	}

	headerMatches, err := store.ListResourcesForUser(ctx, domain.ResourceListInput{
		UserID: "search-user",
		OrgID:  "search-org",
		Query:  "width > 1000",
		Limit:  20,
	})
	if err != nil {
		t.Fatalf("ListResourcesForUser header query: %v", err)
	}
	if got := resourceIDs(headerMatches.Resources); !reflect.DeepEqual(got, []string{"file_photo"}) {
		t.Fatalf("header query resources = %v, want image header width match", got)
	}

	exifMatches, err := store.ListResourcesForUser(ctx, domain.ResourceListInput{
		UserID: "search-user",
		OrgID:  "search-org",
		Query:  "focal_length > 30",
		Limit:  20,
	})
	if err != nil {
		t.Fatalf("ListResourcesForUser exif query: %v", err)
	}
	if got := resourceIDs(exifMatches.Resources); !reflect.DeepEqual(got, []string{"file_photo"}) {
		t.Fatalf("EXIF query resources = %v, want focal-length match", got)
	}
}

func TestMemoryStoreResourceCatalogFiltersScientificDescriptors(t *testing.T) {
	t.Parallel()

	ctx := context.Background()
	store := NewMemoryStore()
	now := time.Date(2026, 6, 9, 12, 30, 0, 0, time.UTC)
	for _, resource := range []domain.UpsertResourceInput{
		{
			ResourceID:   "file_nph_ventriculomegaly",
			OwnerUserID:  "descriptor-user",
			OwnerOrgID:   "descriptor-org",
			OriginalName: "sub-001.nii.gz",
			ContentType:  "application/gzip",
			SizeBytes:    128,
			SourceType:   "upload",
			ResourceKind: "file",
			Status:       "active",
			CreatedAt:    now,
			Metadata: domain.JSONMap{
				"label":                  "NPH",
				"scientific_descriptors": []any{"ventriculomegaly", "MRI cohort"},
				"data_agent": domain.JSONMap{
					"extract_metadata": domain.JSONMap{
						"status":      "succeeded",
						"descriptors": []any{"Evans index high", "lateral ventricle enlargement"},
					},
				},
			},
		},
		{
			ResourceID:   "file_control",
			OwnerUserID:  "descriptor-user",
			OwnerOrgID:   "descriptor-org",
			OriginalName: "sub-002.nii.gz",
			ContentType:  "application/gzip",
			SizeBytes:    128,
			SourceType:   "upload",
			ResourceKind: "file",
			Status:       "active",
			CreatedAt:    now.Add(time.Second),
			Metadata: domain.JSONMap{
				"label":                  "control",
				"scientific_descriptors": []any{"normal ventricles", "MRI cohort"},
				"data_agent": domain.JSONMap{
					"extract_metadata": domain.JSONMap{
						"status":      "succeeded",
						"descriptors": []any{"Evans index normal"},
					},
				},
			},
		},
	} {
		if _, err := store.UpsertResource(ctx, resource); err != nil {
			t.Fatalf("UpsertResource(%s): %v", resource.ResourceID, err)
		}
	}

	matches, err := store.ListResourcesForUser(ctx, domain.ResourceListInput{
		UserID:      "descriptor-user",
		OrgID:       "descriptor-org",
		Descriptors: []string{"ventriculomegaly", "Evans index high"},
		Limit:       20,
	})
	if err != nil {
		t.Fatalf("ListResourcesForUser descriptor filters: %v", err)
	}
	if matches.TotalCount != 1 || len(matches.Resources) != 1 || matches.Resources[0].ResourceID != "file_nph_ventriculomegaly" {
		t.Fatalf("descriptor-filtered resources = %+v, want only NPH ventriculomegaly resource", matches)
	}
}

func TestMemoryStoreResourceCatalogFiltersProcessingStatus(t *testing.T) {
	t.Parallel()

	ctx := context.Background()
	store := NewMemoryStore()
	now := time.Date(2026, 6, 9, 13, 0, 0, 0, time.UTC)
	for _, resource := range []domain.UpsertResourceInput{
		{
			ResourceID:   "file_caption_ready",
			OwnerUserID:  "processing-user",
			OwnerOrgID:   "processing-org",
			OriginalName: "caption-ready.nii.gz",
			SourceType:   "upload",
			ResourceKind: "file",
			Status:       "active",
			CreatedAt:    now,
			Metadata: domain.JSONMap{
				"data_agent": domain.JSONMap{
					"caption_resources": domain.JSONMap{"status": "succeeded"},
				},
			},
		},
		{
			ResourceID:   "file_metadata_ready",
			OwnerUserID:  "processing-user",
			OwnerOrgID:   "processing-org",
			OriginalName: "metadata-ready.nii.gz",
			SourceType:   "upload",
			ResourceKind: "file",
			Status:       "active",
			CreatedAt:    now.Add(time.Second),
			Metadata: domain.JSONMap{
				"data_agent": domain.JSONMap{
					"extract_metadata": domain.JSONMap{"status": "succeeded"},
				},
			},
		},
		{
			ResourceID:   "file_needs_caption",
			OwnerUserID:  "processing-user",
			OwnerOrgID:   "processing-org",
			OriginalName: "needs-caption.nii.gz",
			SourceType:   "upload",
			ResourceKind: "file",
			Status:       "active",
			CreatedAt:    now.Add(2 * time.Second),
		},
	} {
		if _, err := store.UpsertResource(ctx, resource); err != nil {
			t.Fatalf("UpsertResource(%s): %v", resource.ResourceID, err)
		}
	}

	captionReady, err := store.ListResourcesForUser(ctx, domain.ResourceListInput{
		UserID:           "processing-user",
		OrgID:            "processing-org",
		ProcessingStatus: "caption_ready",
		Limit:            20,
	})
	if err != nil {
		t.Fatalf("ListResourcesForUser caption_ready: %v", err)
	}
	if captionReady.TotalCount != 1 || len(captionReady.Resources) != 1 || captionReady.Resources[0].ResourceID != "file_caption_ready" {
		t.Fatalf("caption-ready resources = %+v, want only caption-ready resource", captionReady)
	}

	agentReady, err := store.ListResourcesForUser(ctx, domain.ResourceListInput{
		UserID:           "processing-user",
		OrgID:            "processing-org",
		ProcessingStatus: "data_agent_ready",
		Limit:            20,
	})
	if err != nil {
		t.Fatalf("ListResourcesForUser data_agent_ready: %v", err)
	}
	if agentReady.TotalCount != 2 {
		t.Fatalf("data-agent-ready resources = %+v, want caption or metadata ready resources", agentReady)
	}

	needsCaption, err := store.ListResourcesForUser(ctx, domain.ResourceListInput{
		UserID:           "processing-user",
		OrgID:            "processing-org",
		ProcessingStatus: "needs_caption",
		Limit:            20,
	})
	if err != nil {
		t.Fatalf("ListResourcesForUser needs_caption: %v", err)
	}
	if needsCaption.TotalCount != 2 {
		t.Fatalf("needs-caption resources = %+v, want resources without a successful caption job", needsCaption)
	}
}

func TestMemoryStoreResourceCatalogFiltersCreatedDate(t *testing.T) {
	t.Parallel()

	ctx := context.Background()
	store := NewMemoryStore()
	base := time.Date(2026, 6, 1, 9, 0, 0, 0, time.UTC)
	for _, resource := range []domain.UpsertResourceInput{
		{
			ResourceID:   "file_before_window",
			OwnerUserID:  "date-user",
			OwnerOrgID:   "date-org",
			OriginalName: "before-window.nii.gz",
			SourceType:   "upload",
			ResourceKind: "file",
			Status:       "active",
			CreatedAt:    base,
		},
		{
			ResourceID:   "file_inside_window",
			OwnerUserID:  "date-user",
			OwnerOrgID:   "date-org",
			OriginalName: "inside-window.nii.gz",
			SourceType:   "upload",
			ResourceKind: "file",
			Status:       "active",
			CreatedAt:    base.Add(48 * time.Hour),
		},
		{
			ResourceID:   "file_after_window",
			OwnerUserID:  "date-user",
			OwnerOrgID:   "date-org",
			OriginalName: "after-window.nii.gz",
			SourceType:   "upload",
			ResourceKind: "file",
			Status:       "active",
			CreatedAt:    base.Add(96 * time.Hour),
		},
	} {
		if _, err := store.UpsertResource(ctx, resource); err != nil {
			t.Fatalf("UpsertResource(%s): %v", resource.ResourceID, err)
		}
	}

	matches, err := store.ListResourcesForUser(ctx, domain.ResourceListInput{
		UserID:        "date-user",
		OrgID:         "date-org",
		CreatedAfter:  base.Add(24 * time.Hour),
		CreatedBefore: base.Add(72 * time.Hour),
		Limit:         20,
	})
	if err != nil {
		t.Fatalf("ListResourcesForUser date filters: %v", err)
	}
	if matches.TotalCount != 1 || len(matches.Resources) != 1 || matches.Resources[0].ResourceID != "file_inside_window" {
		t.Fatalf("date-filtered resources = %+v, want only inside-window resource", matches)
	}
}

func TestMemoryStoreBulkTagResourcesForUserAuditsEachResource(t *testing.T) {
	t.Parallel()

	ctx := context.Background()
	store := NewMemoryStore()
	for _, resource := range []domain.UpsertResourceInput{
		{
			ResourceID:   "file_batch_a",
			OwnerUserID:  "alice",
			OwnerOrgID:   "org-a",
			OriginalName: "batch-a.nii.gz",
			SourceType:   "upload",
			ResourceKind: "file",
			Status:       "active",
			Tags:         []string{"raw"},
		},
		{
			ResourceID:   "file_batch_b",
			OwnerUserID:  "alice",
			OwnerOrgID:   "org-a",
			OriginalName: "batch-b.nii.gz",
			SourceType:   "upload",
			ResourceKind: "file",
			Status:       "active",
		},
	} {
		if _, err := store.UpsertResource(ctx, resource); err != nil {
			t.Fatalf("UpsertResource(%s): %v", resource.ResourceID, err)
		}
	}

	result, err := store.BulkTagResourcesForUser(ctx, domain.BulkTagResourcesInput{
		OwnerUserID: "alice",
		OwnerOrgID:  "org-a",
		ActorUserID: "alice",
		ActorOrgID:  "org-a",
		ResourceIDs: []string{"file_batch_a", "file_batch_b"},
		Tags:        []string{"NPH", "MRI", "nph"},
	})
	if err != nil {
		t.Fatalf("BulkTagResourcesForUser: %v", err)
	}
	if result.UpdatedCount != 2 || len(result.Resources) != 2 || len(result.Events) != 2 {
		t.Fatalf("bulk tag result = %+v, want two resources and two audit events", result)
	}
	expectedTags := map[string][]string{
		"file_batch_a": []string{"raw", "NPH", "MRI"},
		"file_batch_b": []string{"NPH", "MRI"},
	}
	for _, resource := range result.Resources {
		if !reflect.DeepEqual(resource.Tags, expectedTags[resource.ResourceID]) {
			t.Fatalf("resource %s tags = %#v, want %#v", resource.ResourceID, resource.Tags, expectedTags[resource.ResourceID])
		}
		events, err := store.ListResourceEvents(ctx, resource.ResourceID, 10)
		if err != nil {
			t.Fatalf("ListResourceEvents(%s): %v", resource.ResourceID, err)
		}
		if len(events) != 1 || events[0].EventType != "resource.tagged" || events[0].Metadata["tags_added"] == nil {
			t.Fatalf("events for %s = %+v, want resource.tagged audit event", resource.ResourceID, events)
		}
	}
}

func TestMemoryStoreResourceCollectionResourceFilters(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	store := NewMemoryStore()
	now := time.Date(2026, 6, 8, 12, 0, 0, 0, time.UTC)

	for _, resource := range []domain.UpsertResourceInput{
		{
			ResourceID:   "file_nph_under_70",
			OriginalName: "nph-under-70.nii.gz",
			ResourceKind: "file",
			SourceType:   "upload",
			SizeBytes:    12,
			OwnerUserID:  "alice",
			OwnerOrgID:   "org-a",
			Status:       "active",
			CreatedAt:    now,
			UpdatedAt:    now,
			Metadata: domain.JSONMap{
				"cohort": "NPH",
				"data_agent": domain.JSONMap{
					"caption_resources": domain.JSONMap{
						"caption": "NPH patient under seventy with shunt imaging metadata.",
						"status":  "succeeded",
					},
				},
			},
		},
		{
			ResourceID:   "file_nph_table",
			OriginalName: "nph-clinical-table.csv",
			ResourceKind: "table",
			SourceType:   "upload",
			SizeBytes:    15,
			OwnerUserID:  "alice",
			OwnerOrgID:   "org-a",
			Status:       "active",
			CreatedAt:    now.Add(time.Second),
			UpdatedAt:    now.Add(time.Second),
		},
		{
			ResourceID:   "file_control_under_70",
			OriginalName: "control-under-70.nii.gz",
			ResourceKind: "file",
			SourceType:   "bisque_import",
			SizeBytes:    20,
			OwnerUserID:  "alice",
			OwnerOrgID:   "org-a",
			Status:       "active",
			CreatedAt:    now.Add(2 * time.Second),
			UpdatedAt:    now.Add(2 * time.Second),
		},
	} {
		if _, err := store.UpsertResource(ctx, resource); err != nil {
			t.Fatalf("UpsertResource(%s): %v", resource.ResourceID, err)
		}
	}

	collection, err := store.CreateResourceCollection(ctx, domain.CreateResourceCollectionInput{
		CollectionID:   "collection_alice_nph_filters",
		OwnerUserID:    "alice",
		OwnerOrgID:     "org-a",
		Name:           "NPH filter review",
		CollectionType: "folder",
		CreatedAt:      now,
		UpdatedAt:      now,
	})
	if err != nil {
		t.Fatalf("CreateResourceCollection: %v", err)
	}
	if _, err := store.AddResourcesToCollection(ctx, domain.AddResourcesToCollectionInput{
		CollectionID:  collection.CollectionID,
		OwnerUserID:   "alice",
		OwnerOrgID:    "org-a",
		ResourceIDs:   []string{"file_nph_under_70", "file_nph_table", "file_control_under_70"},
		AddedByUserID: "alice",
		AddedAt:       now.Add(3 * time.Second),
	}); err != nil {
		t.Fatalf("AddResourcesToCollection: %v", err)
	}

	page, err := store.ListResourcesForCollectionForUser(ctx, domain.ResourceCollectionResourceListInput{
		CollectionID: collection.CollectionID,
		UserID:       "alice",
		OrgID:        "org-a",
		Query:        "nph",
		Kind:         "file",
		Source:       "upload",
		Limit:        10,
	})
	if err != nil {
		t.Fatalf("ListResourcesForCollectionForUser: %v", err)
	}
	if page.TotalCount != 1 || len(page.Resources) != 1 || page.Resources[0].ResourceID != "file_nph_under_70" {
		t.Fatalf("filtered collection resources = %+v, want only uploaded NPH file resource", page)
	}

	metadataPage, err := store.ListResourcesForCollectionForUser(ctx, domain.ResourceCollectionResourceListInput{
		CollectionID: collection.CollectionID,
		UserID:       "alice",
		OrgID:        "org-a",
		Query:        "shunt imaging metadata",
		Limit:        10,
	})
	if err != nil {
		t.Fatalf("ListResourcesForCollectionForUser metadata query: %v", err)
	}
	if metadataPage.TotalCount != 1 || len(metadataPage.Resources) != 1 || metadataPage.Resources[0].ResourceID != "file_nph_under_70" {
		t.Fatalf("metadata-filtered collection resources = %+v, want NPH shunt resource", metadataPage)
	}
}
