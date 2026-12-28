package store

import (
	"context"
	"errors"
	"reflect"
	"sort"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

var (
	errRunEventPayloadCycle       = errors.New("run event payload contains a cycle")
	errRunEventPayloadUnsupported = errors.New("run event payload contains an unsupported mutable reference")
)

func (s *MemoryStore) AppendRunEvent(ctx context.Context, input domain.AppendRunEventInput) (domain.RunEventRecord, error) {
	_ = ctx
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.appendRunEventLocked(input)
}

// AppendRunEventIfRunActive mirrors the Postgres statement: a duplicate
// event ID returns the stored record (checked before the live-run gate so
// redelivered terminal events still replay), a missing or terminal run drops
// the event, and otherwise the event is appended.
func (s *MemoryStore) AppendRunEventIfRunActive(ctx context.Context, input domain.AppendRunEventInput) (domain.RunEventRecord, RunEventAppendOutcome, error) {
	_ = ctx
	s.mu.Lock()
	defer s.mu.Unlock()
	existing, found, err := s.runEventLocked(input.EventID)
	if err != nil {
		return domain.RunEventRecord{}, RunEventAppendOutcomeDropped, err
	}
	if found {
		return existing, RunEventAppendOutcomeDuplicate, nil
	}
	run, ok := s.runs[input.RunID]
	if !ok || run.Status.Finished() {
		return domain.RunEventRecord{}, RunEventAppendOutcomeDropped, nil
	}
	event, err := s.appendRunEventLocked(input)
	if err != nil {
		return domain.RunEventRecord{}, RunEventAppendOutcomeDropped, err
	}
	return event, RunEventAppendOutcomeAppended, nil
}

// appendRunEventLocked stores an event under the keys PostgreSQL enforces: an
// event id is used once, and a worker's number once per run.
func (s *MemoryStore) appendRunEventLocked(input domain.AppendRunEventInput) (domain.RunEventRecord, error) {
	if _, ok := s.runs[input.RunID]; !ok {
		return domain.RunEventRecord{}, ErrNotFound
	}
	if _, taken := s.runsOfEvents[input.EventID]; taken {
		return domain.RunEventRecord{}, ErrConflict
	}
	sequence := s.lastEventSequences[input.RunID] + 1
	if input.SourceSequence != 0 {
		for _, existing := range s.events[input.RunID] {
			if existing.SourceSequence == input.SourceSequence {
				return domain.RunEventRecord{}, ErrConflict
			}
		}
	}
	eventID := input.EventID
	if eventID == "" {
		eventID = domain.NewID("event")
	}
	ts := input.TS
	if ts.IsZero() {
		ts = domain.Now()
	}
	storedPayload, err := cloneRunEventPayload(input.Payload)
	if err != nil {
		return domain.RunEventRecord{}, err
	}
	event := domain.RunEventRecord{
		EventID:        eventID,
		Sequence:       sequence,
		SourceSequence: input.SourceSequence,
		RunID:          input.RunID,
		ThreadID:       input.ThreadID,
		EventKind:      input.EventKind,
		EventType:      input.EventType,
		NodeName:       input.NodeName,
		TaskID:         input.TaskID,
		CheckpointID:   input.CheckpointID,
		ScopeID:        input.ScopeID,
		AgentRole:      input.AgentRole,
		Level:          input.Level,
		TS:             ts,
		Message:        input.Message,
		Payload:        storedPayload,
	}
	returnedEvent, err := cloneRunEventRecord(event)
	if err != nil {
		return domain.RunEventRecord{}, err
	}
	s.events[input.RunID] = append(s.events[input.RunID], event)
	s.lastEventSequences[input.RunID] = sequence
	s.runsOfEvents[eventID] = input.RunID
	return returnedEvent, nil
}

func (s *MemoryStore) GetRunEvent(ctx context.Context, eventID string) (domain.RunEventRecord, bool, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.runEventLocked(eventID)
}

func (s *MemoryStore) runEventLocked(eventID string) (domain.RunEventRecord, bool, error) {
	for _, event := range s.events[s.runsOfEvents[eventID]] {
		if event.EventID == eventID {
			cloned, err := cloneRunEventRecord(event)
			return cloned, err == nil, err
		}
	}
	return domain.RunEventRecord{}, false, nil
}

func (s *MemoryStore) GetRunEventBySourceSequence(ctx context.Context, runID string, sourceSequence int64) (domain.RunEventRecord, bool, error) {
	_ = ctx
	if sourceSequence <= 0 {
		return domain.RunEventRecord{}, false, nil
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	for _, event := range s.events[strings.TrimSpace(runID)] {
		if event.SourceSequence == sourceSequence {
			cloned, err := cloneRunEventRecord(event)
			if err != nil {
				return domain.RunEventRecord{}, false, err
			}
			return cloned, true, nil
		}
	}
	return domain.RunEventRecord{}, false, nil
}

func (s *MemoryStore) ListRunEvents(ctx context.Context, runID string, limit int) ([]domain.RunEventRecord, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	return cloneLatestRunEventsPage(s.events[runID], limit)
}

// PruneRunEventDeltas mirrors PostgresStore.PruneRunEventDeltas for the in-memory store: it removes
// the listed delta kinds from TERMINAL runs completed before olderThan (never active runs), up to
// limit rows total, keeping all structural/terminal/usage events.
func (s *MemoryStore) PruneRunEventDeltas(ctx context.Context, olderThan time.Time, kinds []string, limit int) (int64, error) {
	_ = ctx
	if len(kinds) == 0 || limit <= 0 {
		return 0, nil
	}
	kindSet := make(map[string]struct{}, len(kinds))
	for _, k := range kinds {
		kindSet[k] = struct{}{}
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	var removed int64
	for runID, events := range s.events {
		if removed >= int64(limit) {
			break
		}
		run, ok := s.runs[runID]
		if !ok || !run.Status.Finished() || run.CompletedAt == nil || !run.CompletedAt.Before(olderThan) {
			continue // unknown or still-active run: never prune
		}
		kept := make([]domain.RunEventRecord, 0, len(events))
		for _, event := range events {
			if removed < int64(limit) {
				if _, prune := kindSet[event.EventKind]; prune {
					delete(s.runsOfEvents, event.EventID)
					removed++
					continue
				}
			}
			kept = append(kept, event)
		}
		s.events[runID] = kept
	}
	return removed, nil
}

func (s *MemoryStore) ListRunEventsForUser(ctx context.Context, runID string, userID string, limit int) ([]domain.RunEventRecord, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	run, ok := s.runs[runID]
	if !ok || run.UserID != userID {
		return nil, ErrNotFound
	}
	return cloneLatestRunEventsPage(s.events[runID], limit)
}

func (s *MemoryStore) ListRunEventsAfter(ctx context.Context, runID string, afterSequence int64, limit int) ([]domain.RunEventRecord, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	return cloneRunEventsPageAfter(s.events[runID], afterSequence, limit)
}

func (s *MemoryStore) ListRunEventsAfterForUser(ctx context.Context, runID string, userID string, afterSequence int64, limit int) ([]domain.RunEventRecord, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	run, ok := s.runs[runID]
	if !ok || run.UserID != userID {
		return nil, ErrNotFound
	}
	return cloneRunEventsPageAfter(s.events[runID], afterSequence, limit)
}

func cloneLatestRunEventsPage(source []domain.RunEventRecord, limit int) ([]domain.RunEventRecord, error) {
	limit = int(limit32(limit, runRecordPageSize))
	return cloneRunEventRecords(source[max(0, len(source)-limit):])
}

func cloneRunEventsPageAfter(source []domain.RunEventRecord, afterSequence int64, limit int) ([]domain.RunEventRecord, error) {
	start := sort.Search(len(source), func(index int) bool {
		return source[index].Sequence > afterSequence
	})
	return cloneRunEventRecords(pageOf(source, limit, start, runRecordPageSize))
}

func cloneRunEventRecords(source []domain.RunEventRecord) ([]domain.RunEventRecord, error) {
	events := make([]domain.RunEventRecord, 0, len(source))
	for _, event := range source {
		cloned, err := cloneRunEventRecord(event)
		if err != nil {
			return nil, err
		}
		events = append(events, cloned)
	}
	return events, nil
}

func cloneRunEventRecord(event domain.RunEventRecord) (domain.RunEventRecord, error) {
	payload, err := cloneRunEventPayload(event.Payload)
	if err != nil {
		return domain.RunEventRecord{}, err
	}
	event.Payload = payload
	return event, nil
}

type runEventPayloadVisit struct {
	typeOf      reflect.Type
	pointer     uintptr
	sliceLength int
}

func cloneRunEventPayload(payload domain.JSONMap) (domain.JSONMap, error) {
	if payload == nil {
		return domain.JSONMap{}, nil
	}
	cloned, err := cloneRunEventPayloadValue(reflect.ValueOf(payload), make(map[runEventPayloadVisit]struct{}))
	if err != nil {
		return nil, err
	}
	return cloned.Interface().(domain.JSONMap), nil
}

func cloneRunEventPayloadValue(value reflect.Value, visiting map[runEventPayloadVisit]struct{}) (reflect.Value, error) {
	switch value.Kind() {
	case reflect.Interface:
		if value.IsNil() {
			return reflect.Zero(value.Type()), nil
		}
		cloned, err := cloneRunEventPayloadValue(value.Elem(), visiting)
		if err != nil {
			return reflect.Value{}, err
		}
		result := reflect.New(value.Type()).Elem()
		if err := setRunEventPayloadValue(result, cloned); err != nil {
			return reflect.Value{}, err
		}
		return result, nil
	case reflect.Map:
		if value.IsNil() {
			return reflect.Zero(value.Type()), nil
		}
		visit := runEventPayloadVisit{typeOf: value.Type(), pointer: uintptr(value.UnsafePointer())}
		if _, ok := visiting[visit]; ok {
			return reflect.Value{}, errRunEventPayloadCycle
		}
		visiting[visit] = struct{}{}
		defer delete(visiting, visit)
		result := reflect.MakeMapWithSize(value.Type(), value.Len())
		iterator := value.MapRange()
		for iterator.Next() {
			key, err := cloneRunEventPayloadValue(iterator.Key(), visiting)
			if err != nil {
				return reflect.Value{}, err
			}
			item, err := cloneRunEventPayloadValue(iterator.Value(), visiting)
			if err != nil {
				return reflect.Value{}, err
			}
			key, err = coerceRunEventPayloadValue(key, value.Type().Key())
			if err != nil {
				return reflect.Value{}, err
			}
			item, err = coerceRunEventPayloadValue(item, value.Type().Elem())
			if err != nil {
				return reflect.Value{}, err
			}
			result.SetMapIndex(key, item)
		}
		return result, nil
	case reflect.Slice:
		if value.IsNil() {
			return reflect.Zero(value.Type()), nil
		}
		visit := runEventPayloadVisit{
			typeOf:      value.Type(),
			pointer:     uintptr(value.UnsafePointer()),
			sliceLength: value.Len(),
		}
		if _, ok := visiting[visit]; ok {
			return reflect.Value{}, errRunEventPayloadCycle
		}
		visiting[visit] = struct{}{}
		defer delete(visiting, visit)
		result := reflect.MakeSlice(value.Type(), value.Len(), value.Len())
		for index := 0; index < value.Len(); index++ {
			item, err := cloneRunEventPayloadValue(value.Index(index), visiting)
			if err != nil {
				return reflect.Value{}, err
			}
			if err := setRunEventPayloadValue(result.Index(index), item); err != nil {
				return reflect.Value{}, err
			}
		}
		return result, nil
	case reflect.Pointer:
		if value.IsNil() {
			return reflect.Zero(value.Type()), nil
		}
		visit := runEventPayloadVisit{typeOf: value.Type(), pointer: uintptr(value.UnsafePointer())}
		if _, ok := visiting[visit]; ok {
			return reflect.Value{}, errRunEventPayloadCycle
		}
		visiting[visit] = struct{}{}
		defer delete(visiting, visit)
		item, err := cloneRunEventPayloadValue(value.Elem(), visiting)
		if err != nil {
			return reflect.Value{}, err
		}
		result := reflect.New(value.Type().Elem())
		if err := setRunEventPayloadValue(result.Elem(), item); err != nil {
			return reflect.Value{}, err
		}
		return coerceRunEventPayloadValue(result, value.Type())
	case reflect.Array:
		result := reflect.New(value.Type()).Elem()
		for index := 0; index < value.Len(); index++ {
			item, err := cloneRunEventPayloadValue(value.Index(index), visiting)
			if err != nil {
				return reflect.Value{}, err
			}
			if err := setRunEventPayloadValue(result.Index(index), item); err != nil {
				return reflect.Value{}, err
			}
		}
		return result, nil
	case reflect.Struct:
		valueType := value.Type()
		for index := 0; index < value.NumField(); index++ {
			field := valueType.Field(index)
			if field.PkgPath != "" && runEventPayloadTypeHasReferences(field.Type, make(map[reflect.Type]struct{})) {
				return reflect.Value{}, errRunEventPayloadUnsupported
			}
		}
		result := reflect.New(valueType).Elem()
		if err := setRunEventPayloadValue(result, value); err != nil {
			return reflect.Value{}, err
		}
		for index := 0; index < value.NumField(); index++ {
			if valueType.Field(index).PkgPath != "" {
				continue
			}
			field, err := cloneRunEventPayloadValue(value.Field(index), visiting)
			if err != nil {
				return reflect.Value{}, err
			}
			if err := setRunEventPayloadValue(result.Field(index), field); err != nil {
				return reflect.Value{}, err
			}
		}
		return result, nil
	case reflect.Chan, reflect.Func, reflect.UnsafePointer:
		return reflect.Value{}, errRunEventPayloadUnsupported
	case reflect.Invalid:
		return reflect.Value{}, errRunEventPayloadUnsupported
	default:
		return value, nil
	}
}

func setRunEventPayloadValue(destination reflect.Value, value reflect.Value) error {
	coerced, err := coerceRunEventPayloadValue(value, destination.Type())
	if err != nil {
		return err
	}
	destination.Set(coerced)
	return nil
}

func coerceRunEventPayloadValue(value reflect.Value, targetType reflect.Type) (reflect.Value, error) {
	if !value.IsValid() {
		return reflect.Value{}, errRunEventPayloadUnsupported
	}
	if value.Type() == targetType {
		return value, nil
	}
	if value.Type().AssignableTo(targetType) {
		result := reflect.New(targetType).Elem()
		result.Set(value)
		return result, nil
	}
	if value.Type().ConvertibleTo(targetType) {
		return value.Convert(targetType), nil
	}
	return reflect.Value{}, errRunEventPayloadUnsupported
}

func runEventPayloadTypeHasReferences(valueType reflect.Type, visiting map[reflect.Type]struct{}) bool {
	switch valueType.Kind() {
	case reflect.Map, reflect.Slice, reflect.Pointer, reflect.Interface, reflect.Chan, reflect.Func, reflect.UnsafePointer:
		return true
	case reflect.Array:
		return runEventPayloadTypeHasReferences(valueType.Elem(), visiting)
	case reflect.Struct:
		if _, ok := visiting[valueType]; ok {
			return false
		}
		visiting[valueType] = struct{}{}
		defer delete(visiting, valueType)
		for index := 0; index < valueType.NumField(); index++ {
			if runEventPayloadTypeHasReferences(valueType.Field(index).Type, visiting) {
				return true
			}
		}
		return false
	default:
		return false
	}
}
