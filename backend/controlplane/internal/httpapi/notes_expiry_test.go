package httpapi

import (
	"context"
	"errors"
	"slices"
	"strings"
	"testing"
	"time"
)

type expiringNotes struct {
	proposals, grants []int // how many each call expires
	proposalErr       error
}

func (s *expiringNotes) ExpireNoteAppendProposals(context.Context, time.Time, int) (int, error) {
	if s.proposalErr != nil {
		return 0, s.proposalErr
	}
	return nextCount(&s.proposals), nil
}

func (s *expiringNotes) ExpireNoteReadGrants(context.Context, time.Time, int) (int, error) {
	return nextCount(&s.grants), nil
}

func nextCount(counts *[]int) int {
	first := (*counts)[0]
	*counts = (*counts)[1:]
	return first
}

func TestExpireNoteProposalsGoesOnUntilNothingIsLeft(t *testing.T) {
	notes := &expiringNotes{proposals: []int{2, 2, 1, 0}, grants: []int{2, 0, 0}}
	if err := ExpireNoteProposals(context.Background(), notes, 2); err != nil {
		t.Fatalf("ExpireNoteProposals: %v", err)
	}
	if !slices.Equal(notes.proposals, []int{0}) || !slices.Equal(notes.grants, []int{0}) {
		t.Fatalf("calls left: proposals %v, grants %v; want one of each", notes.proposals, notes.grants)
	}
}

func TestExpireNoteProposalsExpiresReadGrantsWhenProposalsFail(t *testing.T) {
	notes := &expiringNotes{proposalErr: errors.New("the store is busy"), grants: []int{1, 0}}
	err := ExpireNoteProposals(context.Background(), notes, 2)
	if err == nil || !strings.Contains(err.Error(), "note proposals: the store is busy") {
		t.Errorf("error = %v, want the one of the proposals", err)
	}
	if !slices.Equal(notes.grants, []int{0}) {
		t.Errorf("calls left for grants: %v, want one", notes.grants)
	}
}
