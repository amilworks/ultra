package httpapi

import (
	"context"
	"errors"
	"fmt"
	"time"
)

type NoteProposalExpiryStore interface {
	ExpireNoteAppendProposals(context.Context, time.Time, int) (int, error)
	ExpireNoteReadGrants(context.Context, time.Time, int) (int, error)
}

// ExpireNoteProposals erases exact proposed Note text, and grants to read Notes,
// whose approval window is closed. This is independent of the opt-in
// resource-retention collector because proposal expiry is a privacy boundary,
// not an operator-controlled deletion policy.
func ExpireNoteProposals(ctx context.Context, store NoteProposalExpiryStore, batch int) error {
	expireAll := func(what string, expire func(context.Context, time.Time, int) (int, error)) error {
		for {
			expired, err := expire(ctx, time.Now().UTC(), batch)
			if err != nil {
				return fmt.Errorf("expire %s: %w", what, err)
			}
			if expired < batch {
				return nil
			}
		}
	}
	return errors.Join(
		expireAll("note proposals", store.ExpireNoteAppendProposals),
		expireAll("note read grants", store.ExpireNoteReadGrants),
	)
}
