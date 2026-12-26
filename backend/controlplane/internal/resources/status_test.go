package resources

import (
	"context"
	"errors"
	"slices"
	"strings"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

// unsure is a store that fails when the status of a file changes. It may have saved the change.
type unsure struct {
	*catalog
	saved bool
}

func (u unsure) SoftDeleteResourceForUserWithEvent(ctx context.Context, input domain.ResourceLifecycleMutationInput) (domain.ResourceLifecycleMutationResult, error) {
	if u.saved {
		_, _ = u.catalog.SoftDeleteResourceForUserWithEvent(ctx, input)
	}
	return domain.ResourceLifecycleMutationResult{}, errors.New("connection lost")
}

func (u unsure) RestoreResourceForUserWithEvent(ctx context.Context, input domain.ResourceLifecycleMutationInput) (domain.ResourceLifecycleMutationResult, error) {
	if u.saved {
		_, _ = u.catalog.RestoreResourceForUserWithEvent(ctx, input)
	}
	return domain.ResourceLifecycleMutationResult{}, errors.New("connection lost")
}

// Whatever goes wrong, a file has a fence on the disk exactly while the catalog says that it is deleted.
func TestTheFenceFollowsTheCatalog(t *testing.T) {
	opposite := map[string]string{
		domain.ResourceStatusDeleted: domain.ResourceStatusActive, domain.ResourceStatusActive: domain.ResourceStatusDeleted,
	}
	for wanted, before := range opposite {
		for _, saved := range []bool{false, true} {
			files, mem := newService(t)
			file, err := files.Ingest(context.Background(), ann("a.txt"), strings.NewReader("content"))
			if err != nil {
				t.Fatal(err)
			}
			if before == domain.ResourceStatusDeleted {
				deleteFile(t, files, file.ResourceID)
			}
			files.store = unsure{mem, saved}
			change, err := files.SetStatus(context.Background(), ann("").Owner, []string{file.ResourceID}, wanted, "")
			if (err == nil) != saved || (saved && change.Resources[0].Status != wanted) {
				t.Fatalf("%s, saved = %v: %+v, %v", wanted, saved, change, err)
			}
			now := before
			if saved {
				now = wanted
			}
			current, err := mem.GetResourceForOwner(context.Background(), file.ResourceID, "ann", "lab")
			fenced := slices.Contains(onDisk(t, files), ".tombstones/deleted/"+file.ResourceID)
			if err != nil || current.Status != now || fenced != (now == domain.ResourceStatusDeleted) {
				t.Fatalf("%s, saved = %v: status = %q, %v, fence = %v", wanted, saved, current.Status, err, fenced)
			}
		}
	}
}
