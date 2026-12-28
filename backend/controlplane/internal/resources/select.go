package resources

import (
	"context"
	"fmt"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

// MaxFiles is how many files one request can be about.
const MaxFiles = 10_000

// Select returns a folder that a person can read and the files in it. A folder with more files than one request can be
// about is refused, so that nobody takes a part of it for the whole.
func (s *Service) Select(ctx context.Context, reader Owner, folderID string) (domain.ResourceCollectionRecord, []domain.ResourceRecord, error) {
	folder, err := s.store.GetResourceCollectionForUser(ctx, folderID, reader.UserID, reader.OrgID)
	if err != nil {
		return domain.ResourceCollectionRecord{}, nil, err
	}
	page, err := s.store.ListResourcesForCollectionForUser(ctx, domain.ResourceCollectionResourceListInput{
		CollectionID: folder.CollectionID, UserID: reader.UserID, OrgID: reader.OrgID, Limit: MaxFiles,
	})
	if err != nil {
		return domain.ResourceCollectionRecord{}, nil, err
	}
	if page.TotalCount > MaxFiles {
		return domain.ResourceCollectionRecord{}, nil, InvalidError(fmt.Sprintf(
			"folder %q contains too many resources for one request: %d, the limit is %d", folder.Name, page.TotalCount, MaxFiles))
	}
	return folder, page.Resources, nil
}

// own returns the person's files with these ids, whatever their status. If one is not theirs, there are none.
func (s *Service) own(ctx context.Context, owner Owner, resourceIDs []string) ([]domain.ResourceRecord, error) {
	seen := map[string]bool{"": true}
	named := make([]string, 0, len(resourceIDs))
	for _, resourceID := range resourceIDs {
		if resourceID = strings.TrimSpace(resourceID); !seen[resourceID] {
			seen[resourceID] = true
			named = append(named, resourceID)
		}
	}
	if len(named) == 0 {
		return nil, InvalidError("resource_ids must include at least one resource")
	}
	if len(named) > MaxFiles {
		return nil, InvalidError(fmt.Sprintf("resource_ids cannot include more than %d resources", MaxFiles))
	}
	files := make([]domain.ResourceRecord, 0, len(named))
	for _, resourceID := range named {
		file, err := s.store.GetResourceForOwner(ctx, resourceID, owner.UserID, owner.OrgID)
		if err != nil {
			return nil, err
		}
		files = append(files, file)
	}
	return files, nil
}
