package resources

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

// ScanCounts says what Scan did with the files in the upload folder.
type ScanCounts struct {
	Entered int
	Known   int // the catalog had them
	LeftOut int // the log gives the reason for each
}

// leftOut is the reason why Scan does not enter a file. It goes on with the next one.
type leftOut struct{ error }

// Scan enters the files that the catalog lacks: they are from before there was a catalog, or newer than a database
// that was restored from a backup. It reads the whole upload folder, so an operator starts it, and the server never
// does. It may run beside the server and be repeated.
//
// A file needs the note of its owner, which every version writes only once the content is complete. An upload that
// still has a recovery file is left to Recover, and folders such as OME-Zarr images are left out. The limits of the
// owner do not apply, because the file is stored already.
func (s *Service) Scan(ctx context.Context) (ScanCounts, error) {
	var counts ScanCounts
	root, err := os.OpenRoot(s.root)
	if err != nil {
		return counts, err
	}
	defer root.Close()
	files, err := os.ReadDir(s.root)
	if err != nil {
		return counts, err
	}
	for _, file := range files {
		if file.IsDir() || strings.HasPrefix(file.Name(), ".") {
			continue
		}
		known, err := s.scanFile(ctx, root, file.Name())
		var reason leftOut
		switch {
		case errors.As(err, &reason):
			slog.WarnContext(ctx, "a file was left out of the catalog", "file", file.Name(), "reason", err)
			counts.LeftOut++
		case err != nil:
			return counts, fmt.Errorf("%s: %w", file.Name(), err)
		case known:
			counts.Known++
		default:
			counts.Entered++
		}
	}
	return counts, nil
}

func (s *Service) scanFile(ctx context.Context, root *os.Root, place string) (known bool, err error) {
	resourceID, name, ok := strings.Cut(place, "__")
	if !ok || !SafeID(resourceID) {
		return false, leftOut{errors.New("its name does not begin with the ID of a file")}
	}
	if _, known, err := s.store.GetResourceLifecycleStatus(ctx, resourceID); err != nil || known {
		return known, err
	}
	lock, err := tryLock(ctx, root, resourceID)
	if err != nil {
		return false, leftOut{err}
	}
	defer lock.drop()
	entry := adoption{ResourceID: resourceID, Place: place}
	if _, err := root.Lstat(entry.note()); !errors.Is(err, os.ErrNotExist) {
		return false, leftOut{errors.Join(errors.New("its upload was interrupted, and the server finishes it"), err)}
	}
	var owner ownerNote
	if err := readNote(root, entry.ownerNote(), &owner); err != nil {
		return false, leftOut{fmt.Errorf("nothing says whose it is: %w", err)}
	}
	info, err := root.Lstat(place)
	if err == nil {
		err = findContent(root, &entry)
	}
	if err != nil {
		return false, leftOut{err}
	}
	entry.Owner, entry.CreatedAt = owner.Owner.normalized(), info.ModTime().UTC()
	entry.Upload = owner.upload(name, "resource.migrated")
	adopted, err := s.enter(ctx, s.input(entry))
	if errors.Is(err, store.ErrConflict) {
		return false, leftOut{err}
	}
	return adopted.Existing, err
}
