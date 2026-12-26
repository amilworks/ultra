package resources

import (
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"syscall"
)

func resourceDeletionIntentName(resourceID string) string {
	return resourceID + ".delete.json"
}

func recoveryName(resourceID string) string {
	return resourceID + ".catalog-reconcile.json"
}

func resourceFilesystemTombstoneName(resourceID string) string {
	return filepath.Join(resourcePermanentTombstoneDir, resourceID)
}

func resourceFilesystemDeleteFenceName(resourceID string) string {
	return filepath.Join(resourceSoftDeleteFenceDir, resourceID)
}

func resourceFilesystemTerminalCleanupName(resourceID string) string {
	return filepath.Join(resourceTerminalCleanupDir, resourceID)
}

func resourceFilesystemPermanentlyTombstoned(root *os.Root, resourceID string) (bool, error) {
	return resourceFilesystemMarkerExists(root, resourceID, resourceFilesystemTombstoneName(resourceID))
}

func resourceFilesystemSoftDeleteFenced(root *os.Root, resourceID string) (bool, error) {
	return resourceFilesystemMarkerExists(root, resourceID, resourceFilesystemDeleteFenceName(resourceID))
}

type resourceFilesystemMarkerScanner struct {
	directory *os.Root
	opened    *os.File
	label     string
}

func openResourceFilesystemMarkerScanner(
	root *os.Root,
	relativeDirectory string,
	label string,
) (*resourceFilesystemMarkerScanner, error) {
	if root == nil {
		return nil, errors.New("upload root is unavailable")
	}
	directory, err := root.OpenRoot(relativeDirectory)
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, fmt.Errorf("open %s directory: %w", label, err)
	}
	opened, err := directory.Open(".")
	if err != nil {
		_ = directory.Close()
		return nil, fmt.Errorf("open %s listing: %w", label, err)
	}
	return &resourceFilesystemMarkerScanner{
		directory: directory,
		opened:    opened,
		label:     label,
	}, nil
}

func (scanner *resourceFilesystemMarkerScanner) close() error {
	if scanner == nil {
		return nil
	}
	return errors.Join(scanner.opened.Close(), scanner.directory.Close())
}

// next advances one retained directory cursor by at most limit physical
// entries. Entry-local corruption is reported separately from a directory-wide
// read failure so one malformed marker cannot block valid repair or startup.
func (scanner *resourceFilesystemMarkerScanner) next(
	limit int,
) (resourceIDs []string, diagnostics []error, exhausted bool, err error) {
	if scanner == nil || scanner.opened == nil || scanner.directory == nil {
		return nil, nil, true, nil
	}
	if limit <= 0 {
		return nil, nil, false, errors.New("resource marker scan limit must be positive")
	}
	entries, readErr := scanner.opened.ReadDir(limit)
	for _, entry := range entries {
		info, statErr := scanner.directory.Lstat(entry.Name())
		if statErr != nil {
			if !errors.Is(statErr, os.ErrNotExist) {
				diagnostics = append(
					diagnostics,
					fmt.Errorf("inspect %s %q: %w", scanner.label, entry.Name(), statErr),
				)
			}
			continue
		}
		if !info.Mode().IsRegular() {
			diagnostics = append(
				diagnostics,
				fmt.Errorf("%s %q is not a regular file", scanner.label, entry.Name()),
			)
			continue
		}
		resourceIDs = append(resourceIDs, entry.Name())
	}
	if errors.Is(readErr, io.EOF) {
		exhausted = true
	} else if readErr != nil {
		err = fmt.Errorf("read %s directory: %w", scanner.label, readErr)
	}
	return resourceIDs, diagnostics, exhausted, err
}

func scanResourceFilesystemSoftDeleteFenceIDs(
	root *os.Root,
) ([]string, []error, error) {
	scanner, err := openResourceFilesystemMarkerScanner(
		root,
		filepath.Join(resourceTombstoneDir, resourceSoftDeleteFenceDir),
		"soft-delete fence",
	)
	if err != nil || scanner == nil {
		return nil, nil, err
	}
	defer scanner.close() //nolint:errcheck // a read-only scan reports read failures directly
	resourceIDs := []string{}
	var diagnostics []error
	for {
		batch, batchDiagnostics, exhausted, scanErr := scanner.next(256)
		resourceIDs = append(resourceIDs, batch...)
		diagnostics = append(diagnostics, batchDiagnostics...)
		if scanErr != nil {
			return resourceIDs, diagnostics, scanErr
		}
		if exhausted {
			break
		}
	}
	sort.Strings(resourceIDs)
	return resourceIDs, diagnostics, nil
}

func resourceFilesystemMarkerExists(root *os.Root, resourceID string, name string) (bool, error) {
	if root == nil || !SafeID(resourceID) {
		return false, errors.New("invalid resource filesystem tombstone target")
	}
	info, err := root.Lstat(filepath.Join(resourceTombstoneDir, name))
	if errors.Is(err, os.ErrNotExist) {
		return false, nil
	}
	if err != nil {
		return false, fmt.Errorf("inspect resource filesystem tombstone: %w", err)
	}
	if !info.Mode().IsRegular() {
		return false, errors.New("resource filesystem tombstone is not a regular file")
	}
	return true, nil
}

// ensureResourceFilesystemTombstone publishes the cross-process deletion
// evidence before authoritative bytes are removed. Publishers check this file
// before and after acquiring the lifecycle lock, so a stale worker cannot
// recreate a source or derivative after retention cleanup starts.
func ensureResourceFilesystemTombstone(root *os.Root, resourceID string) error {
	if err := ensureResourceFilesystemMarker(
		root,
		resourceID,
		resourceFilesystemTombstoneName(resourceID),
		[]byte("deleted\n"),
	); err != nil {
		return err
	}
	return ensureResourceFilesystemMarker(
		root,
		resourceID,
		resourceFilesystemTerminalCleanupName(resourceID),
		[]byte("pending\n"),
	)
}

// ensureResourceFilesystemDeleteFence publishes the reversible half of a soft
// delete before the catalog transition. It remains for the restore window and
// blocks stale publishers without destroying the retained source generation.
func ensureResourceFilesystemDeleteFence(root *os.Root, resourceID string) error {
	return ensureResourceFilesystemMarker(
		root,
		resourceID,
		resourceFilesystemDeleteFenceName(resourceID),
		[]byte("soft-deleted\n"),
	)
}

func ensureResourceFilesystemMarker(root *os.Root, resourceID string, name string, contents []byte) error {
	if root == nil || !SafeID(resourceID) {
		return errors.New("invalid resource filesystem tombstone target")
	}
	markerKind := filepath.Dir(name)
	markerName := filepath.Base(name)
	if markerName != resourceID || (markerKind != resourcePermanentTombstoneDir && markerKind != resourceSoftDeleteFenceDir && markerKind != resourceTerminalCleanupDir) {
		return errors.New("invalid resource filesystem marker name")
	}
	markerDirectory := filepath.Join(resourceTombstoneDir, markerKind)
	if err := root.MkdirAll(markerDirectory, 0o700); err != nil {
		return fmt.Errorf("prepare resource tombstone directory: %w", err)
	}
	// A durable marker is not sufficient if a newly-created ancestor can be
	// lost independently. Persist both directory entries before publishing the
	// marker that authorizes destructive cleanup.
	if err := SyncDirectory(root); err != nil {
		return fmt.Errorf("sync resource tombstone root: %w", err)
	}
	if err := syncRootChildDirectory(root, resourceTombstoneDir); err != nil {
		return fmt.Errorf("sync resource tombstone hierarchy: %w", err)
	}
	tombstoneRoot, err := root.OpenRoot(markerDirectory)
	if err != nil {
		return fmt.Errorf("open resource tombstone directory: %w", err)
	}
	defer tombstoneRoot.Close()
	file, err := tombstoneRoot.OpenFile(markerName, os.O_CREATE|os.O_EXCL|os.O_WRONLY|syscall.O_NOFOLLOW, 0o600)
	if err != nil {
		if !errors.Is(err, os.ErrExist) {
			return fmt.Errorf("create resource filesystem tombstone: %w", err)
		}
		info, statErr := tombstoneRoot.Lstat(markerName)
		if statErr != nil || !info.Mode().IsRegular() {
			return errors.New("existing resource filesystem tombstone is invalid")
		}
		return nil
	}
	created := true
	defer func() {
		_ = file.Close()
		if created {
			_ = tombstoneRoot.Remove(markerName)
		}
	}()
	if _, err := file.Write(contents); err != nil {
		return fmt.Errorf("write resource filesystem tombstone: %w", err)
	}
	if err := file.Sync(); err != nil {
		return fmt.Errorf("sync resource filesystem tombstone: %w", err)
	}
	if err := file.Close(); err != nil {
		return fmt.Errorf("close resource filesystem tombstone: %w", err)
	}
	if err := SyncDirectory(tombstoneRoot); err != nil {
		return fmt.Errorf("sync resource tombstone directory: %w", err)
	}
	created = false
	return nil
}

func removeResourceFilesystemTerminalCleanupMarker(root *os.Root, resourceID string) error {
	if root == nil || !SafeID(resourceID) {
		return errors.New("invalid resource terminal cleanup target")
	}
	directory, err := root.OpenRoot(filepath.Join(resourceTombstoneDir, resourceTerminalCleanupDir))
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return fmt.Errorf("open terminal cleanup directory: %w", err)
	}
	defer directory.Close()
	info, err := directory.Lstat(resourceID)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil || !info.Mode().IsRegular() {
		return errors.New("resource terminal cleanup marker is invalid")
	}
	if err := directory.Remove(resourceID); err != nil && !errors.Is(err, os.ErrNotExist) {
		return fmt.Errorf("remove resource terminal cleanup marker: %w", err)
	}
	return SyncDirectory(directory)
}

func removeResourceFilesystemDeleteFence(root *os.Root, resourceID string) error {
	if root == nil || !SafeID(resourceID) {
		return errors.New("invalid resource filesystem delete fence target")
	}
	tombstoneRoot, err := root.OpenRoot(filepath.Join(resourceTombstoneDir, resourceSoftDeleteFenceDir))
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return fmt.Errorf("open resource tombstone directory: %w", err)
	}
	defer tombstoneRoot.Close()
	name := resourceID
	info, err := tombstoneRoot.Lstat(name)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return fmt.Errorf("inspect resource filesystem delete fence: %w", err)
	}
	if !info.Mode().IsRegular() {
		return errors.New("resource filesystem delete fence is not a regular file")
	}
	if err := tombstoneRoot.Remove(name); err != nil && !errors.Is(err, os.ErrNotExist) {
		return fmt.Errorf("remove resource filesystem delete fence: %w", err)
	}
	if err := SyncDirectory(tombstoneRoot); err != nil {
		return fmt.Errorf("sync resource tombstone directory: %w", err)
	}
	return nil
}
