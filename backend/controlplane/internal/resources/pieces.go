package resources

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

// The pieces of an upload wait here until its file is complete:
// <root>/.upload_sessions/<session>/<file>/chunk-00000000.part
const piecesFolder = ".upload_sessions"

const (
	// An upload that rests this long is given up. Until then a browser can go on with it.
	idleUpload = 7 * 24 * time.Hour
	// Staged content that did not change for this long was left by a crash.
	idleStaged = 24 * time.Hour
	// One pass of the sweep stops after this many uploads or this much time; the next one goes on.
	sweepMaxUploads = 1000
	sweepMaxTime    = 10 * time.Minute
)

func (s *Service) uploadPieces(sessionID string) string {
	return filepath.Join(s.root, piecesFolder, SafePathToken(sessionID))
}

// FilePieces is the folder with the pieces of one file of an upload.
func (s *Service) FilePieces(sessionID string, fileToken string) string {
	return filepath.Join(s.uploadPieces(sessionID), SafePathToken(fileToken))
}

// PiecePath is where one piece of a file is kept.
func (s *Service) PiecePath(sessionID string, fileToken string, index int) string {
	return filepath.Join(s.FilePieces(sessionID, fileToken), fmt.Sprintf("chunk-%08d.part", index))
}

// RemoveFilePieces removes the pieces of a file that is stored. What it cannot remove is left to the sweep.
func (s *Service) RemoveFilePieces(ctx context.Context, sessionID string, fileToken string) {
	if sessionID != "" && fileToken != "" {
		removePieces(ctx, s.FilePieces(sessionID, fileToken))
	}
}

// RemoveUploadPieces removes the pieces of an upload that is over. What it cannot remove is left to the sweep.
func (s *Service) RemoveUploadPieces(ctx context.Context, sessionID string) {
	if sessionID != "" {
		s.removeUpload(ctx, sessionID, s.uploadPieces(sessionID))
	}
}

// removeUpload removes the folder with the pieces of an upload. It keeps the pieces of a file of the catalog whose
// content is missing or cut off: they can be all that is left of it, until its owner deletes it or uploads it again.
func (s *Service) removeUpload(ctx context.Context, sessionID string, folder string) bool {
	entries, err := os.ReadDir(folder)
	if errors.Is(err, os.ErrNotExist) {
		return true
	}
	damaged := map[string]string{}
	if err == nil && len(entries) > 0 {
		damaged, err = s.damagedFiles(ctx, sessionID)
	}
	if err != nil {
		slog.WarnContext(ctx, "pieces of an upload were not removed", "folder", folder, "error", err)
		return false
	}
	kept := false
	for _, entry := range entries {
		if resourceID, needed := damaged[entry.Name()]; needed {
			slog.WarnContext(ctx, "pieces of an upload were kept: the stored file is missing or cut off",
				"folder", filepath.Join(folder, entry.Name()), "resource_id", resourceID)
			kept = true
		} else {
			kept = !removePieces(ctx, filepath.Join(folder, entry.Name())) || kept
		}
	}
	return !kept && removePieces(ctx, folder)
}

// Assemble puts the pieces of a file together. It checks each piece again, and the whole against the digest that the
// browser announced.
func (s *Service) Assemble(file domain.UploadSessionFileRecord, pieces []domain.UploadChunkRecord) (StagedFile, error) {
	if err := checkPieces(file, pieces); err != nil {
		return StagedFile{}, err
	}
	staged, err := s.stage(file.OriginalName, func(out io.Writer) error {
		for _, piece := range pieces {
			if err := s.appendPiece(out, piece); err != nil {
				return err
			}
		}
		return nil
	})
	if err != nil {
		return StagedFile{}, err
	}
	if file.DeclaredSHA256 != "" && !strings.EqualFold(file.DeclaredSHA256, staged.SHA256) {
		s.Discard(staged)
		return StagedFile{}, InvalidError("completed file checksum mismatch")
	}
	return staged, nil
}

// checkPieces sorts the pieces and makes sure that together they are the whole file.
func checkPieces(file domain.UploadSessionFileRecord, pieces []domain.UploadChunkRecord) error {
	slices.SortFunc(pieces, func(a, b domain.UploadChunkRecord) int { return a.ChunkIndex - b.ChunkIndex })
	size := int64(0)
	for index, piece := range pieces {
		if piece.ChunkIndex != index || piece.Status != "verified" || piece.Offset != size || piece.SizeBytes <= 0 {
			return InvalidError("upload chunks are incomplete")
		}
		size += piece.SizeBytes
	}
	if size != file.SizeBytes {
		return InvalidError("upload chunks are incomplete")
	}
	return nil
}

func (s *Service) appendPiece(out io.Writer, piece domain.UploadChunkRecord) error {
	file, err := os.Open(s.PiecePath(piece.SessionID, piece.FileToken, piece.ChunkIndex))
	if err != nil {
		return err
	}
	defer file.Close()
	digest := sha256.New()
	size, err := Copy(io.MultiWriter(out, digest), file)
	if err != nil {
		return err
	}
	if size != piece.SizeBytes {
		return InvalidError("chunk size changed before commit")
	}
	if piece.SHA256 != "" && !strings.EqualFold(piece.SHA256, hex.EncodeToString(digest.Sum(nil))) {
		return InvalidError("chunk checksum mismatch before commit")
	}
	return nil
}

func removePieces(ctx context.Context, folder string) bool {
	if err := os.RemoveAll(folder); err != nil {
		slog.WarnContext(ctx, "pieces of an upload were not removed", "folder", folder, "error", err)
		return false
	}
	return true
}

// SweepUploads removes the pieces of uploads that are over: finished, cancelled, or without activity for a week.
// An upload that rested too long is cancelled first, so that a browser which comes back starts it anew.
func (s *Service) SweepUploads(ctx context.Context, limit int) (int, error) {
	root := filepath.Join(s.root, piecesFolder)
	return sweep(ctx, root, limit, func(sessionIDs []string) ([]string, error) {
		statuses, err := s.store.CloseIdleUploadSessions(ctx, sessionIDs, idleUpload)
		return slices.DeleteFunc(sessionIDs, func(sessionID string) bool {
			status, known := statuses[sessionID]
			return !uploadIsOver(status, known, filepath.Join(root, sessionID))
		}), err
	}, func(sessionID string) bool {
		return s.removeUpload(ctx, sessionID, filepath.Join(root, sessionID))
	})
}

func uploadIsOver(status string, known bool, pieces string) bool {
	if known {
		return status == "completed" || status == "canceled"
	}
	info, err := os.Lstat(pieces)
	return err == nil && time.Since(info.ModTime()) > idleUpload
}

// SweepFolders removes the folders, such as OME-Zarr images, whose upload is over without having made them a resource.
// One that the database does not know at all stays: it can be newer than a database that was restored from a backup.
func (s *Service) SweepFolders(ctx context.Context, limit int) (int, error) {
	return sweep(ctx, filepath.Join(s.root, BundlesDir), limit, func(folderIDs []string) ([]string, error) {
		return s.store.AbandonedFolders(ctx, folderIDs, idleUpload)
	}, func(folderID string) bool {
		if err := s.removeFolder(ctx, folderID); err != nil {
			slog.WarnContext(ctx, "the folder of an upload that is over was not removed", "resource_id", folderID, "error", err)
			return false
		}
		return true
	})
}

// removeFolder removes a folder that is no resource. The notes of an adoption say that it is one, or becomes one now.
func (s *Service) removeFolder(ctx context.Context, folderID string) error {
	root, err := os.OpenRoot(s.root)
	if err != nil {
		return err
	}
	defer root.Close()
	lock, err := tryLock(ctx, root, folderID)
	if err != nil {
		return err
	}
	defer lock.drop()
	entry := adoption{ResourceID: folderID}
	for _, note := range []string{entry.note(), entry.ownerNote()} {
		if _, err := root.Lstat(note); !errors.Is(err, os.ErrNotExist) {
			return errors.Join(fmt.Errorf("%s belongs to it", note), err)
		}
	}
	return root.RemoveAll(filepath.Join(BundlesDir, folderID))
}

// sweep goes through the names in folder and removes those that over returns. It stops at limit, or when ctx ends.
func sweep(
	ctx context.Context, folder string, limit int, over func(names []string) ([]string, error), remove func(name string) bool,
) (removed int, err error) {
	uploads, err := os.Open(folder)
	if errors.Is(err, os.ErrNotExist) {
		return 0, nil
	}
	if err != nil {
		return 0, err
	}
	defer uploads.Close()
	for {
		names, err := uploads.Readdirnames(256)
		if errors.Is(err, io.EOF) {
			return removed, nil
		}
		if err == nil {
			names, err = over(names)
		}
		if err != nil {
			return removed, err
		}
		for _, name := range names {
			if removed == limit || ctx.Err() != nil {
				return removed, ctx.Err()
			}
			if remove(name) {
				removed++
			}
		}
	}
}

// sweepStaged removes content that was never completed. Content with a recovery file belongs to Recover.
func (s *Service) sweepStaged() error {
	folder := filepath.Join(s.root, incomingFolder)
	files, err := os.ReadDir(folder)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	var errs []error
	for _, file := range files {
		info, err := file.Info()
		if err != nil || time.Since(info.ModTime()) < idleStaged {
			continue
		}
		resourceID, _, _ := strings.Cut(file.Name(), "__")
		if _, err := os.Lstat(filepath.Join(s.root, adoption{ResourceID: resourceID}.note())); errors.Is(err, os.ErrNotExist) {
			errs = append(errs, os.Remove(filepath.Join(folder, file.Name())))
		}
	}
	return errors.Join(errs...)
}

// Sweep removes what uploads left behind. It ends after ten minutes or a thousand uploads; the next pass goes on.
func (s *Service) Sweep(ctx context.Context) (removed int, err error) {
	pass, cancel := context.WithTimeout(ctx, sweepMaxTime)
	defer cancel()
	uploads, uploadErr := s.SweepUploads(pass, sweepMaxUploads)
	folders, folderErr := s.SweepFolders(pass, sweepMaxUploads)
	if err = errors.Join(uploadErr, folderErr); pass.Err() != nil {
		err = nil
	}
	return uploads + folders, errors.Join(err, s.sweepStaged())
}
