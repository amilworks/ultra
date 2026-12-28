package resources

import (
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"os"
	"path/filepath"
	"time"
)

// The pieces of an upload wait here until its file is complete:
// <root>/.upload_sessions/<session>/<file>/chunk-00000000.part
const piecesFolder = ".upload_sessions"

const (
	// An upload that rests this long is given up. Until then a browser can go on with it.
	idleUpload = 7 * 24 * time.Hour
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
	folder, err := os.Open(root)
	if errors.Is(err, os.ErrNotExist) {
		return 0, nil
	}
	if err != nil {
		return 0, err
	}
	defer folder.Close()
	removed := 0
	for {
		sessionIDs, err := folder.Readdirnames(256)
		if errors.Is(err, io.EOF) {
			return removed, nil
		}
		if err != nil {
			return removed, err
		}
		statuses, err := s.store.CloseIdleUploadSessions(ctx, sessionIDs, idleUpload)
		if err != nil {
			return removed, err
		}
		for _, sessionID := range sessionIDs {
			pieces := filepath.Join(root, sessionID)
			status, known := statuses[sessionID]
			if !uploadIsOver(status, known, pieces) {
				continue
			}
			if removed == limit || ctx.Err() != nil {
				return removed, ctx.Err()
			}
			if s.removeUpload(ctx, sessionID, pieces) {
				removed++
			}
		}
	}
}

func uploadIsOver(status string, known bool, pieces string) bool {
	if known {
		return status == "completed" || status == "canceled"
	}
	info, err := os.Lstat(pieces)
	return err == nil && time.Since(info.ModTime()) > idleUpload
}

// RunUploadSweep sweeps at once and then every interval, until ctx ends.
func (s *Service) RunUploadSweep(ctx context.Context, interval time.Duration) {
	ticker := time.NewTicker(interval)
	defer ticker.Stop()
	for {
		pass, cancel := context.WithTimeout(ctx, sweepMaxTime)
		removed, err := s.SweepUploads(pass, sweepMaxUploads)
		if err != nil && pass.Err() == nil {
			slog.WarnContext(ctx, "sweep of finished uploads failed", "error", err)
		}
		if removed > 0 {
			slog.InfoContext(ctx, "pieces of finished uploads removed", "uploads", removed)
		}
		cancel()
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
		}
	}
}
