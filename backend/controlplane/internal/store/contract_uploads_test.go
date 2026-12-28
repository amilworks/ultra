package store

import (
	"fmt"
	"slices"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

func uploadEventID(event domain.UploadSessionEventRecord) string { return event.EventID }

// newUpload opens an upload session. The input needs only what the case is about.
func (c contract) newUpload(owner someone, input domain.CreateUploadSessionInput) domain.UploadSessionRecord {
	c.Helper()
	input.OwnerUserID, input.OwnerOrgID = owner.userID, owner.orgID
	session, err := c.store.CreateUploadSession(c.Context(), input)
	c.must(err)
	return session
}

func (c contract) putUploadFile(session domain.UploadSessionRecord, token string, size int64, status string) domain.UploadSessionFileRecord {
	c.Helper()
	file, err := c.store.UpsertUploadSessionFile(c.Context(), domain.UpsertUploadSessionFileInput{
		SessionID: session.SessionID, FileToken: token, OriginalName: token + ".bin", SizeBytes: size, Status: status,
	})
	c.must(err)
	return file
}

func uploadPiece(session domain.UploadSessionRecord, token string, size int64, sha256 string, status string) domain.UpsertUploadChunkInput {
	return domain.UpsertUploadChunkInput{
		SessionID: session.SessionID, FileToken: token, SizeBytes: size, SHA256: sha256, Status: status, ReceivedAt: domain.Now(),
	}
}

// uploaded checks the progress that the session and its totals show.
func (c contract) uploaded(session domain.UploadSessionRecord, received int64, verified int64, committed int64, complete bool) {
	c.Helper()
	want := domain.UploadSessionTotals{BytesReceived: received, BytesVerified: verified, BytesCommitted: committed, AllComplete: complete}
	totals, err := c.store.GetUploadSessionTotals(c.Context(), session.SessionID)
	c.must(err)
	if totals != want {
		c.Fatalf("totals = %+v, want %+v", totals, want)
	}
	stored, err := c.store.GetUploadSessionForUser(c.Context(), session.SessionID, session.OwnerUserID, session.OwnerOrgID)
	c.must(err)
	if stored.BytesReceived != received || stored.BytesVerified != verified || stored.BytesCommitted != committed {
		c.Fatalf("session = %+v, want %+v", stored, want)
	}
}

var uploadContract = []contractCase{
	{"an upload keeps where its files and pieces belong", func(c contract) {
		owner := newSomeone()
		session := c.newUpload(owner, domain.CreateUploadSessionInput{ProjectID: "project-a", TotalBytes: 12, BrowserFingerprint: "folder-a"})
		if session.SessionID == "" || session.Status != "active" || session.SourceType != "upload" || session.TotalBytes != 12 {
			c.Fatalf("session = %+v", session)
		}
		_, err := c.store.CreateUploadSessionFiles(c.Context(), []domain.UpsertUploadSessionFileInput{{
			SessionID: session.SessionID, FileToken: "file-a", OriginalName: "cells.ome.tiff", RelativePath: "batch-a/cells.ome.tiff",
			ContentType: "image/tiff", SizeBytes: 12, DeclaredSHA256: "declared", Status: "active",
		}})
		c.must(err)
		piece := uploadPiece(session, "file-a", 4, "abcdef", "verified")
		piece.ChunkIndex, piece.Offset, piece.StorageURI = 2, 8, "file:///pieces/2"
		_, err = c.store.UpsertUploadChunk(c.Context(), piece)
		c.must(err)

		files, err := c.store.ListUploadSessionFiles(c.Context(), session.SessionID)
		c.must(err)
		if len(files) != 1 || files[0].RelativePath != "batch-a/cells.ome.tiff" || files[0].ContentType != "image/tiff" || files[0].DeclaredSHA256 != "declared" {
			c.Fatalf("files = %+v", files)
		}
		pieces, err := c.store.ListUploadSessionChunks(c.Context(), session.SessionID)
		c.must(err)
		if len(pieces) != 1 || pieces[0].ChunkIndex != 2 || pieces[0].Offset != 8 || pieces[0].StorageURI != "file:///pieces/2" {
			c.Fatalf("pieces = %+v", pieces)
		}
		_, err = c.store.GetUploadSessionForUser(c.Context(), session.SessionID, newSomeone().userID, owner.orgID)
		c.refuses(err, ErrNotFound)
	}},

	{"a piece that is sent again counts once", func(c contract) {
		session := c.newUpload(newSomeone(), domain.CreateUploadSessionInput{TotalBytes: 12})
		c.putUploadFile(session, "file-a", 5, "active")
		c.putUploadFile(session, "file-b", 7, "active")
		for _, step := range []struct {
			status   string
			verified int64
		}{{"received", 0}, {"received", 0}, {"verified", 5}, {"verified", 5}} {
			_, err := c.store.UpsertUploadChunk(c.Context(), uploadPiece(session, "file-a", 5, "sha-a", step.status))
			c.must(err)
			c.uploaded(session, 5, step.verified, 0, false)
		}
		for range 2 {
			c.putUploadFile(session, "file-a", 5, "completed")
			c.uploaded(session, 5, 5, 5, false)
		}
		c.putUploadFile(session, "file-b", 7, "completed")
		c.uploaded(session, 5, 5, 12, true)

		pieces, err := c.store.ListUploadSessionChunks(c.Context(), session.SessionID)
		c.must(err)
		if len(pieces) != 1 || pieces[0].FileToken != "file-a" || pieces[0].SHA256 != "sha-a" {
			c.Fatalf("pieces = %+v", pieces)
		}
	}},

	{"a new file or piece that arrives twice at the same moment counts once", func(c contract) {
		session := c.newUpload(newSomeone(), domain.CreateUploadSessionInput{})
		for round := range int64(25) {
			file := domain.UpsertUploadSessionFileInput{
				SessionID: session.SessionID, FileToken: fmt.Sprintf("file-%d", round), OriginalName: "cells.bin", SizeBytes: 5, Status: "completed",
			}
			sendFile := func() error { _, err := c.store.UpsertUploadSessionFile(c.Context(), file); return err }
			sendPiece := func() error {
				_, err := c.store.UpsertUploadChunk(c.Context(), uploadPiece(session, file.FileToken, 5, "sha", "verified"))
				return err
			}
			c.atOnce(sendFile, sendFile)
			c.atOnce(sendPiece, sendPiece)
			sent := 5 * (round + 1)
			c.uploaded(session, sent, sent, sent, true)
		}
	}},

	{"an upload is complete when all of its files are, empty ones too", func(c contract) {
		for _, size := range []int64{0, 5} {
			session := c.newUpload(newSomeone(), domain.CreateUploadSessionInput{TotalBytes: 5})
			c.uploaded(session, 0, 0, 0, false)
			c.putUploadFile(session, "file-a", 5, "completed")
			c.putUploadFile(session, "file-b", size, "active")
			c.uploaded(session, 0, 0, 5, false)
			c.putUploadFile(session, "file-b", size, "completed")
			c.uploaded(session, 0, 0, 5+size, true)
		}
	}},

	{"a folder is abandoned when its upload is over and it is no resource", func(c contract) {
		now := domain.Now()
		folder := func(status string, updatedAt time.Time) string {
			session, id := c.newUpload(newSomeone(), domain.CreateUploadSessionInput{}), domain.NewID("file")
			for _, name := range []string{".zgroup", "0/0"} {
				_, err := c.store.UpsertUploadSessionFile(c.Context(), domain.UpsertUploadSessionFileInput{
					SessionID: session.SessionID, FileToken: name, OriginalName: name, Status: "completed", ResourceID: id,
				})
				c.must(err)
			}
			_, err := c.store.UpdateUploadSession(c.Context(), domain.UpdateUploadSessionInput{
				SessionID: session.SessionID, OwnerUserID: session.OwnerUserID, OwnerOrgID: session.OwnerOrgID, Status: status, UpdatedAt: updatedAt,
			})
			c.must(err)
			return id
		}
		lately, longAgo := now.Add(-time.Minute), now.Add(-2*time.Hour)
		canceled, left := folder("canceled", lately), folder("completed", longAgo)
		folder("canceled", longAgo) // nobody asks for this one
		resource := c.newFile(newSomeone(), domain.UpsertResourceInput{ResourceID: folder("completed", longAgo)})
		deleted := c.newFile(newSomeone(), domain.UpsertResourceInput{ResourceID: folder("canceled", longAgo)})
		c.deleteFile(deleted, now)
		asked := []string{folder("completed", lately), folder("active", longAgo), resource.ResourceID, deleted.ResourceID, "file_unknown", canceled, left}

		abandoned, err := c.store.AbandonedFolders(c.Context(), asked, time.Hour)
		c.must(err)
		c.listsByID(slices.Sorted(slices.Values(abandoned)), []string{canceled, left})
	}},

	{"what is finished stays finished", func(c contract) {
		for _, end := range []string{"completed", "canceled"} {
			session := c.newUpload(newSomeone(), domain.CreateUploadSessionInput{TotalBytes: 5})
			c.putUploadFile(session, "file-a", 5, "completed")
			_, err := c.store.UpsertUploadSessionFile(c.Context(), domain.UpsertUploadSessionFileInput{
				SessionID: session.SessionID, FileToken: "file-a", OriginalName: "file-a.bin", SizeBytes: 5, Status: "uploading",
			})
			c.refuses(err, errUploadFileCompleted)
			c.uploaded(session, 0, 0, 5, true)

			change := func(status string) error {
				_, err := c.store.UpdateUploadSession(c.Context(), domain.UpdateUploadSessionInput{
					SessionID: session.SessionID, OwnerUserID: session.OwnerUserID, OwnerOrgID: session.OwnerOrgID, Status: status,
				})
				return err
			}
			c.must(change("paused"))
			c.must(change(end))
			for _, status := range []string{"active", "completed", "canceled"} {
				c.refuses(change(status), errUploadOver)
			}
			stored, err := c.store.GetUploadSessionForUser(c.Context(), session.SessionID, session.OwnerUserID, session.OwnerOrgID)
			c.must(err)
			if stored.Status != end {
				c.Fatalf("status = %q, want %q", stored.Status, end)
			}
		}
	}},

	{"the files of an upload say what became of them", func(c contract) {
		owner := newSomeone()
		session := c.newUpload(owner, domain.CreateUploadSessionInput{})
		kept := c.newFile(owner, domain.UpsertResourceInput{StorageURI: "file:///uploads/kept", StoragePath: "kept"})
		deleted := c.newFile(owner, domain.UpsertResourceInput{StorageURI: "file:///uploads/deleted", StoragePath: "deleted"})
		c.deleteFile(deleted, domain.Now())
		for token, resourceID := range map[string]string{"a": kept.ResourceID, "b": deleted.ResourceID, "c": "file_unknown", "d": ""} {
			_, err := c.store.UpsertUploadSessionFile(c.Context(), domain.UpsertUploadSessionFileInput{
				SessionID: session.SessionID, FileToken: token, OriginalName: token, SizeBytes: 5, ResourceID: resourceID,
			})
			c.must(err)
		}
		files, err := c.store.ListUploadedFiles(c.Context(), session.SessionID)
		c.must(err)
		var got [][5]string
		for _, file := range files {
			got = append(got, [5]string{file.FileToken, file.ResourceID, file.ResourceStatus, file.StorageURI, file.StoragePath})
		}
		want := [][5]string{
			{"a", kept.ResourceID, "active", "file:///uploads/kept", "kept"},
			{"b", deleted.ResourceID, "deleted", "file:///uploads/deleted", "deleted"},
			{"c", "file_unknown"}, {"d"},
		}
		if !slices.Equal(got, want) || files[0].SizeBytes != 5 {
			c.Fatalf("files = %v, want %v", got, want)
		}
	}},

	{"a verified piece is never replaced by other bytes", func(c contract) {
		session := c.newUpload(newSomeone(), domain.CreateUploadSessionInput{TotalBytes: 6})
		c.putUploadFile(session, "file-a", 6, "active")
		// A checksum in capitals is the same checksum.
		for _, sha256 := range []string{"abcdef", "ABCDEF"} {
			_, err := c.store.UpsertUploadChunk(c.Context(), uploadPiece(session, "file-a", 6, sha256, "verified"))
			c.must(err)
		}
		_, err := c.store.UpsertUploadChunk(c.Context(), uploadPiece(session, "file-a", 6, "different", "verified"))
		c.refuses(err, errVerifiedChunk)
		pieces, err := c.store.ListUploadChunks(c.Context(), session.SessionID, "file-a")
		c.must(err)
		if len(pieces) != 1 || pieces[0].SHA256 != "ABCDEF" {
			c.Fatalf("pieces = %+v", pieces)
		}
		c.uploaded(session, 6, 6, 0, false)
	}},

	{"a piece needs its file", func(c contract) {
		session := c.newUpload(newSomeone(), domain.CreateUploadSessionInput{TotalBytes: 6})
		_, err := c.store.UpsertUploadChunk(c.Context(), uploadPiece(session, "unknown", 6, "abcdef", "verified"))
		c.refuses(err, ErrNotFound)
		c.uploaded(session, 0, 0, 0, false)
	}},

	{"a file of an upload keeps the time it was added", func(c contract) {
		session := c.newUpload(newSomeone(), domain.CreateUploadSessionInput{TotalBytes: 5})
		added := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
		for _, at := range []time.Time{added, added.Add(time.Hour)} {
			file, err := c.store.UpsertUploadSessionFile(c.Context(), domain.UpsertUploadSessionFileInput{
				SessionID: session.SessionID, FileToken: "file-a", OriginalName: "a.bin", SizeBytes: 5, Status: "active", CreatedAt: at, UpdatedAt: at,
			})
			c.must(err)
			if !file.CreatedAt.Equal(added) || !file.UpdatedAt.Equal(at) {
				c.Fatalf("file = %+v", file)
			}
		}
	}},

	{"a request key opens one upload for its user and organization", func(c contract) {
		owner := newSomeone()
		elsewhere := someone{userID: owner.userID, orgID: domain.NewID("org")}
		session := c.newUpload(owner, domain.CreateUploadSessionInput{IdempotencyKey: "same-key"})
		_, err := c.store.CreateUploadSession(c.Context(), domain.CreateUploadSessionInput{
			OwnerUserID: owner.userID, OwnerOrgID: owner.orgID, IdempotencyKey: "same-key",
		})
		c.refuses(err, ErrConflict)

		found, err := c.store.GetUploadSessionByIdempotencyKeyForUser(c.Context(), "same-key", owner.userID, owner.orgID)
		c.must(err)
		if found.SessionID != session.SessionID {
			c.Fatalf("session of the key = %+v", found)
		}
		_, err = c.store.GetUploadSessionByIdempotencyKeyForUser(c.Context(), "same-key", elsewhere.userID, elsewhere.orgID)
		c.refuses(err, ErrNotFound)
		c.newUpload(elsewhere, domain.CreateUploadSessionInput{IdempotencyKey: "same-key"})

		c.must(c.store.ClearUploadSessionIdempotencyKey(c.Context(), session.SessionID))
		c.newUpload(owner, domain.CreateUploadSessionInput{IdempotencyKey: "same-key"})
	}},

	{"the state of an upload is replaced as a whole, what has arrived stays", func(c contract) {
		owner := newSomeone()
		session := c.newUpload(owner, domain.CreateUploadSessionInput{
			Status: "failed", Error: "disk full", CompletedAt: domain.Now(), Metadata: domain.JSONMap{"attempt": "first"},
		})
		c.putUploadFile(session, "file-a", 5, "completed")
		_, err := c.store.UpsertUploadChunk(c.Context(), uploadPiece(session, "file-a", 5, "sha-a", "verified"))
		c.must(err)
		updated, err := c.store.UpdateUploadSession(c.Context(), domain.UpdateUploadSessionInput{
			SessionID: session.SessionID, OwnerUserID: owner.userID, OwnerOrgID: owner.orgID, Status: "active",
		})
		c.must(err)
		if updated.Status != "active" || updated.Error != "" || !updated.CompletedAt.IsZero() || len(updated.Metadata) != 0 ||
			updated.BytesReceived != 5 || updated.BytesVerified != 5 || updated.BytesCommitted != 5 {
			c.Fatalf("session = %+v", updated)
		}
		stranger := newSomeone()
		_, err = c.store.UpdateUploadSession(c.Context(), domain.UpdateUploadSessionInput{
			SessionID: session.SessionID, OwnerUserID: stranger.userID, OwnerOrgID: stranger.orgID, Status: "canceled",
		})
		c.refuses(err, ErrNotFound)
	}},

	{"an upload that does not exist has no totals and no events", func(c contract) {
		unknown := domain.NewID("upload_session")
		_, err := c.store.GetUploadSessionTotals(c.Context(), unknown)
		c.refuses(err, ErrNotFound)
		_, err = c.store.AppendUploadSessionEvent(c.Context(), domain.AppendUploadSessionEventInput{SessionID: unknown, EventType: "upload_session.paused"})
		c.refuses(err, ErrNotFound)
		events, err := c.store.ListUploadSessionEvents(c.Context(), unknown, 10)
		c.must(err)
		c.lists(idsOf(events, uploadEventID))
	}},

	{"events of an upload are listed from the newest, by id at the same moment", func(c contract) {
		owner := newSomeone()
		session := c.newUpload(owner, domain.CreateUploadSessionInput{})
		at := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
		record := func(at time.Time) string {
			event, err := c.store.AppendUploadSessionEvent(c.Context(), domain.AppendUploadSessionEventInput{
				SessionID: session.SessionID, ActorUserID: owner.userID, ActorOrgID: owner.orgID, EventType: "upload_session.paused",
				TS: at, Metadata: domain.JSONMap{"status": "paused"},
			})
			c.must(err)
			if event.ActorUserID != owner.userID || event.ActorOrgID != owner.orgID || event.Metadata["status"] != "paused" {
				c.Fatalf("event = %+v", event)
			}
			return event.EventID
		}
		ids := make([]string, 0, resourcePageSize)
		for range cap(ids) {
			ids = append(ids, record(at))
		}
		newest := record(at.Add(time.Second))
		listed, err := c.store.ListUploadSessionEvents(c.Context(), session.SessionID, resourcePageSize+1)
		c.must(err)
		c.lists(idsOf(listed[:1], uploadEventID), newest)
		c.listsByID(idsOf(listed[1:], uploadEventID), ids)
		page, err := c.store.ListUploadSessionEvents(c.Context(), session.SessionID, 0)
		c.must(err)
		if len(page) != resourcePageSize {
			c.Fatalf("without a limit, listed %d events, want %d", len(page), resourcePageSize)
		}
	}},
}
