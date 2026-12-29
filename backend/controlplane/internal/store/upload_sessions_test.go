package store

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

func TestMemoryStoreUploadSessionsByIDCoverEveryOwner(t *testing.T) {
	t.Parallel()
	checkUploadSessionsByID(t, NewMemoryStore())
}

func TestPostgresStoreUploadSessionsByIDCoverEveryOwner(t *testing.T) {
	checkUploadSessionsByID(t, appendEventTestStore(t))
}

func checkUploadSessionsByID(t *testing.T, sessions interface {
	CreateUploadSession(context.Context, domain.CreateUploadSessionInput) (domain.UploadSessionRecord, error)
	UploadSessionsByID(context.Context, []string) (map[string]domain.UploadSessionRecord, error)
}) {
	t.Helper()
	ctx := context.Background()
	want := map[string]domain.CreateUploadSessionInput{}
	asked := []string{domain.NewID("unknown_session")}
	for _, status := range []string{"active", "canceled", "completed", "paused"} {
		sessionID := domain.NewID("session")
		want[sessionID] = domain.CreateUploadSessionInput{
			SessionID: sessionID, OwnerUserID: "owner_of_" + sessionID, OwnerOrgID: "org_of_" + sessionID, Status: status,
			Metadata: domain.JSONMap{"bundles": map[string]any{"a.zarr": map[string]any{"id": "bundle_of_" + sessionID}}},
		}
		if _, err := sessions.CreateUploadSession(ctx, want[sessionID]); err != nil {
			t.Fatalf("CreateUploadSession %s: %v", status, err)
		}
		asked = append(asked, sessionID)
	}
	if _, err := sessions.CreateUploadSession(ctx, domain.CreateUploadSessionInput{
		SessionID: domain.NewID("session"), OwnerUserID: "somebody", Status: "active",
	}); err != nil {
		t.Fatalf("CreateUploadSession that nobody asks for: %v", err)
	}

	got, err := sessions.UploadSessionsByID(ctx, asked)
	if err != nil || len(got) != len(want) {
		t.Fatalf("UploadSessionsByID = %+v err=%v, want %d sessions", got, err, len(want))
	}
	for sessionID, session := range got {
		if created := want[sessionID]; session.SessionID != sessionID || session.OwnerUserID != created.OwnerUserID ||
			session.OwnerOrgID != created.OwnerOrgID || session.Status != created.Status || session.Metadata["bundles"] == nil {
			t.Errorf("session %s = %+v, want %+v", sessionID, session, created)
		}
	}
}

func TestMemoryStoreCreatesAnUploadSessionWithItsFiles(t *testing.T) {
	t.Parallel()
	checkUploadSessionComesWithItsFiles(t, NewMemoryStore())
}

func TestPostgresStoreCreatesAnUploadSessionWithItsFilesOrNotAtAll(t *testing.T) {
	sessions := appendEventTestStore(t)
	checkUploadSessionComesWithItsFiles(t, sessions)

	ctx := context.Background()
	key := domain.NewID("key")
	if _, _, err := sessions.CreateUploadSessionWithFiles(ctx, domain.CreateUploadSessionInput{OwnerUserID: "u", IdempotencyKey: key},
		[]domain.UpsertUploadSessionFileInput{
			{FileToken: "0", OriginalName: "0", Status: "pending"},
			{FileToken: "1", OriginalName: "a name that PostgreSQL refuses\x00", Status: "pending"},
		}); err == nil {
		t.Fatal("a file that cannot be written was accepted")
	}
	if session, err := sessions.GetUploadSessionByIdempotencyKeyForUser(ctx, key, "u", ""); !errors.Is(err, ErrNotFound) {
		t.Fatalf("session without its files = %+v err=%v, want none", session, err)
	}
}

func checkUploadSessionComesWithItsFiles(t *testing.T, sessions interface {
	CreateUploadSessionWithFiles(context.Context, domain.CreateUploadSessionInput, []domain.UpsertUploadSessionFileInput) (domain.UploadSessionRecord, []domain.UploadSessionFileRecord, error)
	ListUploadSessionFiles(context.Context, string) ([]domain.UploadSessionFileRecord, error)
}) {
	t.Helper()
	ctx := context.Background()
	session, files, err := sessions.CreateUploadSessionWithFiles(ctx, domain.CreateUploadSessionInput{OwnerUserID: "u", TotalBytes: 5},
		[]domain.UpsertUploadSessionFileInput{
			{FileToken: "1", OriginalName: "b", SizeBytes: 3, Status: "pending"},
			{FileToken: "0", OriginalName: "a", SizeBytes: 2, Status: "pending"},
		})
	if err != nil || len(files) != 2 || files[0].FileToken != "1" || files[0].SessionID != session.SessionID {
		t.Fatalf("created session %q with %+v err=%v, want its two files as they were given", session.SessionID, files, err)
	}
	listed, err := sessions.ListUploadSessionFiles(ctx, session.SessionID)
	if err != nil || len(listed) != 2 || listed[0].OriginalName != "a" || listed[1].OriginalName != "b" {
		t.Fatalf("listed files = %+v err=%v, want both", listed, err)
	}
}

func TestMemoryStoreKeepsACompletedUploadFile(t *testing.T) {
	t.Parallel()
	checkCompletedUploadFileStays(t, NewMemoryStore())
}

func TestPostgresStoreKeepsACompletedUploadFile(t *testing.T) {
	checkCompletedUploadFileStays(t, appendEventTestStore(t))
}

func checkCompletedUploadFileStays(t *testing.T, sessions interface {
	CreateUploadSession(context.Context, domain.CreateUploadSessionInput) (domain.UploadSessionRecord, error)
	UpsertUploadSessionFile(context.Context, domain.UpsertUploadSessionFileInput) (domain.UploadSessionFileRecord, error)
	ListUploadSessionFiles(context.Context, string) ([]domain.UploadSessionFileRecord, error)
	UploadSessionsByID(context.Context, []string) (map[string]domain.UploadSessionRecord, error)
}) {
	t.Helper()
	ctx := context.Background()
	sessionID := domain.NewID("session")
	if _, err := sessions.CreateUploadSession(ctx, domain.CreateUploadSessionInput{SessionID: sessionID, OwnerUserID: "u", TotalBytes: 5}); err != nil {
		t.Fatal(err)
	}
	file := domain.UpsertUploadSessionFileInput{SessionID: sessionID, FileToken: "scan", OriginalName: "scan.tif", SizeBytes: 5}
	upsert := func(status string, resourceID string) error {
		file.Status, file.ResourceID = status, resourceID
		_, err := sessions.UpsertUploadSessionFile(ctx, file)
		return err
	}
	for _, step := range []struct{ status, resourceID string }{{"pending", ""}, {"uploading", ""}, {"completed", "file_1"}, {"completed", "file_2"}} {
		if err := upsert(step.status, step.resourceID); err != nil {
			t.Fatalf("%s: %v", step.status, err)
		}
	}

	if err := upsert("uploading", ""); !errors.Is(err, ErrConflict) {
		t.Fatalf("taking back the completed file: %v, want ErrConflict", err)
	}
	files, err := sessions.ListUploadSessionFiles(ctx, sessionID)
	if err != nil || len(files) != 1 || files[0].Status != "completed" || files[0].ResourceID != "file_2" {
		t.Fatalf("files = %+v err=%v, want the completed one", files, err)
	}
	stored, err := sessions.UploadSessionsByID(ctx, []string{sessionID})
	if err != nil || stored[sessionID].BytesCommitted != 5 {
		t.Fatalf("session = %+v err=%v, want 5 committed bytes", stored[sessionID], err)
	}
}

func TestMemoryStoreChangesOnlyTheUploadStatusThatTheCallerHasSeen(t *testing.T) {
	t.Parallel()
	checkUploadStatusIsChangedOnlyAsSeen(t, NewMemoryStore())
}

func TestPostgresStoreChangesOnlyTheUploadStatusThatTheCallerHasSeen(t *testing.T) {
	checkUploadStatusIsChangedOnlyAsSeen(t, appendEventTestStore(t))
}

func checkUploadStatusIsChangedOnlyAsSeen(t *testing.T, sessions interface {
	CreateUploadSession(context.Context, domain.CreateUploadSessionInput) (domain.UploadSessionRecord, error)
	UpdateUploadSession(context.Context, domain.UpdateUploadSessionInput) (domain.UploadSessionRecord, error)
	UpsertUploadSessionFile(context.Context, domain.UpsertUploadSessionFileInput) (domain.UploadSessionFileRecord, error)
	UploadSessionsByID(context.Context, []string) (map[string]domain.UploadSessionRecord, error)
}) {
	t.Helper()
	ctx := context.Background()
	sessionID := domain.NewID("session")
	if _, err := sessions.CreateUploadSession(ctx, domain.CreateUploadSessionInput{SessionID: sessionID, OwnerUserID: "u", TotalBytes: 5}); err != nil {
		t.Fatal(err)
	}
	if _, err := sessions.UpsertUploadSessionFile(ctx, domain.UpsertUploadSessionFileInput{
		SessionID: sessionID, FileToken: "scan", OriginalName: "scan.tif", SizeBytes: 5, Status: "completed",
	}); err != nil {
		t.Fatal(err)
	}
	change := func(id string, from string, to string) error {
		_, err := sessions.UpdateUploadSession(ctx, domain.UpdateUploadSessionInput{SessionID: id, OwnerUserID: "u", FromStatus: from, Status: to})
		return err
	}
	if err := change(sessionID, "active", "completed"); err != nil {
		t.Fatalf("active to completed: %v", err)
	}
	if err := change(sessionID, "active", "paused"); !errors.Is(err, ErrConflict) {
		t.Fatalf("pausing what was active: %v, want ErrConflict", err)
	}
	if err := change(domain.NewID("unknown_session"), "active", "paused"); !errors.Is(err, ErrNotFound) {
		t.Fatalf("pausing a session that does not exist: %v, want ErrNotFound", err)
	}
	stored, err := sessions.UploadSessionsByID(ctx, []string{sessionID})
	if err != nil || stored[sessionID].Status != "completed" || stored[sessionID].BytesCommitted != 5 {
		t.Fatalf("session = %+v err=%v, want it completed with its 5 bytes", stored[sessionID], err)
	}
}

func TestMemoryStoreSaysThatAllIsThereOnlyWithTheLastFile(t *testing.T) {
	t.Parallel()
	checkAllCompleteWithTheLastFile(t, NewMemoryStore())
}

func TestPostgresStoreSaysThatAllIsThereOnlyWithTheLastFile(t *testing.T) {
	checkAllCompleteWithTheLastFile(t, appendEventTestStore(t))
}

// An empty file adds no bytes, so all of them can be there before it is.
func checkAllCompleteWithTheLastFile(t *testing.T, sessions interface {
	CreateUploadSession(context.Context, domain.CreateUploadSessionInput) (domain.UploadSessionRecord, error)
	UpsertUploadSessionFile(context.Context, domain.UpsertUploadSessionFileInput) (domain.UploadSessionFileRecord, error)
	GetUploadSessionTotals(context.Context, string) (domain.UploadSessionTotals, error)
}) {
	t.Helper()
	ctx := context.Background()
	sessionID := domain.NewID("session")
	if _, err := sessions.CreateUploadSession(ctx, domain.CreateUploadSessionInput{SessionID: sessionID, OwnerUserID: "u", TotalBytes: 5}); err != nil {
		t.Fatal(err)
	}
	for _, step := range []struct {
		token, status string
		size          int64
		allComplete   bool
	}{
		{token: "scan", status: "pending", size: 5},
		{token: "empty", status: "pending"},
		{token: "scan", status: "completed", size: 5},
		{token: "empty", status: "completed", allComplete: true},
	} {
		if _, err := sessions.UpsertUploadSessionFile(ctx, domain.UpsertUploadSessionFileInput{
			SessionID: sessionID, FileToken: step.token, OriginalName: step.token, SizeBytes: step.size, Status: step.status,
		}); err != nil {
			t.Fatalf("%s %s: %v", step.token, step.status, err)
		}
		if totals, err := sessions.GetUploadSessionTotals(ctx, sessionID); err != nil || totals.AllComplete != step.allComplete {
			t.Fatalf("after %s is %s: %+v err=%v, want AllComplete %t", step.token, step.status, totals, err, step.allComplete)
		}
	}
}

// A plate goes up as one session with as many files as the page allows. They are written and read as one list.
// Every piece asks for the totals, so these must not go through all files as long as bytes are missing.
func TestPostgresStoreHoldsTheFilesOfAWholePlate(t *testing.T) {
	const count = 50_000
	sessions := appendEventTestStore(t)
	ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
	defer cancel()
	files := make([]domain.UpsertUploadSessionFileInput, count)
	for i := range files {
		files[i] = domain.UpsertUploadSessionFileInput{
			FileToken: fmt.Sprintf("%05d", i), OriginalName: fmt.Sprint(i % 100),
			RelativePath: fmt.Sprintf("plate.ome.zarr/%d/%d", i/100, i%100), Status: "completed",
		}
	}
	// The first one has all bytes, and is as late as the last one, which is empty.
	first, last := &files[0], &files[count-1]
	first.SizeBytes, first.Status, last.Status = 1, "uploading", "uploading"
	session, written, err := sessions.CreateUploadSessionWithFiles(ctx, domain.CreateUploadSessionInput{OwnerUserID: "u", TotalBytes: 1}, files)
	if err != nil || len(written) != count {
		t.Fatalf("CreateUploadSessionWithFiles = %d files, %v", len(written), err)
	}
	defer func() {
		_, err := sessions.pool.Exec(context.Background(), `DELETE FROM control_upload_sessions WHERE session_id = $1`, session.SessionID)
		if err != nil {
			t.Errorf("removing the plate: %v", err)
		}
	}()
	if read, err := sessions.ListUploadSessionFiles(ctx, session.SessionID); err != nil || len(read) != count {
		t.Fatalf("ListUploadSessionFiles = %d files, %v", len(read), err)
	}

	isComplete := func() bool {
		totals, err := sessions.GetUploadSessionTotals(ctx, session.SessionID)
		if err != nil {
			t.Fatal(err)
		}
		return totals.AllComplete
	}
	began := time.Now()
	for range 1000 {
		if isComplete() {
			t.Fatal("complete before a byte has arrived")
		}
	}
	if took := time.Since(began); took > 10*time.Second {
		t.Errorf("1000 pieces waited %v for the totals", took)
	}
	complete := func(file domain.UpsertUploadSessionFileInput) {
		file.SessionID, file.Status = session.SessionID, "completed"
		if _, err := sessions.UpsertUploadSessionFile(ctx, file); err != nil {
			t.Fatal(err)
		}
	}
	complete(*first)
	if isComplete() {
		t.Error("complete without the last file")
	}
	complete(*last)
	if !isComplete() {
		t.Error("not complete with all files")
	}
}

func TestMemoryStoreFindsTheNewestResourceWithTheSameContent(t *testing.T) {
	t.Parallel()
	checkNewestResourceWithTheSameContent(t, NewMemoryStore())
}

func TestPostgresStoreFindsTheNewestResourceWithTheSameContent(t *testing.T) {
	checkNewestResourceWithTheSameContent(t, appendEventTestStore(t))
}

func checkNewestResourceWithTheSameContent(t *testing.T, resources interface {
	UpsertResource(context.Context, domain.UpsertResourceInput) (domain.ResourceRecord, error)
	FindActiveResourceByShaForUser(context.Context, string, string, string, int64) (domain.ResourceRecord, error)
}) {
	t.Helper()
	ctx := context.Background()
	owner := domain.NewID("owner")
	newest := domain.NewID("file")
	// The memory store goes through its resources in a random order.
	ages := []int{3, 1, 0, 2, 4}
	for _, age := range slices.Concat(ages, ages) {
		resourceID := newest
		if age > 0 {
			resourceID = domain.NewID("file")
		}
		if _, err := resources.UpsertResource(ctx, domain.UpsertResourceInput{
			ResourceID: resourceID, OwnerUserID: owner, OriginalName: "scan.tif", SizeBytes: 5, SHA256: "content of " + owner, Status: "active",
			CreatedAt: time.Date(2026, 12, 1, 12, 0, 0, 0, time.UTC).Add(-time.Duration(age) * time.Hour),
		}); err != nil {
			t.Fatal(err)
		}
	}
	if found, err := resources.FindActiveResourceByShaForUser(ctx, owner, "", "content of "+owner, 5); err != nil || found.ResourceID != newest {
		t.Fatalf("found = %+v err=%v, want the newest resource %s", found, err, newest)
	}
}
