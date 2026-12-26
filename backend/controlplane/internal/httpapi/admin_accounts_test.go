package httpapi

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

func TestV2AdminCreateUserPersistsFirstClassAccount(t *testing.T) {
	t.Parallel()

	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := runcontrol.NewService(mem, bus)
	router := NewRouter(ServerDeps{Version: "test-version", Runs: service, Store: mem})

	body := `{"email":"grace@example.org","display_name":"Grace Hopper","role":"admin","org_id":"local-org"}`
	req := httptest.NewRequest(http.MethodPost, "/v2/admin/users", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusCreated {
		t.Fatalf("create user status = %d body=%s", rec.Code, rec.Body.String())
	}
	var created domain.UserAccount
	if err := json.Unmarshal(rec.Body.Bytes(), &created); err != nil {
		t.Fatalf("decode created user: %v body=%s", err, rec.Body.String())
	}
	if created.UserID == "" || created.Email != "grace@example.org" || created.DisplayName != "Grace Hopper" {
		t.Fatalf("created user = %+v, want persisted account fields", created)
	}

	listReq := httptest.NewRequest(http.MethodGet, "/v2/admin/users?q=grace", nil)
	listRec := httptest.NewRecorder()
	router.ServeHTTP(listRec, listReq)
	if listRec.Code != http.StatusOK {
		t.Fatalf("list users status = %d body=%s", listRec.Code, listRec.Body.String())
	}
	var payload adminUserListResponse
	if err := json.Unmarshal(listRec.Body.Bytes(), &payload); err != nil {
		t.Fatalf("decode list users: %v body=%s", err, listRec.Body.String())
	}
	if payload.Count != 1 {
		t.Fatalf("user count = %d, want 1 payload=%+v", payload.Count, payload)
	}
	got := payload.Users[0]
	if got.UserID != created.UserID || got.Email != "grace@example.org" || got.DisplayName != "Grace Hopper" || got.Role != "admin" || got.Status != "active" {
		t.Fatalf("listed user = %+v, want created account plus telemetry", got)
	}
}

func TestV2AdminUsersIncludeResourceCatalogAccounting(t *testing.T) {
	t.Parallel()

	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := runcontrol.NewService(mem, bus)
	router := NewRouter(ServerDeps{Version: "test-version", Runs: service, Store: mem})

	account, err := mem.CreateUser(ctx, domain.CreateUserInput{
		UserID:      "researcher-1",
		Email:       "researcher@example.org",
		DisplayName: "Researcher One",
		OrgID:       "local-org",
	})
	if err != nil {
		t.Fatalf("CreateUser: %v", err)
	}
	if _, err := mem.UpsertResource(ctx, domain.UpsertResourceInput{
		ResourceID:   "file_active_a",
		OriginalName: "a.png",
		ContentType:  "image/png",
		SizeBytes:    100,
		SourceType:   "upload",
		ResourceKind: "image",
		ProjectID:    "project-alpha",
		OwnerUserID:  account.UserID,
		OwnerOrgID:   "local-org",
		Status:       "active",
	}); err != nil {
		t.Fatalf("UpsertResource active a: %v", err)
	}
	if _, err := mem.UpsertResource(ctx, domain.UpsertResourceInput{
		ResourceID:   "file_active_b",
		OriginalName: "b.csv",
		ContentType:  "text/csv",
		SizeBytes:    23,
		SourceType:   "artifact",
		ResourceKind: "table",
		ProjectID:    "project-alpha",
		OwnerUserID:  account.UserID,
		OwnerOrgID:   "local-org",
		Status:       "active",
	}); err != nil {
		t.Fatalf("UpsertResource active b: %v", err)
	}
	if _, err := mem.UpsertResource(ctx, domain.UpsertResourceInput{
		ResourceID:   "file_deleted",
		OriginalName: "deleted.txt",
		SizeBytes:    999,
		SourceType:   "upload",
		ResourceKind: "file",
		OwnerUserID:  account.UserID,
		OwnerOrgID:   "local-org",
		Status:       "active",
	}); err != nil {
		t.Fatalf("UpsertResource deleted: %v", err)
	}
	softDelete(t, mem, "file_deleted", account.UserID, "local-org", time.Now())

	usersReq := httptest.NewRequest(http.MethodGet, "/v2/admin/users?q=researcher@example.org", nil)
	usersRec := httptest.NewRecorder()
	router.ServeHTTP(usersRec, usersReq)
	if usersRec.Code != http.StatusOK {
		t.Fatalf("list users status = %d body=%s", usersRec.Code, usersRec.Body.String())
	}
	var usersPayload adminUserListResponse
	if err := json.Unmarshal(usersRec.Body.Bytes(), &usersPayload); err != nil {
		t.Fatalf("decode users: %v", err)
	}
	if usersPayload.Count != 1 || usersPayload.Users[0].Uploads != 2 || usersPayload.Users[0].StorageBytes != 123 {
		t.Fatalf("users payload = %+v, want active catalog accounting", usersPayload)
	}

	overviewReq := httptest.NewRequest(http.MethodGet, "/v2/admin/overview", nil)
	overviewRec := httptest.NewRecorder()
	router.ServeHTTP(overviewRec, overviewReq)
	if overviewRec.Code != http.StatusOK {
		t.Fatalf("overview status = %d body=%s", overviewRec.Code, overviewRec.Body.String())
	}
	var overview adminOverviewResponse
	if err := json.Unmarshal(overviewRec.Body.Bytes(), &overview); err != nil {
		t.Fatalf("decode overview: %v", err)
	}
	if overview.KPIs.TotalUploads != 2 || overview.KPIs.SoftDeletedUploads != 1 || overview.KPIs.TotalStorageBytes != 123 {
		t.Fatalf("overview KPIs = %+v, want resource catalog accounting", overview.KPIs)
	}
	if len(overview.ResourceProjects) != 1 || overview.ResourceProjects[0].ID != "project-alpha" || overview.ResourceProjects[0].Uploads != 2 || overview.ResourceProjects[0].StorageBytes != 123 {
		t.Fatalf("overview resource projects = %+v, want project-alpha accounting", overview.ResourceProjects)
	}

	orgsReq := httptest.NewRequest(http.MethodGet, "/v2/admin/orgs?q=local", nil)
	orgsRec := httptest.NewRecorder()
	router.ServeHTTP(orgsRec, orgsReq)
	if orgsRec.Code != http.StatusOK {
		t.Fatalf("orgs status = %d body=%s", orgsRec.Code, orgsRec.Body.String())
	}
	var orgsPayload adminOrganizationListResponse
	if err := json.Unmarshal(orgsRec.Body.Bytes(), &orgsPayload); err != nil {
		t.Fatalf("decode orgs: %v", err)
	}
	if orgsPayload.Count != 1 || orgsPayload.Organizations[0].Uploads != 2 || orgsPayload.Organizations[0].StorageBytes != 123 {
		t.Fatalf("orgs payload = %+v, want org resource accounting", orgsPayload)
	}
}

func TestV2AdminCreateUserDuplicateEmailReturnsConflict(t *testing.T) {
	t.Parallel()

	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := runcontrol.NewService(mem, bus)
	router := NewRouter(ServerDeps{Version: "test-version", Runs: service, Store: mem})

	first := httptest.NewRequest(http.MethodPost, "/v2/admin/users", strings.NewReader(`{"email":"ada@example.org"}`))
	first.Header.Set("Content-Type", "application/json")
	firstRec := httptest.NewRecorder()
	router.ServeHTTP(firstRec, first)
	if firstRec.Code != http.StatusCreated {
		t.Fatalf("first create status = %d body=%s", firstRec.Code, firstRec.Body.String())
	}

	duplicate := httptest.NewRequest(http.MethodPost, "/v2/admin/users", strings.NewReader(`{"email":"ADA@example.org"}`))
	duplicate.Header.Set("Content-Type", "application/json")
	duplicateRec := httptest.NewRecorder()
	router.ServeHTTP(duplicateRec, duplicate)
	if duplicateRec.Code != http.StatusConflict {
		t.Fatalf("duplicate create status = %d body=%s", duplicateRec.Code, duplicateRec.Body.String())
	}
	if !strings.Contains(strings.ToLower(duplicateRec.Body.String()), "already exists") {
		t.Fatalf("duplicate response should explain conflict: %s", duplicateRec.Body.String())
	}
}

func TestV2AdminDeleteUserSoftDisablesAccount(t *testing.T) {
	t.Parallel()

	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := runcontrol.NewService(mem, bus)
	router := NewRouter(ServerDeps{Version: "test-version", Runs: service, Store: mem})

	create := httptest.NewRequest(http.MethodPost, "/v2/admin/users", strings.NewReader(`{"email":"remove-me@example.org","display_name":"Remove Me"}`))
	create.Header.Set("Content-Type", "application/json")
	createRec := httptest.NewRecorder()
	router.ServeHTTP(createRec, create)
	if createRec.Code != http.StatusCreated {
		t.Fatalf("create user status = %d body=%s", createRec.Code, createRec.Body.String())
	}
	var created domain.UserAccount
	if err := json.Unmarshal(createRec.Body.Bytes(), &created); err != nil {
		t.Fatalf("decode created user: %v", err)
	}

	req := httptest.NewRequest(http.MethodDelete, "/v2/admin/users/"+created.UserID, nil)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("delete user status = %d body=%s", rec.Code, rec.Body.String())
	}
	var disabled domain.UserAccount
	if err := json.Unmarshal(rec.Body.Bytes(), &disabled); err != nil {
		t.Fatalf("decode disabled user: %v body=%s", err, rec.Body.String())
	}
	if disabled.UserID != created.UserID || disabled.Status != "disabled" {
		t.Fatalf("disabled user = %+v, want same user with disabled status", disabled)
	}

	listReq := httptest.NewRequest(http.MethodGet, "/v2/admin/users?q=remove-me", nil)
	listRec := httptest.NewRecorder()
	router.ServeHTTP(listRec, listReq)
	if listRec.Code != http.StatusOK {
		t.Fatalf("list users status = %d body=%s", listRec.Code, listRec.Body.String())
	}
	var payload adminUserListResponse
	if err := json.Unmarshal(listRec.Body.Bytes(), &payload); err != nil {
		t.Fatalf("decode list users: %v body=%s", err, listRec.Body.String())
	}
	if payload.Count != 1 || payload.Users[0].Status != "disabled" {
		t.Fatalf("listed users = %+v, want disabled account retained", payload.Users)
	}
}

func TestV2AdminCreateOrganizationPersistsFirstClassOrg(t *testing.T) {
	t.Parallel()

	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := runcontrol.NewService(mem, bus)
	router := NewRouter(ServerDeps{Version: "test-version", Runs: service, Store: mem})

	body := `{"org_id":"allen-institute","name":"Allen Institute","status":"active","metadata":{"source":"admin_console"}}`
	req := httptest.NewRequest(http.MethodPost, "/v2/admin/orgs", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusCreated {
		t.Fatalf("create org status = %d body=%s", rec.Code, rec.Body.String())
	}
	var created domain.Organization
	if err := json.Unmarshal(rec.Body.Bytes(), &created); err != nil {
		t.Fatalf("decode created org: %v body=%s", err, rec.Body.String())
	}
	if created.OrgID != "allen-institute" || created.Name != "Allen Institute" || created.Status != "active" {
		t.Fatalf("created org = %+v, want persisted organization fields", created)
	}

	listReq := httptest.NewRequest(http.MethodGet, "/v2/admin/orgs?q=allen", nil)
	listRec := httptest.NewRecorder()
	router.ServeHTTP(listRec, listReq)
	if listRec.Code != http.StatusOK {
		t.Fatalf("list orgs status = %d body=%s", listRec.Code, listRec.Body.String())
	}
	var payload adminOrganizationListResponse
	if err := json.Unmarshal(listRec.Body.Bytes(), &payload); err != nil {
		t.Fatalf("decode list orgs: %v body=%s", err, listRec.Body.String())
	}
	if payload.Count != 1 || payload.Organizations[0].OrgID != created.OrgID {
		t.Fatalf("org list = %+v, want created organization", payload)
	}
}

func TestV2AdminCreateOrganizationDuplicateIDReturnsConflict(t *testing.T) {
	t.Parallel()

	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := runcontrol.NewService(mem, bus)
	router := NewRouter(ServerDeps{Version: "test-version", Runs: service, Store: mem})

	first := httptest.NewRequest(http.MethodPost, "/v2/admin/orgs", strings.NewReader(`{"org_id":"smithsonian","name":"Smithsonian"}`))
	first.Header.Set("Content-Type", "application/json")
	firstRec := httptest.NewRecorder()
	router.ServeHTTP(firstRec, first)
	if firstRec.Code != http.StatusCreated {
		t.Fatalf("first create status = %d body=%s", firstRec.Code, firstRec.Body.String())
	}

	duplicate := httptest.NewRequest(http.MethodPost, "/v2/admin/orgs", strings.NewReader(`{"org_id":"smithsonian","name":"Smithsonian duplicate"}`))
	duplicate.Header.Set("Content-Type", "application/json")
	duplicateRec := httptest.NewRecorder()
	router.ServeHTTP(duplicateRec, duplicate)
	if duplicateRec.Code != http.StatusConflict {
		t.Fatalf("duplicate create status = %d body=%s", duplicateRec.Code, duplicateRec.Body.String())
	}
}
