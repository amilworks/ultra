package httpapi

import (
	"net/http"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/go-chi/chi/v5"
)

type adminUserListResponse struct {
	Count int                `json:"count"`
	Users []adminUserSummary `json:"users"`
}

type adminOrganizationListResponse struct {
	Count         int                        `json:"count"`
	Organizations []adminOrganizationSummary `json:"organizations"`
}

type adminOrganizationSummary struct {
	OrgID        string         `json:"org_id"`
	Name         string         `json:"name,omitempty"`
	Status       string         `json:"status,omitempty"`
	CreatedAt    string         `json:"created_at,omitempty"`
	UpdatedAt    string         `json:"updated_at,omitempty"`
	Metadata     domain.JSONMap `json:"metadata"`
	Uploads      int            `json:"uploads"`
	StorageBytes int64          `json:"storage_bytes"`
}

type adminCreateOrganizationRequest struct {
	OrgID    string         `json:"org_id"`
	Name     string         `json:"name"`
	Status   string         `json:"status"`
	Metadata domain.JSONMap `json:"metadata"`
}

type adminCreateUserRequest struct {
	UserID      string         `json:"user_id"`
	Email       string         `json:"email"`
	DisplayName string         `json:"display_name"`
	Role        string         `json:"role"`
	Status      string         `json:"status"`
	OrgID       string         `json:"org_id"`
	Metadata    domain.JSONMap `json:"metadata"`
}

type adminUpdateUserStatusRequest struct {
	Status string `json:"status"`
}

func (deps ServerDeps) handleAdminUsers(w http.ResponseWriter, r *http.Request) {
	if !deps.ready(w) {
		return
	}
	data, err := deps.loadAdminSnapshot(r.Context())
	if err != nil {
		writeStoreError(w, err)
		return
	}
	query := strings.ToLower(strings.TrimSpace(r.URL.Query().Get("q")))
	users := make([]adminUserSummary, 0, len(data.Users))
	for _, user := range data.Users {
		if query != "" && !adminUserMatchesQuery(user, query) {
			continue
		}
		users = append(users, user)
	}
	writeJSON(w, http.StatusOK, adminUserListResponse{Count: len(users), Users: take(users, clampLimit(parseLimit(r, 250), 1000))})
}

func (deps ServerDeps) handleAdminOrganizations(w http.ResponseWriter, r *http.Request) {
	if !deps.ready(w) {
		return
	}
	records, err := deps.Store.ListOrganizations(r.Context(), clampLimit(parseLimit(r, 250), 1000), r.URL.Query().Get("q"))
	if err != nil {
		writeStoreError(w, err)
		return
	}
	resources, err := deps.Store.AdminResourceStats(r.Context())
	if err != nil {
		writeStoreError(w, err)
		return
	}
	usageByOrg := map[string]domain.AdminResourceOwnerStats{}
	for _, usage := range resources.Orgs {
		usageByOrg[usage.Owner] = usage
	}
	summaries := make([]adminOrganizationSummary, 0, len(records))
	for _, record := range records {
		usage := usageByOrg[record.OrgID]
		summaries = append(summaries, adminOrganizationSummary{
			OrgID:        record.OrgID,
			Name:         record.Name,
			Status:       record.Status,
			CreatedAt:    record.CreatedAt.UTC().Format(time.RFC3339Nano),
			UpdatedAt:    record.UpdatedAt.UTC().Format(time.RFC3339Nano),
			Metadata:     record.Metadata,
			Uploads:      usage.Uploads,
			StorageBytes: usage.StorageBytes,
		})
	}
	writeJSON(w, http.StatusOK, adminOrganizationListResponse{Count: len(summaries), Organizations: summaries})
}

func (deps ServerDeps) handleAdminCreateOrganization(w http.ResponseWriter, r *http.Request) {
	if !deps.ready(w) {
		return
	}
	var req adminCreateOrganizationRequest
	if !decodeJSON(w, r, &req) {
		return
	}
	if strings.TrimSpace(req.Name) == "" && strings.TrimSpace(req.OrgID) == "" {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "name or org_id is required"})
		return
	}
	org, err := deps.Store.CreateOrganization(r.Context(), domain.CreateOrganizationInput{
		OrgID:    req.OrgID,
		Name:     req.Name,
		Status:   req.Status,
		Metadata: req.Metadata,
	})
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusCreated, org)
}

func (deps ServerDeps) handleAdminCreateUser(w http.ResponseWriter, r *http.Request) {
	if !deps.ready(w) {
		return
	}
	var req adminCreateUserRequest
	if !decodeJSON(w, r, &req) {
		return
	}
	if strings.TrimSpace(req.Email) == "" && strings.TrimSpace(req.UserID) == "" {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "email or user_id is required"})
		return
	}
	user, err := deps.Store.CreateUser(r.Context(), domain.CreateUserInput{
		UserID:      req.UserID,
		Email:       req.Email,
		DisplayName: req.DisplayName,
		Role:        req.Role,
		Status:      req.Status,
		OrgID:       req.OrgID,
		Metadata:    req.Metadata,
	})
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusCreated, user)
}

func (deps ServerDeps) handleAdminUpdateUserStatus(w http.ResponseWriter, r *http.Request) {
	if !deps.ready(w) {
		return
	}
	userID := strings.TrimSpace(chi.URLParam(r, "user_id"))
	if userID == "" {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "user_id is required"})
		return
	}
	var req adminUpdateUserStatusRequest
	if !decodeJSON(w, r, &req) {
		return
	}
	status := normalizeAccountStatus(req.Status)
	switch status {
	case "active", "pending", "disabled", "rejected":
	default:
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "status must be active, pending, disabled, or rejected"})
		return
	}
	user, err := deps.Store.UpdateUserStatus(r.Context(), userID, status)
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, user)
}

func (deps ServerDeps) handleAdminDeleteUser(w http.ResponseWriter, r *http.Request) {
	if !deps.ready(w) {
		return
	}
	userID := strings.TrimSpace(chi.URLParam(r, "user_id"))
	if userID == "" {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "user_id is required"})
		return
	}
	user, err := deps.Store.UpdateUserStatus(r.Context(), userID, "disabled")
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, user)
}

func adminUserMatchesQuery(user adminUserSummary, query string) bool {
	return strings.Contains(strings.ToLower(user.UserID), query) ||
		strings.Contains(strings.ToLower(user.Email), query) ||
		strings.Contains(strings.ToLower(user.DisplayName), query) ||
		strings.Contains(strings.ToLower(user.Role), query) ||
		strings.Contains(strings.ToLower(user.Status), query) ||
		strings.Contains(strings.ToLower(user.OrgID), query)
}
