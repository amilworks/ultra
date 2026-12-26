package httpapi

import (
	"bytes"
	"context"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/hex"
	"encoding/xml"
	"errors"
	"net/http"
	"net/url"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/resources"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

type bisqueImportRequest struct {
	Resources    []string `json:"resources"`
	ResourceURIs []string `json:"resource_uris"`
}

type bisqueImportResponse struct {
	FileCount int                  `json:"file_count"`
	Uploaded  []uploadedFileRecord `json:"uploaded"`
	Imports   []BisqueImportRecord `json:"imports"`
}

type bisqueUploadRequest struct {
	FileIDs     []string `json:"file_ids"`
	ArtifactIDs []string `json:"artifact_ids"`
}

type bisqueUploadResponse struct {
	Count   int                  `json:"count"`
	Uploads []BisqueUploadRecord `json:"uploads"`
}

type bisqueCreateDatasetRequest struct {
	Name         string   `json:"name"`
	ResourceURIs []string `json:"resource_uris"`
}

type bisquePushRequest struct {
	FileIDs       []string `json:"file_ids"`
	CollectionIDs []string `json:"collection_ids"`
	DatasetName   string   `json:"dataset_name"`
}

type bisquePushResponse struct {
	Count    int                   `json:"count"`
	Uploads  []BisqueUploadRecord  `json:"uploads"`
	Datasets []BisqueDatasetRecord `json:"datasets"`
}

type BisqueResource struct {
	ResourceURI     string            `json:"resource_uri"`
	Name            string            `json:"name,omitempty"`
	ResourceUniq    string            `json:"resource_uniq,omitempty"`
	ResourceType    string            `json:"resource_type,omitempty"`
	Tags            map[string]string `json:"tags,omitempty"`
	ClientViewURL   string            `json:"client_view_url,omitempty"`
	ImageServiceURL string            `json:"image_service_url,omitempty"`
	// MEX (module-execution) fields, populated only for resource_type == "mex".
	Status     string           `json:"status,omitempty"`
	ModuleName string           `json:"module_name,omitempty"`
	ModuleURI  string           `json:"module_uri,omitempty"`
	CreatedAt  string           `json:"created_at,omitempty"`
	StartedAt  string           `json:"started_at,omitempty"`
	Inputs     []BisqueMexParam `json:"inputs,omitempty"`
	Outputs    []BisqueMexParam `json:"outputs,omitempty"`
}

// BisqueMexParam is one input or output of a module run. Resource-typed params
// (image/file/table/dataset/resource/mex) carry the referenced resource URI and
// its viewable link; scalar params (number/string/boolean) carry Value only.
type BisqueMexParam struct {
	Name          string `json:"name"`
	Type          string `json:"type,omitempty"`
	Value         string `json:"value,omitempty"`
	ResourceURI   string `json:"resource_uri,omitempty"`
	ResourceUniq  string `json:"resource_uniq,omitempty"`
	ClientViewURL string `json:"client_view_url,omitempty"`
}

type BisqueImportRecord struct {
	InputURL        string             `json:"input_url"`
	Status          string             `json:"status"`
	ResourceURI     string             `json:"resource_uri"`
	ResourceUniq    string             `json:"resource_uniq,omitempty"`
	Uploaded        uploadedFileRecord `json:"uploaded"`
	ClientViewURL   string             `json:"client_view_url,omitempty"`
	ImageServiceURL string             `json:"image_service_url,omitempty"`
}

type BisqueUploadRecord struct {
	FileID        string `json:"file_id,omitempty"`
	ArtifactID    string `json:"artifact_id,omitempty"`
	ResourceURI   string `json:"resource_uri"`
	Name          string `json:"name,omitempty"`
	ResourceUniq  string `json:"resource_uniq,omitempty"`
	ClientViewURL string `json:"client_view_url,omitempty"`
}

type BisqueDatasetRecord struct {
	CollectionID  string `json:"collection_id,omitempty"`
	Name          string `json:"name"`
	ResourceURI   string `json:"resource_uri"`
	ResourceUniq  string `json:"resource_uniq,omitempty"`
	MemberCount   int    `json:"member_count"`
	ClientViewURL string `json:"client_view_url,omitempty"`
}

type bisqueModuleRunRequest struct {
	MexURI  string `json:"mex_uri"`
	MexUniq string `json:"mex_uniq"`
	Mex     string `json:"mex"`
}

func (deps ServerDeps) handleBisqueModuleRun(w http.ResponseWriter, r *http.Request) {
	if deps.Bisque == nil {
		writeBisqueNotConfigured(w)
		return
	}
	authority, authorized := deps.authorizeBisqueRequest(w, r)
	if !authorized {
		return
	}
	var req bisqueModuleRunRequest
	if !decodeJSON(w, r, &req) {
		return
	}
	mexRef := firstNonEmpty(strings.TrimSpace(req.MexURI), strings.TrimSpace(req.Mex), strings.TrimSpace(req.MexUniq))
	if mexRef == "" {
		writeError(w, http.StatusBadRequest, errors.New("mex_uri or mex_uniq is required"))
		return
	}
	run, err := deps.Bisque.GetModuleRun(r.Context(), mexRef, authority.Credentials)
	if err != nil {
		writeBisqueError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, run)
}

func (deps ServerDeps) handleImportBisqueResources(w http.ResponseWriter, r *http.Request) {
	if deps.Bisque == nil {
		writeBisqueNotConfigured(w)
		return
	}
	authority, authorized := deps.authorizeBisqueRequest(w, r)
	if !authorized {
		return
	}
	var req bisqueImportRequest
	if !decodeJSON(w, r, &req) {
		return
	}
	resources := append([]string{}, req.Resources...)
	resources = append(resources, req.ResourceURIs...)
	if len(resources) == 0 {
		writeError(w, http.StatusBadRequest, errors.New("at least one BisQue resource URI is required"))
		return
	}
	uploaded := make([]uploadedFileRecord, 0, len(resources))
	imports := make([]BisqueImportRecord, 0, len(resources))
	for _, resourceURI := range resources {
		imported, err := deps.Bisque.ImportResource(r.Context(), deps.resources, resourceURI, authority.Principal, authority.Credentials)
		if err != nil {
			writeBisqueError(w, err)
			return
		}
		uploaded = append(uploaded, imported.Uploaded)
		imports = append(imports, imported)
	}
	writeJSON(w, http.StatusOK, bisqueImportResponse{FileCount: len(uploaded), Uploaded: uploaded, Imports: imports})
}

func (deps ServerDeps) handleBisqueCreateDataset(w http.ResponseWriter, r *http.Request) {
	if deps.Bisque == nil {
		writeBisqueNotConfigured(w)
		return
	}
	authority, authorized := deps.authorizeBisqueRequest(w, r, domain.RemoteMutationIntentBisqueCreateDataset)
	if !authorized {
		return
	}
	var req bisqueCreateDatasetRequest
	if !decodeJSON(w, r, &req) {
		return
	}
	req.Name = strings.TrimSpace(req.Name)
	req.ResourceURIs = canonicalBisqueDatasetMembers(req.ResourceURIs)
	if req.Name == "" || len(req.ResourceURIs) == 0 {
		writeError(w, http.StatusBadRequest, errors.New("dataset name and at least one resource_uri are required"))
		return
	}
	for index, rawURI := range req.ResourceURIs {
		normalized, err := deps.Bisque.normalizeAllowedURL(rawURI)
		if err != nil {
			writeBisqueError(w, err)
			return
		}
		req.ResourceURIs[index] = normalized
	}
	req.ResourceURIs = canonicalBisqueDatasetMembers(req.ResourceURIs)
	if authority.Worker {
		uploadedURIs, err := deps.workerBisqueUploadedResourceURIs(r.Context(), authority.Run.RunID)
		if err != nil {
			writeStoreError(w, err)
			return
		}
		for _, resourceURI := range req.ResourceURIs {
			if !workerRunAllowsBisqueDatasetURI(authority.Run, resourceURI, uploadedURIs) {
				writeStoreError(w, store.ErrNotFound)
				return
			}
		}
	}
	receipt, cached, replayed, err := deps.beginWorkerBisqueMutation(
		r.Context(), authority, "bisque.create_dataset",
		bisqueDatasetMutationRequest{Name: req.Name, ResourceURIs: req.ResourceURIs},
	)
	if err != nil {
		writeStoreError(w, err)
		return
	}
	if replayed {
		writeJSON(w, http.StatusOK, cached)
		return
	}
	dataset, err := deps.Bisque.CreateDataset(r.Context(), req.Name, req.ResourceURIs, authority.Credentials)
	if err != nil {
		deps.markWorkerBisqueMutationAmbiguous(r.Context(), receipt, err)
		writeBisqueError(w, err)
		return
	}
	if err := deps.completeWorkerBisqueMutation(r.Context(), receipt, dataset); err != nil {
		deps.markWorkerBisqueMutationAmbiguous(r.Context(), receipt, err)
		writeError(w, http.StatusServiceUnavailable, errors.New("BisQue mutation completed upstream but its durable receipt could not be sealed"))
		return
	}
	writeJSON(w, http.StatusOK, dataset)
}

func bisqueUploadResourceURIs(uploads []BisqueUploadRecord) []string {
	uris := make([]string, 0, len(uploads))
	for _, upload := range uploads {
		if strings.TrimSpace(upload.ResourceURI) != "" {
			uris = append(uris, upload.ResourceURI)
		}
	}
	return uris
}

// bisqueRunBindingFromRequest snapshots a non-secret digest of the exact
// durable linked account selected when the authenticated user creates a run.
// The opaque session id remains transient job metadata; its digest prevents an
// old run from inheriting a newly linked account after unlink/relink.
func (deps ServerDeps) bisqueRunBindingFromRequest(r *http.Request, principal requestPrincipal) (string, domain.JSONMap, bool) {
	if deps.BisqueCredentials == nil {
		return "", nil, false
	}
	sessionID := deps.resolveBisqueSessionForRequest(r, principal)
	if sessionID == "" {
		return "", nil, false
	}
	ownerUserID, ownerOrgID, known, err := deps.BisqueCredentials.OwnerPrincipal(r.Context(), sessionID)
	if err != nil || !known || ownerUserID == "" || ownerOrgID == "" ||
		ownerUserID != strings.TrimSpace(principal.UserID) || ownerOrgID != strings.TrimSpace(principal.OrgID) {
		return "", nil, false
	}
	return sessionID, domain.JSONMap{
		"schema_version": "ultra.bisque_account_binding.v1",
		"authority":      "control_plane",
		"session_sha256": bisqueSessionDigest(sessionID),
		"root_url":       deps.bisqueRootURL(),
		"owner_user_id":  ownerUserID,
		"owner_org_id":   ownerOrgID,
	}, true
}

func bisqueSessionDigest(sessionID string) string {
	digest := sha256.Sum256([]byte(strings.TrimSpace(sessionID)))
	return hex.EncodeToString(digest[:])
}

func bisqueAccountBindingForRun(run domain.RunRecord) (domain.JSONMap, bool) {
	binding, ok := jsonObject(run.Metadata[domain.BisqueAccountBindingMetadataKey])
	if !ok {
		return nil, false
	}
	schema, _ := safeMetadataString(binding["schema_version"], 128)
	authority, _ := safeMetadataString(binding["authority"], 128)
	sessionSHA, _ := safeMetadataString(binding["session_sha256"], 128)
	ownerUserID, _ := safeMetadataString(binding["owner_user_id"], 512)
	ownerOrgID, _ := safeMetadataString(binding["owner_org_id"], 512)
	rootURL, _ := safeMetadataString(binding["root_url"], 4096)
	if schema != "ultra.bisque_account_binding.v1" || authority != "control_plane" ||
		!bisqueSHA256Pattern.MatchString(sessionSHA) || ownerUserID == "" ||
		ownerOrgID == "" || rootURL == "" || ownerUserID != strings.TrimSpace(run.UserID) ||
		ownerOrgID != trustedRunOrgID(run) {
		return nil, false
	}
	return domain.JSONMap{
		"schema_version": schema,
		"authority":      authority,
		"session_sha256": sessionSHA,
		"root_url":       rootURL,
		"owner_user_id":  ownerUserID,
		"owner_org_id":   ownerOrgID,
	}, true
}

func bisqueSessionMatchesRunBinding(run domain.RunRecord, sessionID string, expectedRoot string) bool {
	binding, ok := bisqueAccountBindingForRun(run)
	if !ok || strings.TrimSpace(sessionID) == "" {
		return false
	}
	sessionSHA, _ := safeMetadataString(binding["session_sha256"], 128)
	rootURL, _ := safeMetadataString(binding["root_url"], 4096)
	return subtle.ConstantTimeCompare([]byte(sessionSHA), []byte(bisqueSessionDigest(sessionID))) == 1 &&
		strings.TrimRight(rootURL, "/") == strings.TrimRight(strings.TrimSpace(expectedRoot), "/")
}

// resolveBisqueSessionForRequest returns the BisQue session id to attach to a
// run for this user: the cookie session when present, otherwise the user's
// durably-linked account session looked up by identity. The durable fallback is
// what lets a linked user run BisQue tools after their session cookie has
// expired or from a different browser — the reported "tools not registered" bug.
func (deps ServerDeps) resolveBisqueSessionForRequest(r *http.Request, principal requestPrincipal) string {
	if deps.BisqueCredentials == nil {
		return ""
	}
	if sessionID := bisqueSessionIDFromRequest(r); sessionID != "" {
		if _, ok, err := deps.BisqueCredentials.GetWithContext(r.Context(), sessionID); ok && err == nil {
			return sessionID
		}
	}
	if strings.TrimSpace(principal.UserID) == "" {
		return ""
	}
	if sessionID, _, ok := deps.BisqueCredentials.ResolveLinkedSessionForUser(r.Context(), principal.UserID, principal.OrgID); ok {
		return sessionID
	}
	return ""
}

func (deps ServerDeps) directBisqueCredentialsFromRequest(ctx context.Context, r *http.Request, principal requestPrincipal) BisqueCredentials {
	if deps.BisqueCredentials == nil {
		return BisqueCredentials{}
	}
	if credentials, ok, _ := deps.BisqueCredentials.GetWithContext(ctx, bisqueSessionIDFromRequest(r)); ok {
		return credentials
	}
	// Durable direct-user fallback survives an expired browser cookie. Worker
	// fallback is intentionally implemented only in authorizeBisqueRequest,
	// where it must match the immutable run binding digest.
	if strings.TrimSpace(principal.UserID) != "" {
		if _, credentials, ok := deps.BisqueCredentials.ResolveLinkedSessionForUser(ctx, principal.UserID, principal.OrgID); ok {
			return credentials
		}
	}
	return BisqueCredentials{}
}

func (deps ServerDeps) bisqueRootURL() string {
	if deps.Bisque == nil {
		return ""
	}
	return deps.Bisque.rootURL
}

// ImportResource copies one file from BisQue into the files of a person.
func (service *BisqueService) ImportResource(ctx context.Context, files *resources.Service, rawURI string, principal requestPrincipal, credentials BisqueCredentials) (BisqueImportRecord, error) {
	inputURL, err := service.normalizeAllowedURL(rawURI)
	if err != nil {
		return BisqueImportRecord{}, err
	}
	resource, err := service.fetchResource(ctx, inputURL, credentials)
	if err != nil {
		return BisqueImportRecord{}, err
	}
	if resource.ResourceURI == "" {
		resource.ResourceURI = inputURL
	}
	blobURL, err := service.blobURL(resource)
	if err != nil {
		return BisqueImportRecord{}, err
	}
	content, contentType, err := service.openWithClient(ctx, service.client, http.MethodGet, blobURL, nil, "", credentials)
	if err != nil {
		return BisqueImportRecord{}, err
	}
	defer content.Close()
	resource = service.withLinks([]BisqueResource{resource})[0]
	imported := BisqueImportRecord{
		InputURL:        inputURL,
		Status:          "imported",
		ResourceURI:     resource.ResourceURI,
		ResourceUniq:    resource.ResourceUniq,
		ClientViewURL:   resource.ClientViewURL,
		ImageServiceURL: resource.ImageServiceURL,
	}
	stored, err := files.Ingest(ctx, resources.Upload{
		Owner:       resources.Owner(principal),
		Name:        firstNonEmpty(resource.Name, pathBaseFromURL(inputURL), "bisque-resource"),
		ContentType: contentType,
		SourceType:  "bisque_import",
		SourceURI:   strings.TrimSpace(resource.ResourceURI),
		Event:       "resource.imported",
		EventData: domain.JSONMap{
			"input_url":                imported.InputURL,
			"import_status":            imported.Status,
			"bisque_resource_uri":      imported.ResourceURI,
			"bisque_resource_uniq":     imported.ResourceUniq,
			"bisque_client_view_url":   imported.ClientViewURL,
			"bisque_image_service_url": imported.ImageServiceURL,
		},
	}, content)
	if err != nil {
		return BisqueImportRecord{}, err
	}
	imported.Uploaded = uploadedFileRecordFromCatalog(stored)
	return imported, nil
}

func (service *BisqueService) CreateDataset(ctx context.Context, name string, memberURIs []string, credentials BisqueCredentials) (BisqueDatasetRecord, error) {
	if service == nil {
		return BisqueDatasetRecord{}, bisqueClientError("BisQue integration is not configured")
	}
	name = strings.TrimSpace(name)
	if name == "" {
		return BisqueDatasetRecord{}, bisqueClientError("BisQue dataset name is required")
	}
	members := make([]bisqueDatasetMemberXML, 0, len(memberURIs))
	seen := map[string]bool{}
	for _, rawURI := range memberURIs {
		memberURI, err := service.normalizeAllowedURL(rawURI)
		if err != nil {
			return BisqueDatasetRecord{}, err
		}
		if seen[memberURI] {
			continue
		}
		seen[memberURI] = true
		members = append(members, bisqueDatasetMemberXML{
			Index: len(members),
			Type:  "object",
			URI:   memberURI,
		})
	}
	if len(members) == 0 {
		return BisqueDatasetRecord{}, bisqueClientError("BisQue dataset requires at least one member resource")
	}
	payload, err := xml.Marshal(bisqueDatasetXML{Name: name, Members: members})
	if err != nil {
		return BisqueDatasetRecord{}, err
	}
	answer, err := service.fetch(ctx, http.MethodPost, service.endpoint("/data_service/dataset"), bytes.NewReader(payload), "text/xml", credentials)
	if err != nil {
		return BisqueDatasetRecord{}, err
	}
	resources := service.withLinks(parseBisqueResources(answer))
	if len(resources) == 0 {
		return BisqueDatasetRecord{}, bisqueFailed("dataset response did not include a resource", errors.New("/data_service/dataset"))
	}
	created := resources[0]
	datasetName := created.Name
	if strings.TrimSpace(datasetName) == "" {
		datasetName = name
	}
	return BisqueDatasetRecord{
		Name:          datasetName,
		ResourceURI:   created.ResourceURI,
		ResourceUniq:  created.ResourceUniq,
		MemberCount:   len(members),
		ClientViewURL: created.ClientViewURL,
	}, nil
}

// GetModuleRun fetches a single module-execution (MEX) at view=deep so its
// nested inputs and outputs — the resulting segmentation masks, tables, files —
// are resolved. mexRef may be a full resource URI or a bare resource_uniq.
func (service *BisqueService) GetModuleRun(ctx context.Context, mexRef string, credentials BisqueCredentials) (BisqueResource, error) {
	if service == nil {
		return BisqueResource{}, bisqueClientError("BisQue integration is not configured")
	}
	mexRef = strings.TrimSpace(mexRef)
	if mexRef == "" {
		return BisqueResource{}, bisqueClientError("a BisQue module run URI or resource_uniq is required")
	}
	if !strings.Contains(mexRef, "/") {
		// Bare resource_uniq such as 00-ZDLCqkxPUFZssqEtLovR9C.
		mexRef = service.endpoint("/data_service/" + url.PathEscape(mexRef))
	}
	deepURL, err := service.deepViewURL(mexRef)
	if err != nil {
		return BisqueResource{}, err
	}
	answer, err := service.fetch(ctx, http.MethodGet, deepURL, nil, "", credentials)
	if err != nil {
		return BisqueResource{}, err
	}
	resources := service.withLinks(parseBisqueResources(answer))
	mex := bisqueFirstMexResource(resources)
	if mex == nil {
		return BisqueResource{}, bisqueClientError("the requested BisQue resource is not a module run (mex)")
	}
	return *mex, nil
}

func (service *BisqueService) credentialsForRequest(credentials BisqueCredentials) (string, string) {
	username := strings.TrimSpace(credentials.Username)
	if username != "" || credentials.Password != "" {
		return username, credentials.Password
	}
	return service.username, service.password
}
