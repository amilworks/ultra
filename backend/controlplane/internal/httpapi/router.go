package httpapi

import (
	"context"
	"net/http"
	"net/url"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/resources"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/go-chi/chi/v5"
	"golang.org/x/sync/singleflight"
)

// NewRouter builds the server. A route says who may call it by the group it is added to;
// the ones on public answer everybody. TestEveryRouteSaysWhoMayCallIt lists them all.
func NewRouter(deps ServerDeps) http.Handler {
	deps.WorkerToken = strings.TrimSpace(deps.WorkerToken) // a blank one is none
	if deps.BisqueCredentials == nil {
		deps.BisqueCredentials = NewBisqueCredentialStore()
	}
	deps.resources, _ = NewResources(deps) // the server does not start when this fails
	if deps.adminSnapshots == nil {
		deps.adminSnapshots = &singleflight.Group{}
	}
	if deps.imageCache == nil {
		deps.imageCache = newImageResponseCacheFromEnv()
	}
	if deps.pyramidInfoCache == nil {
		deps.pyramidInfoCache = newImageResponseCache(8 << 20)
	}
	if deps.ModelPrices == nil {
		deps.ModelPrices = loadModelPricesFromEnv()
	}
	if deps.sliceCache == nil {
		deps.sliceCache = newSliceResponseCacheFromEnv()
	}
	if deps.captioner == nil {
		deps.captioner = newImageCaptionerFromEnv(deps.ArtifactRoot)
	}
	if !deps.noteModelFeatures.initialized {
		deps.noteModelFeatures = newNoteModelFeatureConfigFromEnv()
	}
	if deps.Store != nil && !deps.WorkOS.Enabled() {
		_ = deps.ensureLocalBootstrapAccounts(context.Background())
	}
	r := chi.NewRouter()
	// Outermost middleware: a handler panic becomes a clean 500 for that one request
	// (structured-logged), never a dropped connection or a stderr stack-trace dump.
	r.Use(recoverPanics)
	// Make a duplicate WriteHeader a no-op instead of a superfluous-header log +
	// possible response corruption (an error path reached after the response was
	// already started). Inside recoverPanics so the recovery fallback is guarded too.
	r.Use(guardResponseWriter)
	r.Get("/v1/health", handleHealth) // what the deploy script and monitors outside ask for
	r.Route("/v2", func(r chi.Router) {
		public := r
		users := r.With(decodePathParameters, deps.allow(user))
		usersAndWorkers := r.With(decodePathParameters, deps.allow(user|worker))
		workers := r.With(decodePathParameters, deps.allow(worker))
		admins := r.With(decodePathParameters, deps.allow(admin))
		adminsAndWorkers := r.With(decodePathParameters, deps.allow(admin|worker))

		public.Get("/health", handleHealth)
		public.Get("/config/public", handlePublicConfig(deps))
		public.Get("/auth/session", handleAuthSession(deps))
		public.Post("/auth/request-account", deps.handleAccountRequest)
		public.Post("/auth/login", handleAuthLogin(deps))
		public.Post("/auth/logout", handleAuthLogout(deps))
		public.Get("/auth/workos/callback", deps.handleWorkOSCallback)

		users.Get("/me", deps.handleGetCurrentUser)
		users.Patch("/me", deps.handleUpdateCurrentUser)
		users.Get("/me/token-usage", deps.handleGetTokenUsage)

		users.Get("/threads", deps.handleListThreads)
		users.Post("/threads", deps.handleCreateThread)
		users.Get("/threads/{thread_id}", deps.handleGetThread)
		users.Put("/threads/{thread_id}", deps.handleUpsertThread)
		users.Delete("/threads/{thread_id}", deps.handleDeleteThread)
		users.Get("/threads/{thread_id}/messages", deps.handleListThreadMessages)
		users.Post("/threads/{thread_id}/runs", deps.handleCreateRun)

		usersAndWorkers.Post("/uploads", deps.handleUploadFiles)
		users.Post("/upload-sessions", deps.handleCreateUploadSession)
		users.Get("/upload-sessions/{session_id}", deps.handleGetUploadSession)
		users.Put("/upload-sessions/{session_id}/files/{file_token}/chunks/{chunk_index}", deps.handleUploadSessionChunk)
		users.Post("/upload-sessions/{session_id}/files/{file_token}/complete", deps.handleCompleteUploadSessionFile)
		users.Post("/upload-sessions/{session_id}/finalize-bundle", deps.handleFinalizeUploadBundle)
		users.Post("/upload-sessions/{session_id}/pause", deps.handlePauseUploadSession)
		users.Post("/upload-sessions/{session_id}/resume", deps.handleResumeUploadSession)
		users.Post("/upload-sessions/{session_id}/cancel", deps.handleCancelUploadSession)
		users.Get("/uploads/{file_id}/viewer", deps.handleGetUploadViewerService)
		users.Get("/uploads/{file_id}/preview", deps.handleServeUpload)
		users.Get("/uploads/{file_id}/display", deps.handleServeUpload)
		users.Get("/uploads/{file_id}/slice", deps.handleServeUploadSliceService)
		users.Get("/uploads/{file_id}/scalar-volume", deps.handleGetUploadScalarVolumeService)
		users.Get("/uploads/{file_id}/cifti/carpet", deps.handleGetUploadCiftiCarpet)
		users.Get("/uploads/{file_id}/cifti/connectivity", deps.handleGetUploadCiftiConnectivity)
		users.Get("/uploads/{file_id}/scene3d/manifest", deps.handleGetUploadScene3dManifest)
		users.Get("/uploads/{file_id}/scene3d/chunk/{index}", deps.handleGetUploadScene3dChunk)
		users.Get("/uploads/{file_id}/scene3d/image/{index}", deps.handleGetUploadScene3dCameraImage)
		users.Get("/uploads/{file_id}/scene3d/lod/{artifact}", deps.handleGetUploadScene3dLodArtifact)
		users.Get("/uploads/{file_id}/tiles/{axis}/{level}/{tile_x}/{tile_y}", deps.handleServeUploadTiles)
		users.Get("/uploads/{file_id}/atlas", deps.handleServeUploadAtlas)
		users.Get("/uploads/{file_id}/histogram", deps.handleGetUploadHistogramService)
		users.Post("/uploads/{file_id}/video-exports", deps.handleCreateUploadVideoExport)
		users.Get("/uploads/{file_id}/video-exports/{render_id}", deps.handleGetUploadVideoExport)
		users.Get("/uploads/{file_id}/video-exports/{render_id}/download", deps.handleDownloadUploadVideoExport)
		// The frames of a video come from the same handler as the picture in the viewer, so that
		// the two cannot differ.
		workers.Get("/internal/uploads/{file_id}/render-frame", deps.handleServeUploadSliceService)
		users.Get("/uploads/{file_id}/hdf5/dataset", deps.handleGetUploadHdf5Dataset)
		users.Get("/uploads/{file_id}/hdf5/preview/slice", deps.handleServeUploadHdf5Slice)
		users.Get("/uploads/{file_id}/hdf5/preview/atlas", deps.handleServeUploadHdf5Atlas)
		users.Get("/uploads/{file_id}/hdf5/preview/scalar-volume", deps.handleGetUploadHdf5ScalarVolume)
		users.Get("/uploads/{file_id}/hdf5/preview/histogram", deps.handleGetUploadHdf5Histogram)
		users.Get("/uploads/{file_id}/hdf5/preview/table", deps.handleGetUploadHdf5Table)
		users.Get("/uploads/{file_id}/hdf5/materials/dashboard", deps.handleGetUploadHdf5MaterialsDashboard)
		users.Post("/uploads/from-bisque", deps.handleImportBisqueResources)

		usersAndWorkers.Post("/bisque/search", deps.handleBisqueSearch)
		usersAndWorkers.Post("/bisque/dataset-members", deps.handleBisqueDatasetMembers)
		usersAndWorkers.Post("/bisque/image-annotations", deps.handleBisqueImageAnnotations)
		usersAndWorkers.Post("/bisque/dataset-annotations", deps.handleBisqueDatasetAnnotations)
		usersAndWorkers.Post("/bisque/module-run", deps.handleBisqueModuleRun)
		usersAndWorkers.Post("/bisque/download", deps.handleImportBisqueResources)
		usersAndWorkers.Post("/bisque/upload", deps.handleBisqueUpload)
		usersAndWorkers.Post("/bisque/datasets", deps.handleBisqueCreateDataset)
		users.Post("/bisque/push", deps.handleBisquePush)
		users.Post("/bisque/unlink", deps.handleBisqueUnlink)

		users.Get("/notes", deps.handleListNotes)
		users.Post("/notes", deps.handleCreateNote)
		users.Get("/notes/{note_id}", deps.handleGetNote)
		users.Patch("/notes/{note_id}", deps.handleUpdateNote)
		users.Delete("/notes/{note_id}", deps.handleDeleteNote)
		users.Post("/notes/{note_id}/append", deps.handleDirectNoteAppend)
		users.Get("/note-append-proposals/{proposal_id}", deps.handleGetNoteAppendProposal)
		users.Post("/note-append-proposals/{proposal_id}/commit", deps.handleCommitNoteAppendProposal)
		users.Post("/note-append-operations/{operation_id}/undo", deps.handleUndoNoteAppendOperation)
		users.Post("/note-direct-append-operations/{operation_id}/undo", deps.handleUndoDirectNoteAppend)

		users.Get("/resources", deps.handleListResources)
		users.Post("/resources/delete/bulk", deps.handleBulkDeleteResources)
		users.Post("/resources/restore/bulk", deps.handleBulkRestoreResources)
		users.Post("/resources/shares/bulk", deps.handleCreateResourceShareGrants)
		users.Get("/resources/{file_id}/download", deps.handleDownloadResource)
		users.Get("/resources/{file_id}/text-head", deps.handleResourceTextHead)
		users.Get("/resources/{file_id}/csv/rows", deps.handleResourceCsvRows)
		users.Get("/resources/{file_id}", deps.handleGetResource)
		users.Patch("/resources/{file_id}", deps.handlePatchResource)
		users.Delete("/resources/{file_id}", deps.handleDeleteResource)
		users.Post("/resources/{file_id}/restore", deps.handleRestoreResource)
		users.Get("/resources/{file_id}/thumbnail", deps.handleServeResourceThumbnail)
		users.Get("/resources/{file_id}/shares", deps.handleListResourceShareGrants)
		users.Post("/resources/{file_id}/shares", deps.handleCreateResourceShareGrant)
		users.Delete("/resources/{file_id}/shares/{grant_id}", deps.handleRevokeResourceShareGrant)
		users.Get("/share-targets", deps.handleListShareTargets)

		users.Post("/resource-collections", deps.handleCreateResourceCollection)
		users.Get("/resource-collections", deps.handleListResourceCollections)
		users.Patch("/resource-collections/{collection_id}", deps.handlePatchResourceCollection)
		users.Delete("/resource-collections/{collection_id}", deps.handleDeleteResourceCollection)
		users.Post("/resource-collections/{collection_id}/restore", deps.handleRestoreResourceCollection)
		users.Post("/resource-collections/{collection_id}/shares", deps.handleCreateResourceCollectionShareGrants)
		users.Get("/resource-collections/{collection_id}/shares", deps.handleListResourceCollectionShareGrants)
		users.Delete("/resource-collections/{collection_id}/shares/{grant_id}", deps.handleRevokeResourceCollectionShareGrant)
		users.Post("/resource-collections/{collection_id}/resources", deps.handleAddResourcesToCollection)
		users.Get("/resource-collections/{collection_id}/resources", deps.handleListResourceCollectionResources)
		users.Get("/resource-collections/{collection_id}/download", deps.handleDownloadResourceCollection)
		users.Delete("/resource-collections/{collection_id}/resources/{file_id}", deps.handleRemoveResourceFromCollection)

		usersAndWorkers.Get("/runs/{run_id}", deps.handleGetRun)
		workers.Get("/runs/{run_id}/job", deps.handleGetRunJob)
		workers.Get("/runs/{run_id}/user-profile", deps.handleGetRunUserProfile)
		workers.Post("/runs/{run_id}/episodic-search", deps.handleEpisodicSearch)
		workers.Post("/runs/{run_id}/resource-search", deps.handleRunResourceSearch)
		workers.Post("/runs/{run_id}/resource-resolve", deps.handleRunResourceResolve)
		workers.Post("/runs/{run_id}/note-search", deps.handleModelNoteSearch)
		workers.Post("/runs/{run_id}/note-read", deps.handleModelNoteRead)
		workers.Post("/runs/{run_id}/note-append-proposals", deps.handleModelNoteAppendProposal)
		workers.Post("/runs/{run_id}/lease", deps.handleAcquireRunLease)
		workers.Patch("/runs/{run_id}/lease", deps.handleRenewRunLease)
		workers.Delete("/runs/{run_id}/lease", deps.handleReleaseRunLease)
		users.Post("/runs/{run_id}/cancel", deps.handleCancelRun)
		users.Post("/runs/{run_id}/steer", deps.handleSteerRun)
		usersAndWorkers.Get("/runs/{run_id}/steer", deps.handleListRunSteerMessages)
		workers.Post("/runs/{run_id}/steer/barrier", deps.handleCloseRunSteerBarrier)
		workers.Delete("/runs/{run_id}/steer/barrier", deps.handleReopenRunSteerBarrier)
		workers.Post("/runs/{run_id}/steer/{steer_id}/ack", deps.handleAckRunSteerMessage)
		usersAndWorkers.Get("/runs/{run_id}/events", deps.handleListRunEvents)
		users.Get("/runs/{run_id}/artifacts", deps.handleListRunArtifacts)
		users.Get("/runs/{run_id}/artifacts/download", deps.handleDownloadRunArtifactByPath)
		users.Get("/runs/{run_id}/artifacts/caption", deps.handleRunArtifactCaption)

		users.Get("/artifacts/{artifact_id}", deps.handleGetArtifact)
		users.Get("/artifacts/{artifact_id}/download", deps.handleDownloadArtifact)

		workers.Post("/workers/heartbeat", deps.handleWorkerHeartbeat)

		admins.Get("/admin/overview", deps.handleAdminOverview)
		admins.Get("/admin/metrics", deps.handleAdminMetrics)
		admins.Post("/admin/resources/reconcile", deps.handleAdminReconcileResources)
		admins.Get("/admin/orgs", deps.handleAdminOrganizations)
		admins.Post("/admin/orgs", deps.handleAdminCreateOrganization)
		admins.Get("/admin/users", deps.handleAdminUsers)
		admins.Post("/admin/users", deps.handleAdminCreateUser)
		admins.Patch("/admin/users/{user_id}/status", deps.handleAdminUpdateUserStatus)
		admins.Delete("/admin/users/{user_id}", deps.handleAdminDeleteUser)
		admins.Get("/admin/runs", deps.handleAdminRuns)
		admins.Get("/admin/issues", deps.handleAdminIssues)
		admins.Post("/admin/runs/{run_id}/cancel", deps.handleAdminCancelRun)
		admins.Post("/admin/runs/{run_id}/requeue", deps.handleAdminRequeueRun)
		admins.Delete("/admin/conversations/{conversation_id}", deps.handleAdminDeleteConversation)

		users.Get("/training/models", deps.handleTrainingModels)
		users.Post("/training/models/{model_key}/review/suggest", deps.handleReviewSuggest)
		users.Get("/training/models/{model_key}/review/frames", deps.handleListTrainingReviewFrames)
		users.Post("/training/models/{model_key}/review/frames", deps.handleCreateTrainingReviewFrame)
		users.Patch("/training/models/{model_key}/review/frames/{frame_id}", deps.handleUpdateTrainingReviewFrame)
		users.Get("/training/models/{model_key}/review/frames/{frame_id}/image", deps.handleTrainingReviewImage)
		users.Get("/training/models/{model_key}/review/frames/{frame_id}/labels", deps.handleTrainingReviewLabels)
		users.Get("/training/models/{model_key}/status", deps.handleTrainingModelStatus)
		users.Post("/training/models/{model_key}/sync", deps.handleDispatchTrainingSync)
		users.Post("/training/models/{model_key}/gold-sets", deps.handleCreateTrainingGoldSetDraft)
		users.Post("/training/models/{model_key}/gold-sets/{gold_set_id}/freeze", deps.handleFreezeTrainingGoldSet)
		users.Post("/training/models/{model_key}/benchmark/run", deps.handleDispatchTrainingBenchmark)
		users.Post("/training/models/{model_key}/retrain-request", deps.handleDispatchTrainingRetrain)
		adminsAndWorkers.Post("/training/models/{model_key}/versions", deps.handleRegisterTrainingModelVersion)
		users.Post("/training/model-versions/{version_id}/reject", deps.handleRejectTrainingModelVersion) // an admin's while the version is on trial
		workers.Post("/training/jobs/{job_id}/lease", deps.handleAcquireTrainingJobLease)
		workers.Patch("/training/jobs/{job_id}/lease", deps.handleRenewTrainingJobLease)
		workers.Delete("/training/jobs/{job_id}/lease", deps.handleReleaseTrainingJobLease)
		workers.Post("/training/jobs/{job_id}/events", deps.handleAppendTrainingJobEventHTTP)
		workers.Patch("/training/jobs/{job_id}/status", deps.handleUpdateTrainingJobStatusHTTP)
		workers.Post("/training/jobs/{job_id}/benchmark-result", deps.handleTrainingBenchmarkResult)
		workers.Post("/training/jobs/{job_id}/gold-result", deps.handleTrainingGoldResult)
		workers.Post("/training/jobs/{job_id}/status-result", deps.handleTrainingStatusResult)
		users.Get("/training/models/{model_key}/retrain-requests", deps.handleTrainingRetrainRequests)
		workers.Get("/training/models/{model_key}/resolve", deps.handleResolveTrainingServingWeights)
		workers.Post("/training/models/{model_key}/canary-observations", deps.handleInsertTrainingCanaryObservation)
		users.Get("/training/models/{model_key}/canary-observations", deps.handleListTrainingCanaryObservations)
		users.Get("/training/jobs/{job_id}", deps.handleGetTrainingJobProgress)
		users.Get("/training/domains", deps.handleTrainingDomains)
		users.Get("/training/domains/{domain_id}/lineages", deps.handleTrainingLineages)
		users.Get("/training/lineages/{lineage_id}/versions", deps.handleTrainingVersions)
		admins.Post("/training/model-versions/{version_id}/promote", deps.handlePromoteTrainingModelVersionReal)
		admins.Post("/training/model-versions/{version_id}/rollback", deps.handleRollbackTrainingModelVersionReal)
	})
	return r
}

type ServerDeps struct {
	Version           string
	Runs              *runcontrol.Service
	Store             Store
	Bus               runEventSource
	ArtifactRoot      string
	UploadRoot        string
	ImageServiceURL   string
	NgffServiceURL    string
	DevAdminEnabled   bool
	Runtime           RuntimeSummary
	QueueDiagnostics  eventbus.QueueDiagnosticsProvider
	ImageJobs         eventbus.ImageJobPublisher
	TrainingJobs      eventbus.TrainingJobPublisher
	Bisque            *BisqueService
	BisqueCredentials *BisqueCredentialStore
	WorkOS            *WorkOSAuth
	// resources applies the rules for people's files. Set by NewRouter.
	resources *resources.Service
	// WorkerToken is what a worker shows on the routes that are for workers. Empty
	// opens those to users, for development without one.
	WorkerToken string
	// StreamsEnd is closed when the server stops. Open event streams then end, and
	// their clients connect again and go on from their cursor.
	StreamsEnd <-chan struct{}
	// PublicURL is the browser-facing origin of the app (scheme://host, no
	// trailing slash), used to make agent-facing links absolute. Empty keeps
	// them relative, which the SPA resolves against its own origin. Only an
	// EXPLICITLY configured origin belongs here — never one inferred from a
	// redirect URI — because a wrong absolute origin turns an in-app link into
	// a foreign one, while a relative link is correct on every host.
	PublicURL string
	// ModelPrices maps a (normalized) model id to its per-million-token price so
	// the admin metrics cost panel can turn the token ledger into currency. Set
	// by NewRouter from ULTRA_CONTROL_MODEL_PRICES; empty reports tokens only.
	ModelPrices map[string]ModelPrice
	// DatabaseDiagnostics reports read-only Postgres pool and pg_stat_statements
	// health for the admin overview. Nil is expected for the in-memory store.
	DatabaseDiagnostics DatabaseDiagnosticsProvider
	// adminSnapshots collapses concurrent admin snapshot computations into
	// one; set by NewRouter.
	adminSnapshots *singleflight.Group
	// imageCache serves repeatable image reads (tile/atlas/thumbnail) from a bounded
	// LRU so pan/zoom + 3D re-loads skip the engine. Set by NewRouter from
	// ULTRA_CONTROL_IMAGE_CACHE_BYTES; nil disables (plain streaming proxy).
	imageCache *imageResponseCache
	// pyramidInfoCache keeps source/derived viewer axes in a separate bounded
	// cache. Compatibility checks must not pollute the tile cache's budget or
	// observability counters, and the shared stat-stamped cache keys invalidate
	// metadata automatically when either artifact changes.
	pyramidInfoCache *imageResponseCache
	// sliceCache is a separate, smaller LRU for /slice responses so a z-scrub burst
	// of one-shot slices can't evict the viewer's tile/atlas working set.
	sliceCache *imageResponseCache
	// captioner lazily generates + disk-caches academic-style captions for run-output
	// figures via a grounded VLM. nil/disabled = a graceful no-op (no captions).
	captioner *imageCaptioner
	// noteModelFeatures are server-authoritative rollout gates for model Notes
	// and mandatory browser revision CAS.
	noteModelFeatures noteModelFeatureConfig
}

func handleHealth(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, http.StatusOK, map[string]string{
		"status": "ok",
		"ts":     time.Now().UTC().Format(time.RFC3339Nano),
	})
}

func publicBisqueNavLinks(rootURL string) (string, map[string]string) {
	rootURL = strings.TrimSpace(rootURL)
	if rootURL == "" {
		return "", nil
	}

	base := ""
	if parsed, err := url.Parse(rootURL); err == nil && parsed.Scheme != "" && parsed.Host != "" {
		path := strings.TrimRight(parsed.Path, "/")
		clientServiceIndex := strings.Index(strings.ToLower(path), "/client_service")
		switch {
		case clientServiceIndex >= 0:
			parsed.Path = path[:clientServiceIndex+len("/client_service")]
		case path == "" || path == "/":
			parsed.Path = "/client_service"
		default:
			parsed.Path = path + "/client_service"
		}
		parsed.RawQuery = ""
		parsed.Fragment = ""
		base = strings.TrimRight(parsed.String(), "/")
	} else {
		withoutQuery := strings.TrimRight(strings.Split(rootURL, "?")[0], "/")
		clientServiceIndex := strings.Index(strings.ToLower(withoutQuery), "/client_service")
		if clientServiceIndex >= 0 {
			base = withoutQuery[:clientServiceIndex+len("/client_service")]
		} else {
			base = withoutQuery + "/client_service"
		}
	}
	if base == "" {
		return "", nil
	}
	return strings.TrimRight(rootURL, "/"), map[string]string{
		"home":     base + "/",
		"datasets": base + "/browser?resource=/data_service/dataset",
		"images":   base + "/browser?resource=/data_service/image",
		"tables":   base + "/browser?resource=/data_service/table",
	}
}

func handlePublicConfig(deps ServerDeps) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		payload := map[string]any{
			"app_name":      "BisQue Ultra",
			"app_version":   deps.Version,
			"admin_enabled": deps.DevAdminEnabled,
			"features": map[string]bool{
				"v2_runs":               true,
				"model_notes_read":      deps.noteModelFeatures.readEnabled,
				"model_notes_proposals": deps.noteModelFeatures.proposalsAvailable(),
			},
		}
		if rootURL, links := publicBisqueNavLinks(deps.bisqueRootURL()); rootURL != "" && links != nil {
			payload["bisque_root"] = rootURL
			payload["bisque_browser_url"] = links["home"]
			payload["bisque_urls"] = links
		}
		writeJSON(w, http.StatusOK, payload)
	}
}

func (deps ServerDeps) handleNotConfigured(message string) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		_ = deps
		writeJSON(w, http.StatusNotImplemented, map[string]any{
			"error":   message,
			"status":  "not_configured",
			"service": "ultra-control-v2",
		})
	}
}

func (deps ServerDeps) ready(w http.ResponseWriter) bool {
	if deps.Runs == nil || deps.Store == nil {
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": "run control service is not configured"})
		return false
	}
	return true
}
