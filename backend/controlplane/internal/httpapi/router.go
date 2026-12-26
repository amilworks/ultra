package httpapi

import (
	"context"
	"net/http"
	"strings"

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
		usersAndWorkers.Get("/runs/{run_id}/user-profile", deps.handleGetRunUserProfile)
		usersAndWorkers.Post("/runs/{run_id}/episodic-search", deps.handleEpisodicSearch)
		usersAndWorkers.Post("/runs/{run_id}/resource-search", deps.handleRunResourceSearch)
		usersAndWorkers.Post("/runs/{run_id}/resource-resolve", deps.handleRunResourceResolve)
		workers.Post("/runs/{run_id}/note-search", deps.handleModelNoteSearch)
		workers.Post("/runs/{run_id}/note-read", deps.handleModelNoteRead)
		workers.Post("/runs/{run_id}/note-append-proposals", deps.handleModelNoteAppendProposal)
		usersAndWorkers.Post("/runs/{run_id}/lease", deps.handleAcquireRunLease)
		usersAndWorkers.Patch("/runs/{run_id}/lease", deps.handleRenewRunLease)
		usersAndWorkers.Delete("/runs/{run_id}/lease", deps.handleReleaseRunLease)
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
		usersAndWorkers.Get("/training/models/{model_key}/resolve", deps.handleResolveTrainingServingWeights)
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
