package httpapi

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/gateengine"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
	"github.com/go-chi/chi/v5"
)

func reviewJobEcho(j domain.TrainingJobRecord) any {
	if j.JobID == "" {
		return nil
	}
	return domain.JSONMap{"job_id": j.JobID, "model_key": j.ModelKey, "job_type": j.JobType, "status": j.Status, "error": j.Error}
}

func (deps ServerDeps) handleReviewSuggest(w http.ResponseWriter, r *http.Request) {
	s, p, ok := deps.reviewAccess(w, r)
	if !ok {
		return
	}
	model := chi.URLParam(r, "model_key")
	a, err := s.ReviewActivity(r.Context(), model, p.UserID)
	if err != nil {
		writeReviewError(w, err)
		return
	}
	if a.Score.Status == "queued" || a.Score.Status == "running" {
		trainingDispatchResponse(w, a.Score)
		return
	}
	params, err := deps.prepareTrainingReviewSnapshot(r, model, true)
	if err != nil {
		writeReviewError(w, err)
		return
	}
	if job, ok := deps.dispatchTrainingJob(w, r, model, "training.sync", params); ok {
		trainingDispatchResponse(w, job)
	}
}

func trainingComputeConfigured() bool {
	return os.Getenv("ULTRA_TRAINING_COMPUTE_CONFIGURED") == "true" || os.Getenv("ULTRA_TRAINING_GPU_SSH_HOST") != "" || os.Getenv("ULTRA_COMPUTE_SERVICE_URL") != ""
}

type goldSourceFileStamp struct {
	size    int64
	modTime time.Time
	ok      bool
}

func statGoldSourceFile(path string) goldSourceFileStamp {
	info, err := os.Stat(path)
	if err != nil {
		return goldSourceFileStamp{}
	}
	return goldSourceFileStamp{size: info.Size(), modTime: info.ModTime(), ok: true}
}

// goldSourceKey is everything a cached goldSourceConfigured answer depends on
// that can be checked cheaply. Survey images added or removed without touching
// the assignment file are picked up when the entry expires.
type goldSourceKey struct {
	dir, assignments, inventory, inventorySHA string
	assignmentsStamp, inventoryStamp          goldSourceFileStamp
}

const goldSourceCacheTTL = time.Minute

var goldSourceCache struct {
	sync.Mutex
	key       goldSourceKey
	checkedAt time.Time
	value     bool
}

// goldSourceConfigured runs on status reads, which the UI polls every few
// seconds. A full check stats every assigned survey frame and hashes the whole
// exclusion inventory, so the answer is memoized for a minute per
// configuration (environment values plus the two files' size and mtime).
func goldSourceConfigured() bool {
	key := goldSourceKey{
		dir:          os.Getenv("ULTRA_TRAINING_GOLD_FRAME_SOURCE_DIR"),
		assignments:  os.Getenv("ULTRA_TRAINING_SLICE_ASSIGNMENTS_URI"),
		inventory:    os.Getenv("ULTRA_TRAINING_EXCLUSION_INVENTORY_URI"),
		inventorySHA: os.Getenv("ULTRA_TRAINING_EXCLUSION_INVENTORY_SHA256"),
	}
	if key.dir == "" {
		return false
	}
	key.assignmentsStamp = statGoldSourceFile(key.assignments)
	key.inventoryStamp = statGoldSourceFile(key.inventory)
	goldSourceCache.Lock()
	defer goldSourceCache.Unlock()
	if goldSourceCache.key == key && time.Since(goldSourceCache.checkedAt) < goldSourceCacheTTL {
		return goldSourceCache.value
	}
	value := checkGoldSource(key)
	goldSourceCache.key, goldSourceCache.checkedAt, goldSourceCache.value = key, time.Now(), value
	return value
}

// The control plane and training worker share a read-only survey location.
// A prior-only directory, missing labels or mismatched exclusion list is not
// an independent evaluation set.
func checkGoldSource(key goldSourceKey) bool {
	dir := key.dir
	file, err := os.Open(key.assignments)
	if err != nil {
		return false
	}
	defer file.Close()
	var assignments map[string]string
	if json.NewDecoder(io.LimitReader(file, 8<<20)).Decode(&assignments) != nil {
		return false
	}
	prior, held := false, false
	for stem, split := range assignments {
		if !filepath.IsLocal(stem) || filepath.Base(stem) != stem {
			return false
		}
		switch split {
		case "prior_train":
			prior = true
		case "held_out_test":
			held = true
		default:
			return false
		}
		found := false
		for _, ext := range []string{".JPG", ".jpg", ".JPEG", ".jpeg"} {
			name := filepath.Join(dir, stem+ext)
			if image, e := os.Stat(name); e == nil && image.Mode().IsRegular() {
				if labels, e := os.Stat(name + ".xml"); e == nil && labels.Mode().IsRegular() {
					found = true
					break
				}
			}
		}
		if !found {
			return false
		}
	}
	if !prior || !held {
		return false
	}
	inv, e := os.Open(key.inventory)
	if e != nil {
		return false
	}
	defer inv.Close()
	h := sha256.New()
	if _, e = io.Copy(h, inv); e != nil {
		return false
	}
	return hex.EncodeToString(h.Sum(nil)) == key.inventorySHA
}

func reviewDelta(current, previous map[string][]string) (int64, int64, map[string]int64, domain.JSONMap) {
	var reviewed, objects int64
	added := map[string]int64{"prairie_dog": 0, "burrow": 0}
	totals := map[string]int64{"prairie_dog": 0, "burrow": 0}
	for sha, labels := range current {
		old, exists := previous[sha]
		if !exists || !slices.Equal(old, labels) {
			reviewed++
		}
		used := map[string]bool{}
		for _, k := range old {
			used[k] = true
		}
		for _, k := range labels {
			name, _, _ := strings.Cut(k, "/")
			totals[name]++
			if !used[k] {
				objects++
				added[name]++
			}
		}
	}
	return reviewed, objects, added, domain.JSONMap{"prairie_dog": totals["prairie_dog"], "burrow": totals["burrow"]}
}

func reviewInt(n any) int64 {
	var v int64
	data, _ := json.Marshal(n)
	_ = json.Unmarshal(data, &v)
	return v
}

// Re-evaluate both when showing readiness and immediately before dispatch.
// The global BisQue status never provides evidence for a private review pool.
func (deps ServerDeps) projectReviewStatus(r *http.Request, status *domain.TrainingModelStatusRecord) (domain.ReviewActivity, error) {
	var a domain.ReviewActivity
	s, ok := deps.Store.(trainingReviewStore)
	t, writeOK := deps.trainingWriteStore()
	if !ok || !writeOK || deps.workerRequestAuth(r) != workerAuthAbsent {
		return a, store.ErrNotFound
	}
	ctx := r.Context()
	owner := deps.principalFromRequest(r, "").UserID
	model := status.ModelKey
	frames, err := s.ListTrainingReviewFrames(ctx, model, owner, 1001, 0)
	if err != nil {
		return a, err
	}
	a, err = s.ReviewActivity(ctx, model, owner)
	if err != nil {
		return a, err
	}
	policy, err := t.GetTrainingGatePolicy(ctx, model)
	if err != nil {
		return a, err
	}
	completed := completedFrames(frames)
	manifest, manifestErr := reviewManifest(owner, completed, false)
	digest := reviewHash(manifest)
	status.DatasetName = "My reviews"
	status.DatasetID = ""
	status.LastSyncAt = nil
	status.LastRetrainAt = nil
	status.UnsupportedClassCounts = domain.JSONMap{}
	status.ReviewedImages = int64(len(completed))
	status.UnreviewedImages = int64(len(frames) - len(completed))
	previous := map[string][]string{}
	days := -1.0
	if a.Train.JobID != "" {
		status.LastRetrainAt = &a.Train.CompletedAt
		days = max(0, time.Since(a.Train.CompletedAt).Hours()/24)
		raw, _ := json.Marshal(a.Train.Metadata["review_inventory"])
		if err = json.Unmarshal(raw, &previous); err != nil || previous == nil {
			return a, errors.New("missing training label history")
		}
	}
	reviewed, objects, added, totals := reviewDelta(reviewInventory(completed), previous)
	status.ClassCounts = totals
	status.PerClassNewObjects = domain.JSONMap{"prairie_dog": added["prairie_dog"], "burrow": added["burrow"]}
	var passed *bool
	var goldHash any
	if gold, e := t.GetCurrentTrainingGoldSet(ctx, model); e == nil {
		goldHash = gold.ContentHash
		run, e := t.GetLatestTrainingBenchmarkRun(ctx, status.ActiveModelVersion, gold.ContentHash)
		if e != nil && !errors.Is(e, store.ErrNotFound) {
			return a, e
		}
		passes := e == nil && run.GuardrailsPassed && gold.Provenance["held_out_state"] != "pending_new_survey"
		passed = &passes
	} else if !errors.Is(e, store.ErrNotFound) {
		return a, e
	}
	minimum := map[string]int64{}
	for k, n := range policy.MinPerClassObjects {
		minimum[k] = reviewInt(n)
	}
	gate := gateengine.EvaluateGateA(gateengine.Policy{MinReviewed: policy.MinReviewed, MinNewObjects: policy.MinNewObjects, MinDays: policy.MinDays, MinPerClassObjects: minimum}, gateengine.GateACounts{
		ReviewedImagesSinceActive: reviewed, NewTotalObjects: objects, NewPerClassObjects: added, DaysSinceLastTrain: days, ActivePassesGold: passed,
	})
	if a.Sync.JobID != "" && a.Sync.Params["review_active_version"] != nil {
		status.LastSyncAt = &a.Sync.CompletedAt
	}
	receipt := a.Sync.OutputSummary
	var verified map[string]int64
	perClass, _ := json.Marshal(receipt["per_class"])
	synced := manifestErr == nil && receipt["review_pool_digest"] == digest &&
		a.Sync.Params["review_active_version"] == status.ActiveModelVersion &&
		a.Sync.Params["gold_content_hash"] == goldHash &&
		reviewInt(receipt["item_count"]) == status.ReviewedImages &&
		json.Unmarshal(perClass, &verified) == nil && verified != nil &&
		verified["prairie_dog"] == reviewInt(totals["prairie_dog"]) && verified["burrow"] == reviewInt(totals["burrow"]) &&
		reviewInt(receipt["total_objects"]) == reviewInt(totals["prairie_dog"])+reviewInt(totals["burrow"])
	groups := reviewInt(receipt["independent_groups"])
	if !synced {
		groups = 0
		gate.Reasons = append(gate.Reasons, "Check your completed reviews.")
	} else if groups < 2 {
		gate.Reasons = append(gate.Reasons, "Include labeled images from two independent flights.")
	}
	if manifestErr != nil {
		gate.Reasons = append(gate.Reasons, manifestErr.Error())
	}
	if !trainingComputeConfigured() {
		gate.Reasons = append(gate.Reasons, "Training needs a connected GPU worker.")
	}
	if a.Latest.Status == "queued" || a.Latest.Status == "running" {
		gate.Reasons = append(gate.Reasons, "Wait for the current job to finish.")
	}
	status.RetrainGate = len(gate.Reasons) == 0
	status.RetrainGateReasons = gate.Reasons
	status.RetrainGateThresholds = domain.JSONMap{"min_reviewed": policy.MinReviewed, "min_new_objects": policy.MinNewObjects, "min_per_class_objects": minimum, "min_days": policy.MinDays}
	status.RetrainGateCounts = domain.JSONMap{"reviewed_images": reviewed, "total_objects": objects, "per_class": added, "review_pool_digest": digest, "gold_content_hash": goldHash, "synced": synced, "independent_groups": groups, "baseline_passed": passed != nil && *passed, "compute_configured": trainingComputeConfigured(), "gold_source_configured": goldSourceConfigured(), "days_remaining": max(0, float64(policy.MinDays)-days)}
	if days < 0 {
		status.RetrainGateCounts["days_remaining"] = 0
	}
	return a, nil
}
