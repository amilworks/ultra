package store

import (
	"context"
	"fmt"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

// M4 lifecycle transactions, MemoryStore side. Semantics (plan 8.1-8.3):
// candidate->canary and canary->active each re-validate the gate inside the
// mutation; canary->active additionally enforces the held-out override rule,
// demotes the previous active to retired, stamps activated_at, and re-points
// the lineage + status row atomically (one lock). Rollback is ungated.

func (s *MemoryStore) PromoteTrainingModelVersion(ctx context.Context, input domain.PromoteTrainingModelVersionInput) (domain.TrainingModelVersionRecord, error) {
	_ = ctx
	s.mu.Lock()
	defer s.mu.Unlock()
	versionID := strings.TrimSpace(input.VersionID)
	version, ok := s.training.versions[versionID]
	if !ok {
		return domain.TrainingModelVersionRecord{}, ErrNotFound
	}
	var fromStatus, toStatus string
	switch version.Status {
	case "candidate":
		fromStatus, toStatus = "candidate", "canary"
	case "canary":
		fromStatus, toStatus = "canary", "active"
	default:
		return domain.TrainingModelVersionRecord{}, ErrConflict
	}

	now := input.Now
	if now.IsZero() {
		now = domain.Now()
	}
	gold, goldOK := s.currentFrozenGoldLocked(version.ModelKey)
	reasons := s.promoteGateReasonsLocked(version, gold, goldOK, input)
	reasons = append(reasons, trainingVerdictOutdated(version, s.training.statuses[version.ModelKey].ActiveModelVersion)...)
	heldOutPending := goldOK && goldHeldOutState(gold) == "pending_new_survey"
	if toStatus == "active" {
		reasons = append(reasons, trainingTrialShortfall(version, s.countTrainingTrialRunsLocked(versionID), now, input)...)
	} else {
		for _, other := range s.training.versions {
			if other.ModelKey == version.ModelKey && other.Status == "canary" {
				reasons = append(reasons, trainingTrialTaken)
				break
			}
		}
	}
	if toStatus == "active" && heldOutPending && strings.TrimSpace(input.OverrideReason) == "" {
		reasons = append(reasons,
			"held-out slice is pending new survey data - promoting to active requires an audited override_reason")
	}
	if len(reasons) > 0 {
		return domain.TrainingModelVersionRecord{}, &domain.TrainingGateFailedError{Reasons: reasons}
	}

	if toStatus == "active" {
		for id, row := range s.training.versions {
			if row.ModelKey == version.ModelKey && row.Status == "active" && id != versionID {
				row.Status = "retired"
				row.UpdatedAt = now
				s.training.versions[id] = row
				s.appendTrainingVersionEventLocked(id, "retired", input.ActorUserID, "active", "retired", "", now)
			}
		}
		version.ActivatedAt = &now
		s.repointTrainingLineageLocked(version.ModelKey, versionID, now)
	}
	version.Status = toStatus
	version.UpdatedAt = now
	s.training.versions[versionID] = version

	eventType := "promoted_" + toStatus
	if toStatus == "active" && heldOutPending {
		eventType = "promote_with_pending_held_out"
	}
	s.appendTrainingVersionEventLocked(versionID, eventType, input.ActorUserID, fromStatus, toStatus, strings.TrimSpace(input.OverrideReason), now)
	return cloneTrainingVersion(version), nil
}

// trainingVerdictOutdated is the reason to measure a version again: its verdict
// compares it with a version that is no longer in use. Verdicts from before the
// baseline was kept have none, and count.
func trainingVerdictOutdated(version domain.TrainingModelVersionRecord, activeID string) []string {
	guardrails, _ := version.Metadata["guardrails"].(map[string]any)
	baseline, _ := guardrails["baseline_version_id"].(string)
	if baseline == "" || baseline == activeID {
		return nil
	}
	return []string{fmt.Sprintf("%s was compared with %s, and %s is in use now: compare it again", version.VersionID, baseline, activeID)}
}

// trainingTrialTaken is the reason to wait while another version of the model is
// in a live trial: requests are shared between two versions, never three.
const trainingTrialTaken = "another version is in a live trial: finish that trial before you start a new one"

// trainingTrialShortfall is the reason to wait while a live trial is too short.
func trainingTrialShortfall(version domain.TrainingModelVersionRecord, runs int, now time.Time, input domain.PromoteTrainingModelVersionInput) []string {
	elapsed := now.Sub(version.UpdatedAt)
	if runs >= input.MinTrialRuns && elapsed >= time.Duration(input.MinTrialHours)*time.Hour {
		return nil
	}
	return []string{fmt.Sprintf("the live trial is not over: %d of %d runs and %d of %d hours so far",
		runs, input.MinTrialRuns, int(elapsed.Hours()), input.MinTrialHours)}
}

func (s *MemoryStore) RollbackTrainingModelVersion(ctx context.Context, input domain.RollbackTrainingModelVersionInput) (domain.TrainingModelVersionRecord, error) {
	_ = ctx
	s.mu.Lock()
	defer s.mu.Unlock()
	activeID := strings.TrimSpace(input.VersionID)
	active, ok := s.training.versions[activeID]
	if !ok {
		return domain.TrainingModelVersionRecord{}, ErrNotFound
	}
	if active.Status != "active" {
		return domain.TrainingModelVersionRecord{}, ErrConflict
	}
	targetID := strings.TrimSpace(input.TargetVersionID)
	if targetID == "" {
		var newest domain.TrainingModelVersionRecord
		for _, row := range s.training.versions {
			if row.ModelKey == active.ModelKey && row.Status == "retired" {
				if newest.VersionID == "" || row.UpdatedAt.After(newest.UpdatedAt) {
					newest = row
				}
			}
		}
		targetID = newest.VersionID
	}
	if targetID == "" {
		return domain.TrainingModelVersionRecord{}, ErrNotFound
	}
	target, ok := s.training.versions[targetID]
	if !ok || target.ModelKey != active.ModelKey {
		return domain.TrainingModelVersionRecord{}, ErrNotFound
	}
	if target.Status != "retired" {
		return domain.TrainingModelVersionRecord{}, rollbackTargetConflict(target)
	}

	now := domain.Now()
	active.Status = "retired"
	active.UpdatedAt = now
	s.training.versions[activeID] = active
	target.Status = "active"
	target.ActivatedAt = &now
	target.UpdatedAt = now
	s.training.versions[targetID] = target
	s.repointTrainingLineageLocked(target.ModelKey, targetID, now)
	// NO benchmark required: returning to a known-good pinned baseline. The
	// gate catches forgetting; rollback undoes it; rollback is never blocked.
	s.appendTrainingVersionEventLocked(activeID, "rolled_back", input.ActorUserID, "active", "retired", "", now)
	s.appendTrainingVersionEventLocked(targetID, "restored_active", input.ActorUserID, "retired", "active", "", now)
	return cloneTrainingVersion(target), nil
}

// rollbackTargetConflict refuses a target that was never active. A retired
// version was; every other one still has to pass the gate through promotion.
func rollbackTargetConflict(target domain.TrainingModelVersionRecord) error {
	return Conflictf("%s is %s: only a version that was active before can be restored", target.VersionID, target.Status)
}

func (s *MemoryStore) RejectTrainingModelVersion(_ context.Context, input domain.RejectTrainingModelVersionInput) (domain.TrainingModelVersionRecord, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	version, ok := s.training.versions[strings.TrimSpace(input.VersionID)]
	if !ok {
		return domain.TrainingModelVersionRecord{}, ErrNotFound
	}
	if err := checkTrainingVersionReject(version, input); err != nil {
		return domain.TrainingModelVersionRecord{}, err
	}
	version.Status, version.UpdatedAt = "rejected", domain.Now()
	s.training.versions[version.VersionID] = version
	s.appendTrainingVersionEventLocked(version.VersionID, "rejected", input.ActorUserID, input.FromStatus, "rejected", input.Reason, version.UpdatedAt)
	return cloneTrainingVersion(version), nil
}

// checkTrainingVersionReject is the rule for setting a version aside. The status
// must still be the one for which this was decided: only an admin may end a trial.
func checkTrainingVersionReject(version domain.TrainingModelVersionRecord, input domain.RejectTrainingModelVersionInput) error {
	if version.Status != "candidate" && version.Status != "canary" {
		return Conflictf("only candidate or canary versions can be dismissed (status %s)", version.Status)
	}
	if version.Status != input.FromStatus {
		return Conflictf("%s has changed in the meantime: it is %s now", version.VersionID, version.Status)
	}
	return nil
}

// --- locked helpers ----------------------------------------------------------

func (s *MemoryStore) currentFrozenGoldLocked(modelKey string) (domain.TrainingGoldSetRecord, bool) {
	var current domain.TrainingGoldSetRecord
	found := false
	for _, gold := range s.training.goldSets {
		if gold.ModelKey != modelKey || gold.Status != "frozen" {
			continue
		}
		if !found || gold.Version > current.Version {
			current = gold
			found = true
		}
	}
	return current, found
}

func goldHeldOutState(gold domain.TrainingGoldSetRecord) string {
	if gold.Provenance == nil {
		return ""
	}
	state, _ := gold.Provenance["held_out_state"].(string)
	return state
}

// promoteGateReasonsLocked is the server veto (section 8.1): a passing
// benchmark run on the CURRENT gold hash + the version's own
// promotion_benchmark_ready stamp + the Go required-keys check. Re-checking
// the HASH inside the mutation defends against a stale-passing candidate
// sneaking through after gold changed.
func (s *MemoryStore) promoteGateReasonsLocked(
	version domain.TrainingModelVersionRecord,
	gold domain.TrainingGoldSetRecord,
	goldOK bool,
	input domain.PromoteTrainingModelVersionInput,
) []string {
	reasons := []string{}
	if !goldOK {
		return append(reasons, "no frozen gold set exists - nothing can be promoted without the gate")
	}
	var latest domain.TrainingBenchmarkRunRecord
	found := false
	for _, run := range s.training.benchmarkRuns[version.VersionID] {
		if run.GoldSetContentHash != gold.ContentHash {
			continue
		}
		if !found || !run.CreatedAt.Before(latest.CreatedAt) {
			latest = run
			found = true
		}
	}
	if !found {
		return append(reasons, "no benchmark run on the current gold content hash - benchmark the version first (section 7.5)")
	}
	if !latest.GuardrailsPassed {
		reasons = append(reasons, "the latest benchmark on the current gold hash did not pass the gate")
		reasons = append(reasons, latest.GuardrailsReasons...)
	}
	if ready, _ := version.Metrics["promotion_benchmark_ready"].(bool); !ready {
		reasons = append(reasons, "promotion_benchmark_ready is not set on the version metrics")
	}
	if input.RequiredMetricKeysCheck != nil {
		if err := input.RequiredMetricKeysCheck(latest.Metrics); err != nil {
			reasons = append(reasons, "metrics blob failed the required-keys check: "+err.Error())
		}
	}
	return reasons
}

func (s *MemoryStore) appendTrainingVersionEventLocked(versionID, eventType, actor, fromStatus, toStatus, reason string, now time.Time) {
	s.training.versionEvents[versionID] = append(s.training.versionEvents[versionID], domain.TrainingModelVersionEventRecord{
		EventID:     domain.NewID("training_version_event"),
		VersionID:   versionID,
		EventType:   eventType,
		ActorUserID: actor,
		FromStatus:  fromStatus,
		ToStatus:    toStatus,
		Reason:      reason,
		CreatedAt:   now,
	})
}

func (s *MemoryStore) repointTrainingLineageLocked(modelKey, versionID string, now time.Time) {
	for id, lineage := range s.training.lineages {
		if lineage.ModelKey == modelKey && lineage.Scope == "shared" {
			lineage.ActiveVersionID = versionID
			lineage.UpdatedAt = now
			s.training.lineages[id] = lineage
		}
	}
	if status, ok := s.training.statuses[modelKey]; ok {
		status.ActiveModelVersion = versionID
		s.training.statuses[modelKey] = status
	}
}
