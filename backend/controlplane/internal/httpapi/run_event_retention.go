package httpapi

import (
	"context"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

// RunEventRetentionStore is the surface the run-event delta retention sweep needs.
type RunEventRetentionStore interface {
	PruneRunEventDeltas(context.Context, time.Time, []string, int) (int64, error)
}

// prunableRunEventDeltaKinds are the per-token, text-stream-only event kinds that bloat the
// control_run_events trace table (a heavy run is ~96% these). They carry no durable meaning beyond
// the live stream — the final answer lives in control_thread_messages and the structural trace
// (run.*, tool_call.*, trace.reasoning.*, artifact.*, run.token_usage) is retained — so they are
// safe to prune for completed runs after a grace TTL.
var prunableRunEventDeltaKinds = []string{domain.EventMessageDelta, domain.EventSubagentMessageDelta}

// PruneRunEventDeltas removes the per-token delta events of runs that completed more than
// `retention` ago. It only ever removes prunableRunEventDeltaKinds from TERMINAL runs, so
// it is safe to run alongside live streaming and reconnect/catch-up (active runs keep their full
// event prefix). It drains the backlog in batches of `batch` rows to bound lock duration.
func PruneRunEventDeltas(ctx context.Context, store RunEventRetentionStore, retention time.Duration, batch int) (int64, error) {
	cutoff := time.Now().Add(-retention)
	var total int64
	for {
		n, err := store.PruneRunEventDeltas(ctx, cutoff, prunableRunEventDeltaKinds, batch)
		total += n
		if err != nil || n < int64(max(batch, 1)) { // partial batch => backlog drained for this pass
			return total, err
		}
	}
}
