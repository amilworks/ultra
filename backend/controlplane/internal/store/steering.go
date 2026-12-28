package store

import "errors"

// ErrSteeringClosed reports that a run no longer accepts steering messages:
// it is terminal, the worker has closed the finalization barrier, or the
// per-run cap is reached. Clients fall back to Phase 0 queueing on this error.
var ErrSteeringClosed = errors.New("run no longer accepts steering messages")

// maxSteerMessagesPerRun bounds context/token amplification: every accepted
// steer is injected into the coordinator's model context. Past the cap the
// client's Phase 0 queue is the right home for further thoughts.
const maxSteerMessagesPerRun = 32
