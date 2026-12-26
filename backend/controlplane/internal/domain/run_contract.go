package domain

// The statuses of a run and the kinds of its events are also written out in the agent runtime and in the frontend.
// backend/shared/run_contract.json is the common list, and a test on each side compares its names with it.

// The kinds of run events. The worker sends most of them. The control plane writes the acceptance, the renewed
// dispatch, the end of a run it gives up or cancels, and everything about steering and remote mutations.
const (
	EventRunAccepted      = "run.accepted"
	EventRunRequeued      = "run.requeued"
	EventRunStarted       = "run.started"
	EventRunResumed       = "run.resumed"
	EventRunHeartbeat     = "run.heartbeat"
	EventRunTokenUsage    = "run.token_usage"
	EventRunWorkerSkipped = "run.worker_skipped"
	EventRunCompleted     = "run.completed"
	EventRunFailed        = "run.failed"
	EventRunCanceled      = "run.canceled"

	EventMessageDelta         = "message.delta"
	EventSubagentMessageDelta = "subagent.message.delta"

	EventToolCallStarted   = "tool_call.started"
	EventToolCallProgress  = "tool_call.progress"
	EventToolCallCompleted = "tool_call.completed"
	EventToolCallFailed    = "tool_call.failed"

	EventArtifactCreated = "artifact.created"

	EventTraceMessageDelta       = "trace.message.delta"
	EventTraceReasoningDelta     = "trace.reasoning.delta"
	EventTraceModelPrompt        = "trace.model.prompt"
	EventTraceModelStalled       = "trace.model.stalled"
	EventTraceModelTerminal      = "trace.model.terminal"
	EventTraceHistoryQuarantined = "trace.history.quarantined"

	EventSteerReceived = "steer.received"
	EventSteerApplied  = "steer.applied"
	EventSteerMissed   = "steer.missed"

	EventRemoteMutationStarted   = "remote_mutation.started"
	EventRemoteMutationCompleted = "remote_mutation.completed"
	EventRemoteMutationAmbiguous = "remote_mutation.ambiguous"
)

// Finished reports whether a run with this status is over. Such a status never changes again.
func (status RunStatus) Finished() bool {
	return status == RunStatusSucceeded || status == RunStatusFailed || status == RunStatusCanceled
}

// StatusAfter is the status that an event of this kind ends its run with. ok is false for an event that does not end it.
func StatusAfter(eventKind string) (status RunStatus, ok bool) {
	switch eventKind {
	case EventRunCompleted:
		return RunStatusSucceeded, true
	case EventRunFailed:
		return RunStatusFailed, true
	case EventRunCanceled:
		return RunStatusCanceled, true
	}
	return "", false
}

// IsSignOfLife reports whether an event proves that a worker is at work on the run. Messages of a user and the
// control plane's own notes do not: they would keep the run of a dead worker alive.
func IsSignOfLife(eventKind string) bool {
	switch eventKind {
	case "", EventRunAccepted, EventRunRequeued, EventSteerReceived, EventSteerMissed:
		return false
	}
	_, ends := StatusAfter(eventKind)
	return !ends
}
