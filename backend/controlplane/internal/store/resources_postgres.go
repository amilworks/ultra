package store

import (
	"context"
	"time"
)

// CloseIdleUploadSessions cancels those of the uploads that are open but saw no activity for the time idle. It
// returns the status of each upload it knows.
func (s *PostgresStore) CloseIdleUploadSessions(ctx context.Context, sessionIDs []string, idle time.Duration) (map[string]string, error) {
	if _, err := s.pool.Exec(ctx, `
UPDATE control_upload_sessions
SET status = 'canceled', error = $3, updated_at = now()
WHERE session_id = ANY($1)
  AND status NOT IN ('completed', 'canceled')
  AND updated_at < now() - make_interval(secs => $2)`,
		sessionIDs, idle.Seconds(), idleUploadSessionError); err != nil {
		return nil, mapPgError(err)
	}
	rows, err := s.pool.Query(ctx, `
SELECT session_id, status FROM control_upload_sessions WHERE session_id = ANY($1)`, sessionIDs)
	if err != nil {
		return nil, mapPgError(err)
	}
	defer rows.Close()
	statuses := make(map[string]string, len(sessionIDs))
	for rows.Next() {
		var sessionID, status string
		if err := rows.Scan(&sessionID, &status); err != nil {
			return nil, mapPgError(err)
		}
		statuses[sessionID] = status
	}
	return statuses, mapPgError(rows.Err())
}
