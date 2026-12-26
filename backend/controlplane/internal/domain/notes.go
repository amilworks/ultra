package domain

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"math"
	"strings"
	"time"
)

const (
	NoteAccessSelectionKey                = "note_access"
	NotePrivacyLineageMetadataKey         = "note_privacy_lineage"
	ModelNotesProposalsEnabledMetadataKey = "model_notes_proposals_enabled"
	MaxRunNoteReferences                  = 20
)

type NoteAccessMode string

const (
	NoteAccessModeSelected NoteAccessMode = "selected"
	NoteAccessModeSearch   NoteAccessMode = "search"
)

type NoteReference struct {
	NoteID   string `json:"note_id"`
	Revision int64  `json:"revision"`
}

type NoteAccessScope struct {
	Mode                NoteAccessMode  `json:"mode"`
	Notes               []NoteReference `json:"notes"`
	AllowAppendProposal bool            `json:"allow_append_proposal"`
}

type NoteSearchInput struct {
	UserID     string
	Query      string
	Sort       NoteSearchSort
	Limit      int
	SnapshotAt time.Time
	After      *NoteSearchPageAnchor
}

// NoteSearchPageAnchor is the exclusive lower bound for model Note search
// pagination. Search ordering is mutable, so every paged search also carries a
// SnapshotAt boundary: title/body mutations advance content_updated_at beyond
// that boundary and leave the result set instead of drifting between pages.
type NoteSearchPageAnchor struct {
	Rank             int
	ContentUpdatedAt time.Time
	NoteID           string
}

type NoteSearchSort string

const (
	NoteSearchSortRelevance NoteSearchSort = "relevance"
	NoteSearchSortRecent    NoteSearchSort = "recent"
)

type NoteSearchHit struct {
	NoteID           string    `json:"note_id"`
	Title            string    `json:"title"`
	Snippet          string    `json:"snippet"`
	Pinned           bool      `json:"pinned"`
	Revision         int64     `json:"revision"`
	UpdatedAt        time.Time `json:"updated_at"`
	ContentUpdatedAt time.Time `json:"content_updated_at"`
	// SortRank is the store-computed relevance bucket used only to construct
	// the next keyset cursor. It must never enter model-visible JSON.
	SortRank int `json:"-"`
}

type NoteSearchPage struct {
	Notes      []NoteSearchHit
	SnapshotAt time.Time
}

type NoteReadGrantRecord struct {
	TokenHash string
	RunID     string
	UserID    string
	NoteID    string
	Revision  int64
	ExpiresAt time.Time
	CreatedAt time.Time
}

const (
	NoteAppendProposalStatusPending   = "pending"
	NoteAppendProposalStatusCommitted = "committed"
	NoteAppendProposalStatusExpired   = "expired"
)

type NoteAppendProposalRecord struct {
	ProposalID          string    `json:"proposal_id"`
	RunID               string    `json:"run_id,omitempty"`
	NoteID              string    `json:"note_id"`
	NoteTitle           string    `json:"note_title"`
	UserID              string    `json:"-"`
	BaseRevision        int64     `json:"base_revision"`
	BodyMarkdown        string    `json:"body_markdown,omitempty"`
	BodySHA256          string    `json:"-"`
	CommittedBodySHA256 string    `json:"-"`
	IdempotencyKey      string    `json:"-"`
	RequestDigest       string    `json:"-"`
	Status              string    `json:"status"`
	OperationID         string    `json:"operation_id,omitempty"`
	ExpiresAt           time.Time `json:"expires_at"`
	CreatedAt           time.Time `json:"created_at"`
	UpdatedAt           time.Time `json:"updated_at"`
}

type CreateNoteAppendProposalInput struct {
	ProposalID       string
	RunID            string
	UserID           string
	NoteID           string
	ExpectedRevision int64
	BodyMarkdown     string
	ReadTokenHash    string
	IdempotencyKey   string
	RequestDigest    string
	Now              time.Time
	ExpiresAt        time.Time
}

type CommitNoteAppendProposalInput struct {
	ProposalID   string
	OperationID  string
	UserID       string
	BodyMarkdown *string
	Now          time.Time
}

type UndoNoteAppendOperationInput struct {
	OperationID string
	UserID      string
	Now         time.Time
}

type NoteAppendOperationRecord struct {
	OperationID         string     `json:"operation_id"`
	ProposalID          string     `json:"proposal_id"`
	RunID               string     `json:"run_id,omitempty"`
	NoteID              string     `json:"note_id"`
	NoteTitle           string     `json:"note_title"`
	UserID              string     `json:"-"`
	BeforeRevision      int64      `json:"before_revision"`
	AfterRevision       int64      `json:"after_revision"`
	UndoRevision        int64      `json:"undo_revision,omitempty"`
	AppendedBytes       int        `json:"appended_bytes"`
	BeforeContentDigest string     `json:"before_content_digest"`
	AfterContentDigest  string     `json:"after_content_digest"`
	CreatedAt           time.Time  `json:"created_at"`
	UndoneAt            *time.Time `json:"undone_at,omitempty"`
}

// NoteDirectAppendOperationRecord is a permanent, content-free receipt for an
// owner-authenticated browser append. Idempotency and suffix-integrity fields
// remain store-private; only the revision/digest receipt crosses the API.
type NoteDirectAppendOperationRecord struct {
	OperationID         string     `json:"operation_id"`
	NoteID              string     `json:"note_id"`
	NoteTitle           string     `json:"note_title"`
	UserID              string     `json:"-"`
	IdempotencyKey      string     `json:"-"`
	RequestDigest       string     `json:"-"`
	BeforeRevision      int64      `json:"before_revision"`
	AfterRevision       int64      `json:"after_revision"`
	UndoRevision        int64      `json:"undo_revision,omitempty"`
	AppendedBytes       int        `json:"appended_bytes"`
	BeforeContentDigest string     `json:"before_content_digest"`
	AfterContentDigest  string     `json:"after_content_digest"`
	CreatedAt           time.Time  `json:"created_at"`
	UndoneAt            *time.Time `json:"undone_at,omitempty"`
}

type DirectNoteAppendInput struct {
	OperationID      string
	UserID           string
	NoteID           string
	ExpectedRevision int64
	BodyMarkdown     string
	IdempotencyKey   string
	RequestDigest    string
	Now              time.Time
}

type UndoDirectNoteAppendInput struct {
	OperationID string
	UserID      string
	Now         time.Time
}

// CreateNoteIdempotentInput binds a browser retry key to the normalized Note
// create request. The receipt is content-free and survives Note deletion as a
// tombstone, preventing a delayed retry from resurrecting a hard-deleted Note.
type CreateNoteIdempotentInput struct {
	Record         NoteRecord
	IdempotencyKey string
	RequestDigest  string
}

// ComputeNoteContentDigest hashes an unambiguous length-prefixed title/body
// encoding. PostgreSQL extensions are deliberately not required for this
// provenance value; the revision remains the sole CAS authority.
func ComputeNoteContentDigest(title string, body string) string {
	return computeLengthPrefixedNoteDigest([]byte(title), []byte(body))
}

// ComputeNoteDirectAppendRequestDigest binds a retry key's request to its
// owner, Note, CAS revision, and exact captured bytes. The digest is durable
// idempotency metadata and is never returned to the browser.
func ComputeNoteDirectAppendRequestDigest(userID string, noteID string, expectedRevision int64, body string) string {
	var revision [8]byte
	binary.BigEndian.PutUint64(revision[:], uint64(expectedRevision))
	return computeLengthPrefixedNoteDigest([]byte(userID), []byte(noteID), revision[:], []byte(body))
}

// ComputeNoteCreateRequestDigest binds a retry key to every normalized create
// field that can affect the resulting Note. It is durable store metadata and
// is never returned to the browser.
func ComputeNoteCreateRequestDigest(userID string, orgID string, title string, body string, pinned bool, editorMode string) string {
	pinnedByte := byte(0)
	if pinned {
		pinnedByte = 1
	}
	return computeLengthPrefixedNoteDigest(
		[]byte(userID), []byte(orgID), []byte(title), []byte(body), []byte{pinnedByte}, []byte(editorMode),
	)
}

func computeLengthPrefixedNoteDigest(fields ...[]byte) string {
	hash := sha256.New()
	var size [8]byte
	for _, field := range fields {
		binary.BigEndian.PutUint64(size[:], uint64(len(field)))
		_, _ = hash.Write(size[:])
		_, _ = hash.Write(field)
	}
	return hex.EncodeToString(hash.Sum(nil))
}

func NoteBodySHA256(body string) string {
	sum := sha256.Sum256([]byte(body))
	return hex.EncodeToString(sum[:])
}

// ParseNoteAccessScope reads only the reserved Notes sub-object. It returns
// present=false for an absent scope and valid=false for every malformed or
// unsupported shape, so callers never silently broaden model access.
func ParseNoteAccessScope(selection JSONMap) (scope NoteAccessScope, present bool, valid bool) {
	value, present := selection[NoteAccessSelectionKey]
	if !present || value == nil {
		return NoteAccessScope{}, false, true
	}
	mapped, ok := noteStringMap(value)
	if !ok {
		return NoteAccessScope{}, true, false
	}
	mode, ok := mapped["mode"].(string)
	if !ok {
		return NoteAccessScope{}, true, false
	}
	scope.Mode = NoteAccessMode(strings.TrimSpace(mode))
	if scope.Mode != NoteAccessModeSelected && scope.Mode != NoteAccessModeSearch {
		return NoteAccessScope{}, true, false
	}
	if raw, exists := mapped["allow_append_proposal"]; exists {
		allowed, ok := raw.(bool)
		if !ok {
			return NoteAccessScope{}, true, false
		}
		scope.AllowAppendProposal = allowed
	}
	values, ok := noteAnySlice(mapped["notes"])
	if mapped["notes"] != nil && !ok {
		return NoteAccessScope{}, true, false
	}
	if len(values) > MaxRunNoteReferences {
		return NoteAccessScope{}, true, false
	}
	seen := make(map[string]struct{}, len(values))
	for _, value := range values {
		item, ok := noteStringMap(value)
		if !ok {
			return NoteAccessScope{}, true, false
		}
		noteID, ok := item["note_id"].(string)
		noteID = strings.TrimSpace(noteID)
		if !ok || noteID == "" || len(noteID) > 512 {
			return NoteAccessScope{}, true, false
		}
		if _, duplicate := seen[noteID]; duplicate {
			return NoteAccessScope{}, true, false
		}
		seen[noteID] = struct{}{}
		revision := int64(0)
		if raw, exists := item["revision"]; exists && raw != nil {
			parsed, ok := notePositiveInt64(raw)
			if !ok {
				return NoteAccessScope{}, true, false
			}
			revision = parsed
		}
		scope.Notes = append(scope.Notes, NoteReference{NoteID: noteID, Revision: revision})
	}
	if scope.Mode == NoteAccessModeSelected && len(scope.Notes) == 0 {
		return NoteAccessScope{}, true, false
	}
	return scope, true, true
}

func NoteAccessScopeFromRun(run RunRecord) (NoteAccessScope, bool) {
	selection, ok := noteStringMap(run.Metadata["selection_context"])
	if !ok {
		return NoteAccessScope{}, false
	}
	scope, present, valid := ParseNoteAccessScope(JSONMap(selection))
	return scope, present && valid
}

// RunHasNoteAccessSelection detects the legacy direct-access marker. Presence,
// rather than successful scope parsing, is intentional: canonical runs contain
// a valid object, while malformed historical metadata must still fail closed.
func RunHasNoteAccessSelection(run RunRecord) bool {
	selection, ok := noteStringMap(run.Metadata["selection_context"])
	if !ok {
		return false
	}
	_, present := selection[NoteAccessSelectionKey]
	return present
}

// RunHasNotePrivacyLineage identifies every run whose response may contain
// private Note-derived text. New runs carry a server-authored top-level marker;
// the legacy selection-context check keeps already-stored Note-enabled runs
// protected during rolling deploys and after upgrades. Key presence is
// deliberately fail-closed because malformed privacy metadata must never make
// a run eligible for cross-conversation recall.
func RunHasNotePrivacyLineage(run RunRecord) bool {
	if _, present := run.Metadata[NotePrivacyLineageMetadataKey]; present {
		return true
	}
	return RunHasNoteAccessSelection(run)
}

func CanonicalNoteAccessSelection(selection JSONMap, scope NoteAccessScope) JSONMap {
	result := JSONMap{}
	for key, value := range selection {
		if key != NoteAccessSelectionKey {
			result[key] = value
		}
	}
	notes := make([]JSONMap, 0, len(scope.Notes))
	for _, note := range scope.Notes {
		notes = append(notes, JSONMap{"note_id": note.NoteID, "revision": note.Revision})
	}
	result[NoteAccessSelectionKey] = JSONMap{
		"mode":                  string(scope.Mode),
		"notes":                 notes,
		"allow_append_proposal": scope.AllowAppendProposal,
	}
	return result
}

func (scope NoteAccessScope) Contains(noteID string) bool {
	_, ok := scope.Reference(noteID)
	return ok
}

func (scope NoteAccessScope) Reference(noteID string) (NoteReference, bool) {
	for _, note := range scope.Notes {
		if note.NoteID == noteID {
			return note, true
		}
	}
	return NoteReference{}, false
}

// NoteAccessRequestMatchesStoredScope compares a raw create-run capability
// with the canonical scope sealed into an existing run. An omitted revision is
// intentionally a wildcard for idempotent replay: the first request resolved
// it to an immutable stored revision, and a retry must not consult mutable Note
// state. An explicitly supplied revision remains part of the request identity.
func NoteAccessRequestMatchesStoredScope(requested NoteAccessScope, stored NoteAccessScope) bool {
	if requested.Mode != stored.Mode ||
		requested.AllowAppendProposal != stored.AllowAppendProposal ||
		len(requested.Notes) != len(stored.Notes) {
		return false
	}
	for index := range requested.Notes {
		if requested.Notes[index].NoteID != stored.Notes[index].NoteID {
			return false
		}
		if requested.Notes[index].Revision > 0 &&
			requested.Notes[index].Revision != stored.Notes[index].Revision {
			return false
		}
	}
	return true
}

func noteStringMap(value any) (map[string]any, bool) {
	switch typed := value.(type) {
	case JSONMap:
		return map[string]any(typed), true
	case map[string]any:
		return typed, true
	default:
		return nil, false
	}
}

func noteAnySlice(value any) ([]any, bool) {
	if value == nil {
		return nil, true
	}
	switch typed := value.(type) {
	case []any:
		return typed, true
	case []JSONMap:
		values := make([]any, len(typed))
		for index := range typed {
			values[index] = typed[index]
		}
		return values, true
	default:
		return nil, false
	}
}

func notePositiveInt64(value any) (int64, bool) {
	switch typed := value.(type) {
	case int:
		if typed > 0 {
			return int64(typed), true
		}
	case int64:
		if typed > 0 {
			return typed, true
		}
	case float64:
		if typed > 0 && typed <= math.MaxInt64 && typed == math.Trunc(typed) {
			return int64(typed), true
		}
	}
	return 0, false
}

// The two note editing surfaces. Values are stored verbatim in
// control_notes.editor_mode.
const (
	NoteEditorModeMarkdown  = "markdown"
	NoteEditorModePlaintext = "plaintext"
)

// NoteRecord is a user's personal note: markdown as the source of truth,
// owner-scoped everywhere it is read. Deletion is HARD deletion — a note the
// user deletes is erased, not concealed.
type NoteRecord struct {
	NoteID       string `json:"note_id"`
	UserID       string `json:"user_id,omitempty"`
	OrgID        string `json:"org_id,omitempty"`
	Title        string `json:"title"`
	BodyMarkdown string `json:"body_markdown"`
	Pinned       bool   `json:"pinned"`
	// EditorMode is the owner's editing surface for this note — "markdown"
	// (rich, doc-style) or "plaintext" (raw mono). Sticky per note; purely a
	// presentation preference. The body is plain markdown in either mode.
	EditorMode string `json:"editor_mode"`
	// Revision is the monotonic compare-and-swap token for every mutation.
	// ContentDigest identifies the title/body bytes used for model provenance;
	// it is descriptive and must never be treated as mutation authority.
	Revision         int64     `json:"revision"`
	ContentDigest    string    `json:"content_digest"`
	CreatedAt        time.Time `json:"created_at"`
	UpdatedAt        time.Time `json:"updated_at"`
	ContentUpdatedAt time.Time `json:"content_updated_at"`
}

// NoteListItem is the list-pane projection: no full body, just enough to
// render a row (the snippet is computed server-side from the body head).
type NoteListItem struct {
	NoteID           string    `json:"note_id"`
	Title            string    `json:"title"`
	Snippet          string    `json:"snippet"`
	Pinned           bool      `json:"pinned"`
	Revision         int64     `json:"revision"`
	UpdatedAt        time.Time `json:"updated_at"`
	ContentUpdatedAt time.Time `json:"content_updated_at"`
}

type NoteListInput struct {
	UserID string
	Query  string
	Sort   NoteListSort
	Limit  int
	Offset int
}

type NoteListSort string

const (
	NoteListSortBrowse NoteListSort = "browse"
	NoteListSortRecent NoteListSort = "recent"
)

type NoteListPage struct {
	Notes      []NoteListItem
	TotalCount int
}

// NoteUpdateInput carries a partial update; nil fields are left untouched.
type NoteUpdateInput struct {
	ExpectedRevision int64
	Title            *string
	BodyMarkdown     *string
	Pinned           *bool
	EditorMode       *string
}
