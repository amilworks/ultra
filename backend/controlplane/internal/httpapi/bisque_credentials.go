package httpapi

import (
	"context"
	"crypto/aes"
	"crypto/cipher"
	"crypto/rand"
	"encoding/base64"
	"encoding/hex"
	"errors"
	"fmt"
	"strings"
	"sync"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

type BisqueCredentials struct {
	Username string
	Password string
}

type BisquePersistentCredentialStore interface {
	UpsertBisqueCredential(context.Context, domain.UpsertBisqueCredentialInput) (domain.BisqueCredentialRecord, error)
	GetBisqueCredentialBySessionID(context.Context, string) (domain.BisqueCredentialRecord, bool, error)
	GetActiveBisqueCredentialForUser(context.Context, string, string) (domain.BisqueCredentialRecord, bool, error)
	DeleteBisqueCredentialBySessionID(context.Context, string) error
}

type BisqueCredentialCipher struct {
	aead  cipher.AEAD
	keyID string
}

type BisqueCredentialLinkInput struct {
	Credentials    BisqueCredentials
	UserID         string
	OrgID          string
	RootURL        string
	LastVerifiedAt time.Time
	Metadata       domain.JSONMap
}

type BisqueCredentialStore struct {
	mu          sync.RWMutex
	credentials map[string]BisqueCredentials
	persistent  BisquePersistentCredentialStore
	cipher      *BisqueCredentialCipher
	rootURL     string
}

func NewBisqueCredentialStore() *BisqueCredentialStore {
	return &BisqueCredentialStore{credentials: map[string]BisqueCredentials{}}
}

func NewPersistentBisqueCredentialStore(persistent BisquePersistentCredentialStore, cipher *BisqueCredentialCipher, rootURL string) *BisqueCredentialStore {
	return &BisqueCredentialStore{
		credentials: map[string]BisqueCredentials{},
		persistent:  persistent,
		cipher:      cipher,
		rootURL:     strings.TrimRight(strings.TrimSpace(rootURL), "/"),
	}
}

func NewBisqueCredentialCipher(key []byte, keyID string) (*BisqueCredentialCipher, error) {
	if len(key) != 32 {
		return nil, fmt.Errorf("BisQue credential encryption key must be 32 bytes for AES-256-GCM, got %d", len(key))
	}
	block, err := aes.NewCipher(key)
	if err != nil {
		return nil, err
	}
	aead, err := cipher.NewGCM(block)
	if err != nil {
		return nil, err
	}
	keyID = strings.TrimSpace(keyID)
	if keyID == "" {
		keyID = "default"
	}
	return &BisqueCredentialCipher{aead: aead, keyID: keyID}, nil
}

func NewBisqueCredentialCipherFromString(rawKey string, keyID string) (*BisqueCredentialCipher, error) {
	key, err := decodeBisqueCredentialKey(rawKey)
	if err != nil {
		return nil, err
	}
	return NewBisqueCredentialCipher(key, keyID)
}

func decodeBisqueCredentialKey(rawKey string) ([]byte, error) {
	rawKey = strings.TrimSpace(rawKey)
	if rawKey == "" {
		return nil, errors.New("BisQue credential encryption key is required")
	}
	if prefixed, ok := strings.CutPrefix(rawKey, "base64:"); ok {
		decoded, err := base64.StdEncoding.DecodeString(strings.TrimSpace(prefixed))
		if err != nil {
			return nil, err
		}
		return decoded, nil
	}
	if prefixed, ok := strings.CutPrefix(rawKey, "hex:"); ok {
		decoded, err := hex.DecodeString(strings.TrimSpace(prefixed))
		if err != nil {
			return nil, err
		}
		return decoded, nil
	}
	if decoded, err := base64.StdEncoding.DecodeString(rawKey); err == nil && len(decoded) == 32 {
		return decoded, nil
	}
	if decoded, err := hex.DecodeString(rawKey); err == nil && len(decoded) == 32 {
		return decoded, nil
	}
	if len([]byte(rawKey)) == 32 {
		return []byte(rawKey), nil
	}
	return nil, fmt.Errorf("BisQue credential encryption key must decode to 32 bytes")
}

func (cipher *BisqueCredentialCipher) KeyID() string {
	if cipher == nil {
		return ""
	}
	return cipher.keyID
}

func (cipher *BisqueCredentialCipher) Algorithm() string {
	if cipher == nil {
		return ""
	}
	return "AES-256-GCM"
}

func (cipher *BisqueCredentialCipher) Encrypt(plaintext string) (string, string, error) {
	if cipher == nil || cipher.aead == nil {
		return "", "", errors.New("BisQue credential cipher is not configured")
	}
	nonce := make([]byte, cipher.aead.NonceSize())
	if _, err := rand.Read(nonce); err != nil {
		return "", "", err
	}
	ciphertext := cipher.aead.Seal(nil, nonce, []byte(plaintext), nil)
	return base64.StdEncoding.EncodeToString(ciphertext), base64.StdEncoding.EncodeToString(nonce), nil
}

func (cipher *BisqueCredentialCipher) Decrypt(ciphertextText string, nonceText string) (string, error) {
	if cipher == nil || cipher.aead == nil {
		return "", errors.New("BisQue credential cipher is not configured")
	}
	ciphertext, err := base64.StdEncoding.DecodeString(strings.TrimSpace(ciphertextText))
	if err != nil {
		return "", err
	}
	nonce, err := base64.StdEncoding.DecodeString(strings.TrimSpace(nonceText))
	if err != nil {
		return "", err
	}
	plaintext, err := cipher.aead.Open(nil, nonce, ciphertext, nil)
	if err != nil {
		return "", err
	}
	return string(plaintext), nil
}

func (store *BisqueCredentialStore) Put(credentials BisqueCredentials) string {
	if store == nil {
		return ""
	}
	sessionID := domain.NewID("bisque_session")
	store.mu.Lock()
	defer store.mu.Unlock()
	store.credentials[sessionID] = BisqueCredentials{
		Username: strings.TrimSpace(credentials.Username),
		Password: credentials.Password,
	}
	return sessionID
}

func (store *BisqueCredentialStore) PutLinked(ctx context.Context, input BisqueCredentialLinkInput) (string, error) {
	if store == nil {
		return "", errors.New("BisQue credential store is not configured")
	}
	if store.persistent == nil || store.cipher == nil {
		return store.Put(input.Credentials), nil
	}
	rootURL := strings.TrimRight(strings.TrimSpace(input.RootURL), "/")
	if rootURL == "" {
		rootURL = store.rootURL
	}
	if rootURL == "" {
		return "", errors.New("BisQue root URL is required for persistent credentials")
	}
	username := strings.TrimSpace(input.Credentials.Username)
	if username == "" {
		return "", errors.New("BisQue username is required")
	}
	ciphertext, nonce, err := store.cipher.Encrypt(input.Credentials.Password)
	if err != nil {
		return "", err
	}
	record, err := store.persistent.UpsertBisqueCredential(contextOrBackground(ctx), domain.UpsertBisqueCredentialInput{
		UserID:             input.UserID,
		OrgID:              input.OrgID,
		RootURL:            rootURL,
		Username:           username,
		PasswordCiphertext: ciphertext,
		PasswordNonce:      nonce,
		PasswordKeyID:      store.cipher.KeyID(),
		PasswordAlgorithm:  store.cipher.Algorithm(),
		Status:             "active",
		LastVerifiedAt:     input.LastVerifiedAt,
		Metadata:           input.Metadata,
	})
	if err != nil {
		return "", err
	}
	store.cache(record.SessionID, BisqueCredentials{Username: username, Password: input.Credentials.Password})
	return record.SessionID, nil
}

func (store *BisqueCredentialStore) GetWithContext(ctx context.Context, sessionID string) (BisqueCredentials, bool, error) {
	if store == nil {
		return BisqueCredentials{}, false, nil
	}
	sessionID = strings.TrimSpace(sessionID)
	if sessionID == "" {
		return BisqueCredentials{}, false, nil
	}
	store.mu.RLock()
	credentials, ok := store.credentials[sessionID]
	store.mu.RUnlock()
	if ok {
		return credentials, true, nil
	}
	if store.persistent == nil || store.cipher == nil {
		return BisqueCredentials{}, false, nil
	}
	record, found, err := store.persistent.GetBisqueCredentialBySessionID(contextOrBackground(ctx), sessionID)
	if err != nil || !found {
		return BisqueCredentials{}, false, err
	}
	if strings.TrimSpace(record.Status) != "" && strings.TrimSpace(record.Status) != "active" {
		return BisqueCredentials{}, false, nil
	}
	password, err := store.cipher.Decrypt(record.PasswordCiphertext, record.PasswordNonce)
	if err != nil {
		return BisqueCredentials{}, false, err
	}
	credentials = BisqueCredentials{
		Username: strings.TrimSpace(record.Username),
		Password: password,
	}
	if credentials.Username == "" {
		return BisqueCredentials{}, false, nil
	}
	store.cache(sessionID, credentials)
	return credentials, true, nil
}

// OwnerPrincipal reports the exact tenant a durable linked session belongs to.
// Sessions held only in the in-memory cache have no trustworthy owner binding
// and therefore cannot authorize worker-side external mutations.
func (store *BisqueCredentialStore) OwnerPrincipal(ctx context.Context, sessionID string) (string, string, bool, error) {
	if store == nil || store.persistent == nil {
		return "", "", false, nil
	}
	sessionID = strings.TrimSpace(sessionID)
	if sessionID == "" {
		return "", "", false, nil
	}
	record, found, err := store.persistent.GetBisqueCredentialBySessionID(contextOrBackground(ctx), sessionID)
	if err != nil {
		return "", "", false, err
	}
	if !found {
		return "", "", false, nil
	}
	return strings.TrimSpace(record.UserID), strings.TrimSpace(record.OrgID), true, nil
}

// ResolveLinkedSessionForUser returns the session id and credentials of a user's
// active linked BisQue account, looked up by account identity rather than the
// request's session cookie. This is what makes linked-account detection (and
// therefore agent tool registration) survive cookie expiry and cross-browser use.
func (store *BisqueCredentialStore) ResolveLinkedSessionForUser(ctx context.Context, userID string, orgID string) (string, BisqueCredentials, bool) {
	if store == nil || store.persistent == nil || store.cipher == nil {
		return "", BisqueCredentials{}, false
	}
	userID = strings.TrimSpace(userID)
	if userID == "" {
		return "", BisqueCredentials{}, false
	}
	record, found, err := store.persistent.GetActiveBisqueCredentialForUser(contextOrBackground(ctx), userID, orgID)
	if err != nil || !found {
		return "", BisqueCredentials{}, false
	}
	sessionID := strings.TrimSpace(record.SessionID)
	if sessionID == "" {
		return "", BisqueCredentials{}, false
	}
	password, err := store.cipher.Decrypt(record.PasswordCiphertext, record.PasswordNonce)
	if err != nil {
		return "", BisqueCredentials{}, false
	}
	credentials := BisqueCredentials{Username: strings.TrimSpace(record.Username), Password: password}
	if credentials.Username == "" {
		return "", BisqueCredentials{}, false
	}
	store.cache(sessionID, credentials)
	return sessionID, credentials, true
}

func (store *BisqueCredentialStore) Delete(sessionID string) {
	if store == nil {
		return
	}
	sessionID = strings.TrimSpace(sessionID)
	if sessionID == "" {
		return
	}
	store.mu.Lock()
	defer store.mu.Unlock()
	delete(store.credentials, sessionID)
}

func (store *BisqueCredentialStore) Unlink(ctx context.Context, sessionID string) error {
	if store == nil {
		return nil
	}
	sessionID = strings.TrimSpace(sessionID)
	if sessionID == "" {
		return nil
	}
	store.Delete(sessionID)
	if store.persistent == nil {
		return nil
	}
	return store.persistent.DeleteBisqueCredentialBySessionID(contextOrBackground(ctx), sessionID)
}

func (store *BisqueCredentialStore) cache(sessionID string, credentials BisqueCredentials) {
	if store == nil {
		return
	}
	sessionID = strings.TrimSpace(sessionID)
	if sessionID == "" {
		return
	}
	store.mu.Lock()
	defer store.mu.Unlock()
	store.credentials[sessionID] = BisqueCredentials{
		Username: strings.TrimSpace(credentials.Username),
		Password: credentials.Password,
	}
}

func contextOrBackground(ctx context.Context) context.Context {
	if ctx == nil {
		return context.Background()
	}
	return ctx
}
