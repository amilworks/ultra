package httpapi

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"encoding/xml"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"sort"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

type reviewXMLVertex struct {
	Index int     `xml:"index,attr"`
	X     float64 `xml:"x,attr"`
	Y     float64 `xml:"y,attr"`
}
type reviewXMLRectangle struct {
	Vertices []reviewXMLVertex `xml:"vertex"`
}
type reviewXMLClass struct {
	Name       string               `xml:"name,attr"`
	Rectangles []reviewXMLRectangle `xml:"rectangle"`
}
type reviewXMLLayer struct {
	Name    string           `xml:"name,attr"`
	Classes []reviewXMLClass `xml:"gobject"`
}
type reviewXMLImage struct {
	XMLName  xml.Name       `xml:"image"`
	Name     string         `xml:"name,attr"`
	Resource string         `xml:"resource_uniq,attr"`
	Layer    reviewXMLLayer `xml:"gobject"`
}

func trainingReviewXML(f domain.TrainingReviewFrame) ([]byte, error) {
	doc := reviewXMLImage{Name: f.SourceName, Resource: f.ResourceID, Layer: reviewXMLLayer{Name: "gt2"}}
	for _, name := range []string{"prairie_dog", "burrow"} {
		group := reviewXMLClass{Name: name}
		for _, a := range f.Annotations {
			if a.Decision == "accepted" && a.ClassName == name {
				b := a.Box
				group.Rectangles = append(group.Rectangles, reviewXMLRectangle{Vertices: []reviewXMLVertex{{Index: 0, X: b.X, Y: b.Y}, {Index: 1, X: b.X + b.Width, Y: b.Y + b.Height}}})
			}
		}
		doc.Layer.Classes = append(doc.Layer.Classes, group)
	}
	return xml.MarshalIndent(doc, "", "  ")
}

// reviewSnapshotPrefix names the job-owned snapshot directories directly under
// the upload root. removeReviewSnapshot deletes nothing else.
const reviewSnapshotPrefix = "training-review-"

type reviewSourceRow struct {
	FrameID  string `json:"frame_id"`
	SHA      string `json:"source_sha256"`
	Revision int64  `json:"revision"`
	LabelSHA string `json:"label_sha256,omitempty"`
}

func errReviewSourceChanged(f domain.TrainingReviewFrame) error {
	return store.Conflictf("the bytes of %s changed since it was reviewed; re-import it", f.SourceName)
}

func reviewHash(data []byte) string { h := sha256.Sum256(data); return hex.EncodeToString(h[:]) }

func reviewManifest(owner string, frames []domain.TrainingReviewFrame, score bool) ([]byte, error) {
	rows := make([]reviewSourceRow, 0, len(frames))
	for _, f := range frames {
		row := reviewSourceRow{FrameID: f.FrameID, SHA: f.SourceSHA256, Revision: f.Revision}
		if !score {
			for _, a := range f.Annotations {
				if a.Decision == "accepted" && (a.Box.Width < 2 || a.Box.Height < 2) {
					return nil, fmt.Errorf("%w: reopen %s and resize boxes smaller than two pixels", store.ErrInvalidTrainingReview, f.SourceName)
				}
			}
			labels, e := trainingReviewXML(f)
			if e != nil {
				return nil, e
			}
			row.LabelSHA = reviewHash(labels)
		}
		rows = append(rows, row)
	}
	return json.Marshal(domain.JSONMap{"owner": owner, "frames": rows})
}

// Fingerprints omit the mutable revision and proposal ID. Reopening a source,
// changing a rejection or accepting the same box twice earns no extra credit.
func reviewInventory(frames []domain.TrainingReviewFrame) map[string][]string {
	result := map[string][]string{}
	for _, f := range frames {
		labels := []string{}
		seen := map[string]bool{}
		for _, a := range f.Annotations {
			if a.Decision == "accepted" {
				data, _ := json.Marshal(a.Box)
				key := a.ClassName + "/" + reviewHash(data)
				if !seen[key] {
					labels = append(labels, key)
					seen[key] = true
				}
			}
		}
		sort.Strings(labels)
		result[f.SourceSHA256] = labels
	}
	return result
}

func completedFrames(all []domain.TrainingReviewFrame) []domain.TrainingReviewFrame {
	result := []domain.TrainingReviewFrame{}
	for _, f := range all {
		if f.Status == "complete" {
			result = append(result, f)
		}
	}
	return result
}

func (deps ServerDeps) prepareTrainingReviewSnapshot(r *http.Request, model string, score bool) (domain.JSONMap, error) {
	s, ok := deps.Store.(trainingReviewStore)
	if !ok {
		return nil, errors.New("annotation reviews unavailable")
	}
	training, ok := deps.trainingWriteStore()
	if !ok {
		return nil, errors.New("training unavailable")
	}
	status, err := training.GetTrainingModelStatus(r.Context(), model)
	if err != nil {
		return nil, err
	}
	version, err := training.GetTrainingModelVersion(r.Context(), status.ActiveModelVersion)
	if err != nil {
		return nil, err
	}
	p := deps.principalFromRequest(r, "")
	frames, err := s.ListTrainingReviewFrames(r.Context(), model, p.UserID, 1001, 0)
	if err != nil {
		return nil, err
	}
	if len(frames) > 1000 {
		return nil, fmt.Errorf("%w: review-pool snapshots are limited to 1000 source frames", store.ErrInvalidTrainingReview)
	}
	completed := completedFrames(frames)
	params := domain.JSONMap{"frame_source": "local_directory", "review_active_version": version.VersionID}
	if score {
		completed = nil
		sources := map[string]string{}
		pixels := int64(0)
		for _, f := range frames {
			if !f.CanSuggest(version.VersionID) {
				continue
			}
			pixels += int64(f.Width) * int64(f.Height)
			if len(completed) == 16 || pixels > 100_000_000 {
				break
			}
			completed = append(completed, f)
			sources[f.FrameID] = fmt.Sprintf("%s/%d", f.SourceSHA256, f.Revision)
		}
		if len(completed) == 0 {
			return nil, store.Conflictf("no untouched drafts are waiting for suggestions")
		}
		params["purpose"] = "review_score"
		params["weights_uri"] = version.WeightsURI
		params["review_sources"] = sources
	} else {
		if len(completed) == 0 {
			return nil, fmt.Errorf("%w: complete a source frame before syncing this review pool", store.ErrInvalidTrainingReview)
		}
		params["_review_inventory"] = reviewInventory(completed)
		if err = attachHeldOut(r, training, model, params); err != nil {
			return nil, err
		}
	}
	manifest, err := reviewManifest(p.UserID, completed, score)
	if err != nil {
		return nil, err
	}
	params["review_pool_digest"] = reviewHash(manifest)
	root, err := deps.resolvedUploadRoot()
	if err != nil {
		return nil, err
	}
	dir, err := os.MkdirTemp(root, reviewSnapshotPrefix)
	if err != nil {
		return nil, err
	}
	success := false
	defer func() {
		if !success {
			_ = os.RemoveAll(dir)
		}
	}()
	var bytes int64
	for _, f := range completed {
		// Recheck eligibility at publication; a frame may have joined gold since
		// the page loaded. Never silently train on a reduced or stale source set.
		latest, e := s.GetTrainingReviewFrame(r.Context(), f.FrameID, model, p.UserID)
		if e != nil {
			return nil, e
		}
		if latest.Revision != f.Revision || latest.Status != f.Status {
			return nil, store.Conflictf("%s changed while the snapshot was prepared; try again", f.SourceName)
		}
		source, _, e := deps.openReviewSource(r.Context(), f.ResourceID, p)
		if e != nil {
			return nil, e
		}
		hash, e := reviewSourceHash(source)
		if e != nil {
			source.Close()
			return nil, e
		}
		if hash != f.SourceSHA256 {
			source.Close()
			return nil, errReviewSourceChanged(f)
		}
		if _, e = source.Seek(0, io.SeekStart); e != nil {
			source.Close()
			return nil, e
		}
		name := f.FrameID + ".JPG"
		dest, e := os.OpenFile(filepath.Join(dir, name), os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
		if e != nil {
			source.Close()
			return nil, e
		}
		copiedHash := sha256.New()
		n, copyErr := io.Copy(io.MultiWriter(dest, copiedHash), io.LimitReader(source, (64<<20)+1))
		bytes += n
		closeErr := dest.Close()
		source.Close()
		if copyErr != nil {
			return nil, copyErr
		}
		if closeErr != nil {
			return nil, closeErr
		}
		if n > 64<<20 || hex.EncodeToString(copiedHash.Sum(nil)) != f.SourceSHA256 {
			return nil, errReviewSourceChanged(f)
		}
		if bytes > 2<<30 {
			return nil, fmt.Errorf("%w: review snapshot exceeds 2 GB", store.ErrInvalidTrainingReview)
		}
		if score {
			continue
		}
		labels, e := trainingReviewXML(f)
		if e != nil {
			return nil, e
		}
		if e = os.WriteFile(filepath.Join(dir, name+".xml"), labels, 0600); e != nil {
			return nil, e
		}
	}
	if err = os.WriteFile(filepath.Join(dir, "review-manifest.json"), manifest, 0600); err != nil {
		return nil, err
	}
	success = true
	params["frame_source_dir"] = dir
	return params, nil
}

func attachHeldOut(r *http.Request, s trainingWriteStore, model string, params domain.JSONMap) error {
	gold, err := s.GetCurrentTrainingGoldSet(r.Context(), model)
	if errors.Is(err, store.ErrNotFound) {
		return nil
	}
	if err != nil {
		return err
	}
	params["gold_content_hash"] = gold.ContentHash
	held := []domain.JSONMap{}
	for offset := 0; ; {
		items, err := s.ListTrainingGoldItems(r.Context(), gold.GoldSetID, 200, offset)
		if err != nil {
			return err
		}
		if len(items) == 0 {
			break
		}
		offset += len(items)
		for _, it := range items {
			if it.Slice != "held_out_test" {
				continue
			}
			held = append(held, domain.JSONMap{"content_sha256": it.ContentSHA256, "phash": it.Phash, "footprint_geom": domain.JSONMap{"center_lat": it.FootprintGeom["center_lat"], "center_lon": it.FootprintGeom["center_lon"]}, "frame_stem": it.SourceRef["frame_stem"]})
		}
	}
	params["held_out_sources"] = held
	return nil
}
