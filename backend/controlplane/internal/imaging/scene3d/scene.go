// Package scene3d recognizes Gaussian-splat, point-cloud and COLMAP scenes with a
// bounded look at the file: a 64 KiB header sniff plus os.Stat, or the central
// directory of an archive. The real files are 3.4 GB with 14.5M splats.
//
// Property offsets are ALWAYS derived from the PLY header. The two measured
// reference files disagree with the canonical layout — Postshot omits nx/ny/nz
// and writes a 236-byte stride where INRIA's writer writes 248 — so a hardcoded
// layout silently misreads every field.
//
// A COLMAP reconstruction is the third species and it is not a file at all: it
// is a DIRECTORY (or a zip of one) holding cameras/images/points3D. Recognition
// is structural — the model's member NAMES, at the four roots COLMAP itself
// writes — and never parses a record. It cannot: an images.bin record carries a
// NUL-terminated name of arbitrary length followed by a variable number of
// 24-byte 2D observations, so there is no stride and no way to reach image N
// without walking 0..N-1 (1000 images x 8000 keypoints is ~192 MB of
// observations we would read only to throw away). The derive job does that work
// once, off the request path.
package scene3d

import (
	"errors"
	"strings"
)

// Info is the viewer-facing summary of a scene: the container format plus, for
// PLY, the header facts and, for COLMAP, the model layout.
type Info struct {
	Format    string // "ply" | "colmap" | "reconstruction_bundle"
	Kind      string // "splat" | "pointcloud" | "colmap" | "reconstruction" | "unknown"
	Ply       Ply
	HasPly    bool
	Colmap    Colmap
	HasColmap bool
	// UnsupportedReason is non-empty only for a named Scene3D container whose
	// schema Lens can identify but cannot decode without scientific ambiguity.
	// Such a file must stay on the Scene3D path so it never falls through to the
	// image service or a worker that will reject it later.
	UnsupportedReason string
}

// Peek classifies a resource, known by its name and its path, as a 3D scene. A
// named PLY stays on this path even when its schema is unsupported, so Lens can
// show the precise format failure instead of handing the file to the image service
// or drawing an empty canvas.
//
// A COLMAP reconstruction carries no name signal, so it is probed structurally
// once the name has proven to be none of the single-file containers. That order
// matters twice over: it keeps the per-request cost of every ordinary resource
// at one os.Stat plus (for a regular file) a 4-byte magic read, and it means a
// COLMAP DIRECTORY is classified here, so a directory of camera poses is never
// handed to an imaging engine or queued for an imgcnv pyramid transcode.
func Peek(name, path string) (Info, bool) {
	if !strings.HasSuffix(strings.ToLower(strings.TrimSpace(name)), ".ply") {
		if colmap, isColmap := peekColmap(path); isColmap {
			if colmap.Variant == "bundle" {
				return Info{
					Format: "reconstruction_bundle", Kind: "reconstruction",
					Colmap: colmap, HasColmap: true,
				}, true
			}
			return Info{Format: "colmap", Kind: "colmap", Colmap: colmap, HasColmap: true}, true
		}
		return Info{}, false
	}
	ply, err := peekPly(path)
	if err != nil {
		return Info{
			Format:            "ply",
			Kind:              "unknown",
			UnsupportedReason: unsupportedReason(err),
		}, true
	}
	return Info{Format: "ply", Kind: ply.Species, Ply: ply, HasPly: true}, true
}

func unsupportedReason(err error) string {
	switch {
	case errors.Is(err, errPlyASCII):
		return errPlyASCII.Error() + "."
	case errors.Is(err, errPlyIncompleteSplat):
		return "The PLY declares Gaussian-splat properties but its schema is incomplete; export x/y/z, f_dc_0..2, opacity, scale_0..2, and rot_0..3."
	default:
		return "This PLY header or payload cannot be addressed safely by Lens."
	}
}
