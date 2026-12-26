package httpapi

import (
	"context"
	"sync"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/hdf5/pictures"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/microscope"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/tiff"
	"golang.org/x/sync/semaphore"
	"golang.org/x/sync/singleflight"
)

const (
	// lensLayoutPlanes is of how many planes the places are kept, in all files of a kind together. Each
	// takes up to 300 bytes. A file counts as lensFilePlanes more, for what else is known of it.
	// The one used last always stays; it can have a million planes.
	lensLayoutPlanes = 1 << 20
	lensFilePlanes   = 256
	// lensLayoutsAtOnce is how many files are gone through at the same time. Together they can
	// need so many times what one of a million planes does.
	lensLayoutsAtOnce = 4
)

// lensLayouts has what was found out about the files of a kind that were read last.
type lensLayouts[File any] struct {
	// planes says of how many planes the places are in it.
	planes func(*File) int64

	mu   sync.Mutex
	kept []lensLayout[File] // The one used last is the first.
	// reading are the files that somebody goes through at the moment.
	reading singleflight.Group
	slots   *semaphore.Weighted
}

type lensLayout[File any] struct {
	version string
	content *File
	planes  int64
}

func newLensLayouts[File any](planes func(*File) int64) *lensLayouts[File] {
	return &lensLayouts[File]{planes: planes, slots: semaphore.NewWeighted(lensLayoutsAtOnce)}
}

func lensTIFFPlanes(content *tiff.File) (planes int64) {
	for _, picture := range content.Pictures {
		planes += picture.Size[0] * picture.Size[1] * picture.Size[2] * int64(len(picture.Levels))
	}
	return planes
}

// lensPictureList is what is kept of a file that can have thousands of pictures: each as its reader knows it, and as
// the engine describes it. To describe them all again for every chunk would take longer than to read the
// chunk. Many requests use the same list, so nobody changes anything in it.
type lensPictureList[Picture any] struct {
	inFile   []*Picture
	pictures []*lensPicture
	// refusal is why the file is not shown. Then there are no pictures.
	refusal error
}

func (list *lensPictureList[Picture]) add(inFile *Picture, picture *lensPicture) {
	list.inFile, list.pictures = append(list.inFile, inFile), append(list.pictures, picture)
}

// lensAsPlanes counts 256 bytes as one plane. What is known of any picture takes about four of them.
func lensAsPlanes(bytes int64) int64 { return 4 + bytes/256 }

// lensMicroscopePlanes counts the pieces of planes, because each of them has a place of its own.
func lensMicroscopePlanes(list *lensPictureList[microscope.Picture]) (planes int64) {
	for i, picture := range list.pictures {
		planes += list.inFile[i].Pieces() + lensAsPlanes(picture.weight())
	}
	return planes
}

func lensArraysPlanes(list *lensPictureList[pictures.Picture]) (planes int64) {
	for i, picture := range list.pictures {
		planes += lensAsPlanes(list.inFile[i].Memory() + picture.weight())
	}
	return planes
}

func lensOpenArrayPlanes(array *pictures.Array) int64 { return lensAsPlanes(array.Memory()) }

// find returns what is known about a file, or reads it. To go through thousands of planes takes a
// while, and every chunk needs what is found there. So one does it for all who ask at the same
// time, and ends it even if nobody waits any more: the next request needs it again. A small picture
// needs it once. It is not kept for a list, because one with long series would push out what belongs to
// the files that people look at.
func (layouts *lensLayouts[File]) find(
	ctx context.Context, version string, isForList bool, read func(context.Context) (*File, error),
) (*File, error) {
	if content := layouts.get(version); content != nil {
		return content, nil
	}
	found, err, _ := layouts.reading.Do(version, func() (any, error) {
		if content := layouts.get(version); content != nil {
			return content, nil // Somebody has finished in between.
		}
		ctx, cancel := context.WithTimeout(context.WithoutCancel(ctx), lensLongestWork)
		defer cancel()
		if err := layouts.slots.Acquire(ctx, 1); err != nil {
			return nil, err
		}
		defer layouts.slots.Release(1)
		var content *File
		err := lensRecovered(ctx, func() (err error) {
			content, err = read(ctx)
			return err
		})
		if err == nil && !isForList {
			layouts.put(version, content)
		}
		return content, err
	})
	if err == nil {
		err = ctx.Err()
	}
	if err != nil {
		return nil, err
	}
	return found.(*File), nil
}

func (layouts *lensLayouts[File]) get(version string) *File {
	layouts.mu.Lock()
	defer layouts.mu.Unlock()
	for i, layout := range layouts.kept {
		if layout.version == version {
			copy(layouts.kept[1:], layouts.kept[:i])
			layouts.kept[0] = layout
			return layout.content
		}
	}
	return nil
}

func (layouts *lensLayouts[File]) put(version string, content *File) {
	planes := lensFilePlanes + layouts.planes(content)
	layouts.mu.Lock()
	defer layouts.mu.Unlock()
	kept := []lensLayout[File]{{version, content, planes}}
	for _, layout := range layouts.kept {
		if layout.version == version {
			continue
		}
		if planes += layout.planes; planes > lensLayoutPlanes {
			break
		}
		kept = append(kept, layout)
	}
	layouts.kept = kept
}
