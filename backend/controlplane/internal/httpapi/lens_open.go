package httpapi

import (
	"errors"
	"io/fs"
	"os"
	"strings"
	"syscall"
)

// openLensDirectory and openLensFile are the only ways the engine reaches a stored file.
// They go down name by name and refuse links, because os.Root alone follows those that
// stay inside it.
func openLensDirectory(from *os.Root, path string) (*os.Root, error) {
	directory := from
	for name := range strings.SplitSeq(path, "/") {
		next, err := openLensSubdirectory(directory, name)
		if directory != from {
			_ = directory.Close()
		}
		if err != nil {
			return nil, err
		}
		directory = next
	}
	return directory, nil
}

func openLensSubdirectory(parent *os.Root, name string) (*os.Root, error) {
	entry, err := lensEntry(parent, name)
	if err != nil {
		return nil, err
	}
	if !entry.IsDir() {
		return nil, fs.ErrNotExist
	}
	directory, err := parent.OpenRoot(name)
	if err != nil {
		return nil, err
	}
	opened, err := directory.Stat(".")
	if err != nil || !os.SameFile(entry, opened) {
		_ = directory.Close()
		return nil, errors.New("a stored directory changed while it was opened")
	}
	return directory, nil
}

func openLensFile(from *os.Root, path string) (*os.File, fs.FileInfo, error) {
	directory, name := from, path
	if cut := strings.LastIndexByte(path, '/'); cut >= 0 {
		parent, err := openLensDirectory(from, path[:cut])
		if err != nil {
			return nil, nil, err
		}
		defer parent.Close()
		directory, name = parent, path[cut+1:]
	}
	entry, err := lensEntry(directory, name)
	if err != nil {
		return nil, nil, err
	}
	if !entry.Mode().IsRegular() {
		return nil, nil, fs.ErrNotExist
	}
	file, err := directory.OpenFile(name, os.O_RDONLY|syscall.O_NOFOLLOW, 0)
	if err != nil {
		return nil, nil, err
	}
	opened, err := file.Stat()
	if err != nil || !os.SameFile(entry, opened) {
		_ = file.Close()
		return nil, nil, errors.New("a stored file changed while it was opened")
	}
	return file, opened, nil
}

// lensEntry looks a name up without following it. A name longer than the file system
// allows is not there.
func lensEntry(directory *os.Root, name string) (fs.FileInfo, error) {
	entry, err := directory.Lstat(name)
	if errors.Is(err, syscall.ENAMETOOLONG) {
		return nil, fs.ErrNotExist
	}
	if err != nil {
		return nil, err
	}
	if entry.Mode()&fs.ModeSymlink != 0 {
		return nil, errLensPath
	}
	return entry, nil
}
