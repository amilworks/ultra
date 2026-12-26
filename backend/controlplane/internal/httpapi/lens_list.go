package httpapi

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"strconv"
	"strings"
)

// lensList is the list of all files in a store as it was written at upload: compact JSON with sorted
// keys, and with the entries in the order of their paths. No path in it needs an escape. A store may have
// a million files, and each part of it that is sent is looked up, so the text is searched by halves.
type lensList []byte

// lensListEntry is how every entry begins. A path has no quotes, so this stands nowhere else.
const lensListEntry = `{"path":"`

// path is the path of the entry that the text begins with, or "" after the last one.
func (list lensList) path() string {
	rest, ok := bytes.CutPrefix(list, []byte(lensListEntry))
	if !ok {
		return ""
	}
	return string(rest[:max(bytes.IndexByte(rest, '"'), 0)])
}

// next is the text from the entry after the first on.
func (list lensList) next() lensList {
	if at := bytes.Index(list[1:], []byte(lensListEntry)); at >= 0 {
		return list[1+at:]
	}
	return nil
}

// from is the text from the first entry on that does not stand before a path.
func (list lensList) from(path string) lensList {
	entry := []byte(lensListEntry)
	low := max(bytes.Index(list, entry), 0)
	high := len(list)
	for low < high {
		middle := low + (high-low)/2
		start := low + max(bytes.LastIndex(list[low:min(middle+len(entry), high)], entry), 0)
		if list[start:].path() >= path {
			high = start
		} else if rest := list[start:high].next(); rest != nil {
			low = high - len(rest)
		} else {
			low = high
		}
	}
	return list[low:]
}

// has says whether there is an entry for a path, or below one that ends in "/".
func (list lensList) has(path string) bool {
	found := list.from(path).path()
	return found == path && path != "" || strings.HasSuffix(path, "/") && strings.HasPrefix(found, path)
}

// size is how large a file was when it was uploaded.
func (list lensList) size(path string) (int64, bool) {
	entry := list.from(path)
	rest, ok := bytes.CutPrefix(entry, []byte(lensListEntry+path+`","sha256":"`))
	if !ok || len(rest) < hex.EncodedLen(sha256.Size) {
		return 0, false
	}
	rest, ok = bytes.CutPrefix(rest[hex.EncodedLen(sha256.Size):], []byte(`","size_bytes":`))
	number, _, closed := bytes.Cut(rest, []byte("}"))
	size, err := strconv.ParseInt(string(number), 10, 64)
	return size, ok && closed && err == nil
}

// hasFolders says whether a folder has others in it, and not only files.
func (list lensList) hasFolders(path string) bool {
	path += "/"
	for rest := list.from(path); ; rest = rest.next() {
		name, ok := strings.CutPrefix(rest.path(), path)
		if !ok {
			return false
		}
		if strings.Contains(name, "/") {
			return true
		}
	}
}
