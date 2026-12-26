package httpapi

import (
	"fmt"
	"slices"
	"strings"
	"testing"
)

// lensTestList is a list with these paths. Each file is as large as its number in the order of the paths.
func lensTestList(paths ...string) lensList {
	paths = slices.Sorted(slices.Values(paths))
	entries := make([]string, len(paths))
	for number, path := range paths {
		entries[number] = fmt.Sprintf(`{"path":%q,"sha256":"%064d","size_bytes":%d}`, path, number, number)
	}
	return lensList(`{"entries":[` + strings.Join(entries, ",") + `],"schema":"` + treeManifestSchema + `"}`)
}

func TestLensFindsEveryFileInItsList(t *testing.T) {
	paths := []string{
		".zattrs", ".zgroup", "0-1", "0.1", "0/.zarray", "0/0", "0/0.0", "0/1/0", "0/1/10", "0/1/2", "01", "A/1/0/0",
		"A/10/0/0", "a", "zarr.json", strings.Repeat("long/", 200) + "0",
	}
	for count := range len(paths) + 1 {
		some := slices.Sorted(slices.Values(paths[:count]))
		list := lensTestList(some...)
		for number, path := range some {
			if size, ok := list.size(path); !ok || size != int64(number) || !list.has(path) {
				t.Errorf("%d files: %.40s has size %d, %v, want %d", count, path, size, ok, number)
			}
		}
		for _, path := range append(paths[count:], "", "/", "0", "0/", "0/1", "0/1/", "0/1/1", "A/1/", "A/2/", "B/", "~", `"`) {
			want := strings.HasSuffix(path, "/") &&
				slices.ContainsFunc(some, func(file string) bool { return strings.HasPrefix(file, path) })
			if list.has(path) != want {
				t.Errorf("%d files: %.40q is there: %v, want %v", count, path, !want, want)
			}
			if _, ok := list.size(path); ok {
				t.Errorf("%d files: %.40q has a size", count, path)
			}
		}
	}
}

func TestLensTellsFoldersWithFoldersFromThoseWithFiles(t *testing.T) {
	list := lensTestList("A/1/.zattrs", "A/1/.zgroup", "A/10/.zattrs", "A/10/0/.zattrs", "A/2/0/c/0", "A/3")
	for path, want := range map[string]bool{"A": true, "A/1": false, "A/10": true, "A/2": true, "A/3": false, "A/4": false} {
		if got := list.hasFolders(path); got != want {
			t.Errorf("%s has folders: %v, want %v", path, got, want)
		}
	}
}

func BenchmarkLensFindsAFileInAList(b *testing.B) {
	for _, count := range []int{10_000, 1_000_000} {
		paths := make([]string, count)
		for number := range paths {
			paths[number] = fmt.Sprintf("A/%d/0/%d/0/%d", number>>12, number>>6&63, number&63)
		}
		list := lensTestList(paths...)
		b.Run(fmt.Sprint(count), func(b *testing.B) {
			for number := 0; b.Loop(); number++ {
				if !list.has(paths[number*7919%count]) {
					b.Fatal(paths[number*7919%count])
				}
			}
		})
	}
}
