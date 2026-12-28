package rasterhead

import (
	"bytes"
	"encoding/base64"
	"encoding/binary"
	"hash/crc32"
	"image"
	"image/color"
	"image/gif"
	"image/jpeg"
	"image/png"
	"os"
	"path/filepath"
	"testing"

	"golang.org/x/image/bmp"
)

// The smallest WebP pictures, one with and one without loss: 1 × 1 pixel.
const (
	lossyWebP    = "UklGRiIAAABXRUJQVlA4IBYAAAAwAQCdASoBAAEADsD+JaQAA3AAAAAA"
	losslessWebP = "UklGRhoAAABXRUJQVlA4TA0AAAAvAAAAEAcQERGIiP4HAA=="
)

func read(t *testing.T, folder string, content []byte) (image.Config, string, error) {
	t.Helper()
	path := filepath.Join(folder, "picture")
	if err := os.WriteFile(path, content, 0o600); err != nil {
		t.Fatal(err)
	}
	file, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = file.Close() }()
	config, format, err := Read(file)
	if (err == nil) != (Check(path) == nil) {
		t.Errorf("Read and Check do not agree: %v", err)
	}
	return config, format, err
}

func TestReadFindsTheSizeOfAWholePicture(t *testing.T) {
	t.Parallel()
	folder := t.TempDir()
	picture := image.NewPaletted(image.Rect(0, 0, 21, 13), color.Palette{color.Black, color.White})
	encoded := func(encode func(*bytes.Buffer) error) []byte {
		var file bytes.Buffer
		if err := encode(&file); err != nil {
			t.Fatal(err)
		}
		return file.Bytes()
	}
	decoded := func(text string) []byte {
		file, err := base64.StdEncoding.DecodeString(text)
		if err != nil {
			t.Fatal(err)
		}
		return file
	}
	for name, test := range map[string]struct {
		file          []byte
		width, height int
		format        string
	}{
		"PNG":           {encoded(func(file *bytes.Buffer) error { return png.Encode(file, picture) }), 21, 13, "png"},
		"JPEG":          {encoded(func(file *bytes.Buffer) error { return jpeg.Encode(file, picture, nil) }), 21, 13, "jpeg"},
		"GIF":           {encoded(func(file *bytes.Buffer) error { return gif.Encode(file, picture, nil) }), 21, 13, "gif"},
		"BMP":           {encoded(func(file *bytes.Buffer) error { return bmp.Encode(file, picture) }), 21, 13, "bmp"},
		"lossy WebP":    {decoded(lossyWebP), 1, 1, "webp"},
		"lossless WebP": {decoded(losslessWebP), 1, 1, "webp"},
	} {
		if config, format, err := read(t, folder, test.file); err != nil || config.Width != test.width || config.Height != test.height || format != test.format {
			t.Errorf("%s: %d × %d %q, error %v", name, config.Width, config.Height, format, err)
		}
		for length := range test.file {
			if _, _, err := read(t, folder, test.file[:length]); err == nil {
				t.Errorf("%s: %d of %d bytes were taken for a whole picture", name, length, len(test.file))
			}
		}
	}
}

func TestReadRefusesPicturesThatAreTooLarge(t *testing.T) {
	t.Parallel()
	folder := t.TempDir()
	var file bytes.Buffer
	if err := png.Encode(&file, image.NewGray(image.Rect(0, 0, 1, 1))); err != nil {
		t.Fatal(err)
	}
	for _, test := range []struct {
		width, height uint32
		refuse        bool
	}{
		{8000, 4000, false},
		{8000, 4001, true},
		{maxAxis, 1, false},
		{1, maxAxis + 1, true},
		{1 << 31, 1 << 31, true},
	} {
		// The size is in the first chunk, which begins at 8 and ends with its checksum.
		content := bytes.Clone(file.Bytes())
		binary.BigEndian.PutUint32(content[16:], test.width)
		binary.BigEndian.PutUint32(content[20:], test.height)
		binary.BigEndian.PutUint32(content[29:], crc32.ChecksumIEEE(content[12:29]))
		if _, _, err := read(t, folder, content); (err != nil) != test.refuse {
			t.Errorf("%d × %d: error %v", test.width, test.height, err)
		}
	}
}
