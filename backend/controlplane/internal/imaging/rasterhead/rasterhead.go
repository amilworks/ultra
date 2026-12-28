// Package rasterhead finds the size of a PNG, JPEG, GIF, BMP or WebP picture in the structure of its file, without
// decoding a pixel. It refuses files that are cut off, and pictures that are too large to be decoded for a thumbnail.
package rasterhead

import (
	"bytes"
	"errors"
	"fmt"
	"image"
	"io"
	"math"
	"os"
)

const (
	MaxFileBytes = int64(32 << 20)

	maxPixels      = int64(32_000_000)
	maxAxis        = 32_768
	maxHeaderBytes = int64(256 << 10)
	maxChunks      = 1_024
)

// Read returns the size of a picture and the name of its format, as package image names it.
func Read(file *os.File) (image.Config, string, error) {
	info, err := file.Stat()
	if err != nil {
		return image.Config{}, "", err
	}
	if !info.Mode().IsRegular() || info.Size() <= 0 || info.Size() > MaxFileBytes {
		return image.Config{}, "", errors.New("raster thumbnail source exceeds the 32 MiB input limit")
	}
	width, height, format, err := pictureSize(file, info.Size())
	if err != nil {
		return image.Config{}, "", fmt.Errorf("raster thumbnail header could not be validated: %w", err)
	}
	if width <= 0 || height <= 0 || width > maxAxis || height > maxAxis {
		return image.Config{}, "", errors.New("raster thumbnail dimensions are invalid")
	}
	if int64(width)*int64(height) > maxPixels {
		return image.Config{}, "", errors.New("raster thumbnail exceeds the 32 megapixel limit")
	}
	return image.Config{Width: width, Height: height}, format, nil
}

// Check fails for a file that Read refuses.
func Check(path string) error {
	file, err := os.Open(path)
	if err != nil {
		return err
	}
	defer func() { _ = file.Close() }()
	_, _, err = Read(file)
	return err
}

func pictureSize(file *os.File, size int64) (int, int, string, error) {
	prefixSize := int(min(size, int64(12)))
	prefix := make([]byte, prefixSize)
	if _, err := file.ReadAt(prefix, 0); err != nil && !errors.Is(err, io.EOF) {
		return 0, 0, "", err
	}
	switch {
	case len(prefix) >= 8 && bytes.Equal(prefix[:8], []byte("\x89PNG\r\n\x1a\n")):
		width, height, err := pngSize(file, size)
		return width, height, "png", err
	case len(prefix) >= 2 && prefix[0] == 0xff && prefix[1] == 0xd8:
		width, height, err := jpegSize(file, size)
		return width, height, "jpeg", err
	case len(prefix) >= 6 && (string(prefix[:6]) == "GIF87a" || string(prefix[:6]) == "GIF89a"):
		width, height, err := gifSize(file, size)
		return width, height, "gif", err
	case len(prefix) >= 2 && string(prefix[:2]) == "BM":
		width, height, err := bmpSize(file, size)
		return width, height, "bmp", err
	case len(prefix) >= 12 && string(prefix[:4]) == "RIFF" && string(prefix[8:12]) == "WEBP":
		width, height, err := webpSize(file, size)
		return width, height, "webp", err
	default:
		return 0, 0, "", errors.New("unsupported raster thumbnail format")
	}
}

func readAt(file *os.File, offset int64, body []byte) error {
	if offset < 0 || int64(len(body)) > math.MaxInt64-offset {
		return errors.New("raster thumbnail header offset overflows")
	}
	if _, err := file.ReadAt(body, offset); err != nil {
		if errors.Is(err, io.EOF) {
			return io.ErrUnexpectedEOF
		}
		return err
	}
	return nil
}
