package httpapi

import (
	"image"
	"image/color"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/imaging/tiffmeta"
)

// uprightPhoto turns a photo as it was seen, like a browser does. EXIF numbers the ways to hold a camera from 1, which
// is upright, to 8.
func uprightPhoto(photo image.Image, path string) image.Image {
	orientation, _ := tiffmeta.EXIF(path, "image/jpeg")["orientation"].(float64)
	if orientation < 2 || orientation > 8 {
		return photo
	}
	return turnedPhoto{Image: photo, orientation: int(orientation)}
}

type turnedPhoto struct {
	image.Image
	orientation int
}

func (photo turnedPhoto) Bounds() image.Rectangle {
	size := photo.Image.Bounds().Size()
	if photo.orientation >= 5 { // the rows of the file are seen as columns
		size.X, size.Y = size.Y, size.X
	}
	return image.Rectangle{Max: size}
}

func (photo turnedPhoto) At(x, y int) color.Color {
	stored := photo.Image.Bounds()
	right, bottom := stored.Dx()-1, stored.Dy()-1
	switch photo.orientation {
	case 2:
		x = right - x
	case 3:
		x, y = right-x, bottom-y
	case 4:
		y = bottom - y
	case 5:
		x, y = y, x
	case 6:
		x, y = y, bottom-x
	case 7:
		x, y = right-y, bottom-x
	case 8:
		x, y = right-y, x
	}
	return photo.Image.At(stored.Min.X+x, stored.Min.Y+y)
}
