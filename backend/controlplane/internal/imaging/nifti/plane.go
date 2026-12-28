package nifti

import (
	"image"
	"math"
)

// Plane is a picture's worth of voxels.
type Plane struct {
	Width, Height int
	form          Geometry
	voxels        []byte // as they are in the file
}

// PlaneSize gives the size of a plane across an axis. Planes across x and y have z from top to bottom.
func (g Geometry) PlaneSize(axis string) (width, height int) {
	switch axis {
	case "x":
		return g.Height, g.Depth
	case "y":
		return g.Width, g.Depth
	default:
		return g.Width, g.Height
	}
}

func (p Plane) row(y int, codes []float64) []float64 {
	size := p.Width * p.form.BytesPerVoxel
	return p.form.decode(p.voxels[y*size:][:size], codes)
}

// Range is the range of the codes in the plane.
func (p Plane) Range() Range {
	var found Range
	codes := make([]float64, p.Width)
	for y := range p.Height {
		found.add(p.row(y, codes))
	}
	return found
}

func (g Geometry) physical(code float64) float64 { return g.SclSlope*code + g.SclInter }

// Physical turns a range of codes into physical units. With a negative slope the highest code is the lowest value.
func (g Geometry) Physical(codes Range) Range {
	low, high := g.physical(codes.Min), g.physical(codes.Max)
	return Range{Min: min(low, high), Max: max(low, high)}
}

// Draw shows the physical values from black at the lower end of the window to white at its upper end.
func (p Plane) Draw(window Range, gamma float64, negative bool) *image.Gray {
	picture := image.NewGray(image.Rect(0, 0, p.Width, p.Height))
	codes := make([]float64, p.Width)
	for y := range p.Height {
		pixels := picture.Pix[y*picture.Stride:]
		for x, code := range p.row(y, codes) {
			gray := (p.form.physical(code) - window.Min) / (window.Max - window.Min)
			if !(gray > 0) { // or no number, which a voxel can be, and which 0/0 is in a volume of one value
				gray = 0
			}
			gray = min(gray, 1)
			if gamma != 1 {
				gray = math.Pow(gray, 1/gamma)
			}
			pixels[x] = uint8(math.Round(gray * 255))
			if negative {
				pixels[x] = 255 - pixels[x]
			}
		}
	}
	return picture
}
