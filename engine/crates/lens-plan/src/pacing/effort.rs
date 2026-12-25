//! How the work for an exact picture is spread over its pixels, and how it is cut into pieces.

use std::f64::consts::GOLDEN_RATIO;

use lens_core::glam::{DVec2, DVec3, UVec2};

use crate::frame::{Pass, PassKind, Rect, VolumePass};

/// Bands that a picture is divided into, at most, and columns.
const BANDS: u32 = 48;
const COLUMNS: u32 = 64;
/// A GPU gives blocks of so many rows and columns to its parts, each of which works on several,
/// and all of them should have something to do: 8 rows here and there are done in a third of the
/// time of 32 rows one below the other. So a piece is made of stretches of a few rows, in blocks
/// that are far from each other. That also makes it a fair sample of the whole picture, wherever
/// there is something to see.
pub(super) const BLOCK: u32 = 32;
const ROWS: u32 = 8;
/// So many stretches are a fair sample.
const FAIR: f64 = 8.0;
/// The work for a pixel beside the data, compared with the longest ray.
const LEAST: f64 = 0.001;

/// A piece of a picture.
#[derive(Clone, Debug)]
pub(super) struct Piece {
    /// Stretches, and at both ends perhaps parts of one.
    pub(super) rects: Vec<Rect>,
    /// The share of the work.
    pub(super) share: f64,
    /// Where the next piece begins, or `None` if there is nothing left.
    pub(super) next: Option<UVec2>,
}

/// Shares of the work. A ray through the middle of a volume takes much longer than one that
/// touches a corner, so that pieces of the same size would be very unequal.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Effort {
    size: UVec2,
    /// Pixels of a stretch, except at the far edges, and the upper left corners of all of them
    /// in the order in which they are drawn.
    stretch: UVec2,
    corners: Vec<UVec2>,
    /// Pixels of a cell, except at the far edges. A stretch is one or more of them wide.
    cell: UVec2,
    /// The share of each cell, band by band. All of them add up to 1.
    cells: Vec<f64>,
}

impl Effort {
    /// A piece is going to carry about this share.
    pub(super) fn of(pass: &Pass, share: f64, is_software: bool) -> Self {
        let size = pass.rect.size.max(UVec2::ONE);
        let rows = match &pass.kind {
            // Without a graphics card, the rows of a block are shared out among the processors:
            // 8 rows take as long as all of them. And several rays per pixel have more rows of
            // their own.
            PassKind::Volume(volume) if !is_software && volume.rays_per_pixel <= 1 => ROWS,
            _ => BLOCK,
        };
        let look = |at: DVec2| match &pass.kind {
            PassKind::Volume(volume) => length(volume, at),
            PassKind::Plane(plane) => {
                let rect = plane.base.covered(size);
                let at = at.as_uvec2();
                let inside = at.cmpge(rect.min).all() && at.cmplt(rect.min + rect.size).all();
                f64::from(u8::from(inside))
            }
        };
        Self::new(size, rows, share, look)
    }

    /// `look` tells how much work there is around a pixel, in any unit.
    fn new(size: UVec2, rows: u32, share: f64, look: impl Fn(DVec2) -> f64) -> Self {
        let cell = UVec2::new(size.x.div_ceil(COLUMNS), size.y.div_ceil(BANDS));
        let mut cells = Vec::new();
        for y in (0..size.y).step_by(cell.y as usize) {
            for x in (0..size.x).step_by(cell.x as usize) {
                let min = UVec2::new(x, y);
                let pixels = cell.min(size - min).as_dvec2();
                cells.push((look(min.as_dvec2() + pixels / 2.0), pixels.element_product()));
            }
        }
        let longest = cells.iter().map(|(work, _)| *work).fold(1e-30, f64::max);
        let works = cells.iter().map(|(work, pixels)| (work / longest + LEAST) * pixels);
        let whole: f64 = works.clone().sum();
        let cells = works.map(|work| work / whole).collect();
        // As wide as the picture, unless a piece would have too few of them then.
        let mut width = cell.x * COLUMNS;
        let count = |width| f64::from(size.y.div_ceil(rows) * size.x.div_ceil(width));
        while width / 2 >= BLOCK.max(cell.x) && share * count(width) < FAIR {
            width /= 2;
        }
        let stretch = UVec2::new(width, rows);
        let blocks = spread(size.x.div_ceil(width), size.y.div_ceil(BLOCK));
        let corners = |top| {
            blocks.iter().map(move |block| *block * UVec2::new(width, BLOCK) + UVec2::new(0, top))
        };
        let corners = (0..BLOCK).step_by(rows as usize).flat_map(corners);
        let corners = corners.filter(|corner| corner.y < size.y).collect();
        Self { size, stretch, corners, cell, cells }
    }

    /// The next piece, which carries about this share of the work. `from` is where it begins: the
    /// column in a stretch, and the number of the stretch.
    pub(super) fn piece(&self, from: UVec2, share: f64) -> Piece {
        let (mut at, mut rects, mut carried) = (from, Vec::<Rect>::new(), 0.0);
        while let Some(corner) = self.corners.get(at.y as usize) {
            let min = UVec2::new(corner.x + at.x, corner.y);
            let size = UVec2::new(self.cell.x, self.stretch.y).min(self.size - min);
            let more = self.share_of(min, min + size);
            // One cell at least, and others as long as half of them fits.
            if !rects.is_empty() && carried + more / 2.0 > share {
                break;
            }
            carried += more;
            match rects.last_mut().filter(|_| at.x > 0) {
                Some(rect) => rect.size.x += size.x,
                None => rects.push(Rect { min, size }),
            }
            at.x += size.x;
            if at.x == self.stretch.x || min.x + size.x == self.size.x {
                at = UVec2::new(0, at.y + 1);
            }
        }
        let next = ((at.y as usize) < self.corners.len()).then_some(at);
        Piece { rects, share: carried, next }
    }

    /// The share of the work between two corners.
    fn share_of(&self, min: UVec2, max: UVec2) -> f64 {
        let columns = self.size.x.div_ceil(self.cell.x);
        let (first, end) = (min / self.cell, (max + self.cell - 1) / self.cell);
        let mut share = 0.0;
        for y in first.y..end.y {
            for x in first.x..end.x {
                let corner = UVec2::new(x, y) * self.cell;
                let whole = self.cell.min(self.size - corner);
                let part = max.min(corner + whole) - min.max(corner);
                let part = (part.as_dvec2() / whole.as_dvec2()).element_product();
                share += part * self.cells.get((y * columns + x) as usize).copied().unwrap_or(0.0);
            }
        }
        share
    }
}

/// The places in a table, in an order in which any few neighbours are spread over all of it.
/// Multiples of the golden section do that for the rows, and those of another number that goes
/// well with it for the columns.
fn spread(columns: u32, rows: u32) -> Vec<UVec2> {
    let rank = |place: &UVec2| {
        (f64::from(place.y) * GOLDEN_RATIO + f64::from(place.x) * 3_f64.sqrt()).fract()
    };
    let mut places: Vec<UVec2> =
        (0..rows).flat_map(|y| (0..columns).map(move |x| UVec2::new(x, y))).collect();
    places.sort_unstable_by(|a, b| rank(a).total_cmp(&rank(b)));
    places
}

/// The length of the ray at a place inside the box, in any unit.
pub(super) fn length(volume: &VolumePass, at: DVec2) -> f64 {
    let (origin, direction) = volume.rays.at(at);
    let (mut enter, mut leave) =
        (if volume.from_eye { 0.0 } else { f64::NEG_INFINITY }, f64::INFINITY);
    for i in 0..3 {
        let to = |face: DVec3| (face[i] - origin[i]) / direction[i];
        let (a, b) = (to(volume.low), to(volume.high));
        // `max` and `min` take the other value for a ray that runs within a face.
        enter = enter.max(a.min(b));
        leave = leave.min(a.max(b));
    }
    let length = (leave - enter) * direction.length();
    if length.is_finite() { length.max(0.0) } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use lens_core::glam::uvec2;
    use proptest::prelude::*;

    use super::*;

    /// All pieces of a picture that carry this share each.
    fn pieces(effort: &Effort, share: f64) -> Vec<Piece> {
        let next = |piece: &Piece| Some(effort.piece(piece.next?, share));
        std::iter::successors(Some(effort.piece(UVec2::ZERO, share)), next).collect()
    }

    #[test]
    fn a_piece_has_a_few_rows_of_blocks_that_are_far_from_each_other() {
        let even = Effort::new(uvec2(640, 320), 8, 0.2125, |_| 1.0);
        let all = pieces(&even, 0.2125);
        let line = |x, y, width| Rect { min: uvec2(x, y), size: uvec2(width, 8) };
        let tops = [0, 160, 64, 224, 128, 288, 32, 192];
        assert_eq!(all[0].rects[..8], tops.map(|top| line(0, top, 640)));
        // Every block has got a line before one gets another.
        assert_eq!(all[0].rects[8], line(0, 96, 320));
        assert_eq!(all[1].rects[..3], [line(320, 96, 320), line(0, 256, 640), line(0, 8, 640)]);
        assert_eq!((all.len(), all[0].next, all[4].next), (5, Some(uvec2(320, 8)), None));
        assert_eq!(pieces(&even, 0.0).len(), 64 * 40, "at least one cell");
    }

    /// A slow GPU gets less in a round than a line. It would find something to do there, or
    /// nothing, but never what is usual for the picture.
    #[test]
    fn small_pieces_are_spread_over_the_width_too() {
        for (share, width) in [(0.1, 1920), (0.02, 480), (0.004, 120), (0.0001, 60)] {
            let effort = Effort::new(uvec2(1920, 1080), 8, share, |_| 1.0);
            let piece = effort.piece(UVec2::ZERO, share);
            assert_eq!(piece.rects[0].size.x.max(effort.stretch.x), width, "{share}");
            if share > 0.001 {
                assert!(piece.rects.len() >= 8, "{share}: {piece:?}");
            }
        }
        // Blocks are not divided. That would not help a GPU.
        for width in 1..100 {
            let effort = Effort::new(uvec2(width, 100), 8, 0.001, |_| 1.0);
            assert!(effort.stretch.x >= BLOCK, "{width}");
        }
    }

    #[test]
    fn any_few_neighbours_are_spread_over_everything() {
        for (columns, rows) in [(1, 34), (1, 130), (2, 28), (4, 34), (8, 34), (16, 28), (32, 67)] {
            let order = spread(columns, rows);
            assert_eq!(order.len(), (columns * rows) as usize);
            let is_all = |place: UVec2| order.contains(&place);
            assert!((0..rows).all(|y| (0..columns).all(|x| is_all(uvec2(x, y)))));
            for few in order.windows(8) {
                let count = |is_there: &dyn Fn(&UVec2) -> bool| {
                    few.iter().filter(|place| is_there(place)).count()
                };
                let name = format!("{columns} × {rows}: {few:?}");
                assert!((2..=6).contains(&count(&|place| place.y < rows / 2)), "{name}");
                let left = count(&|place| place.x < columns / 2);
                assert!(columns == 1 || (2..=6).contains(&left), "{name}");
            }
        }
    }

    /// Most of the work may be in a corner.
    #[test]
    fn pieces_follow_the_work() {
        let look = |at: DVec2| f64::from(u8::from(at.x + at.y < 300.0));
        let effort = Effort::new(uvec2(960, 960), 8, 0.1, look);
        let all = pieces(&effort, 0.1);
        assert!(all.len() < 12, "{all:?}");
        assert!(all.iter().all(|piece| piece.share < 0.106), "{all:?}");
    }

    proptest! {
        #[test]
        fn pieces_cover_every_pixel_once_and_shares_add_up(
            size in prop_oneof![(1..400_u32, 1..300_u32), (1..9000_u32, 1..40_u32)],
            rows in prop::sample::select(vec![1_u32, 8, 32]),
            planned in prop_oneof![0.0001..0.01, 0.01..1.2],
            share in 0.001..1.2,
            middle in (0.0..400.0, 0.0..300.0),
        ) {
            let (size, middle) = (UVec2::from(size), DVec2::from(middle));
            let look = |at: DVec2| (100.0 - at.distance(middle)).max(0.0);
            let effort = Effort::new(size, rows, planned, look);
            let mut hits = vec![0; size.element_product() as usize];
            let mut sum = 0.0;
            for piece in pieces(&effort, share) {
                sum += piece.share;
                for rect in &piece.rects {
                    let end = rect.min + rect.size;
                    prop_assert!(rect.min.y % rows == 0 && rect.size.y <= rows);
                    for y in rect.min.y..end.y {
                        for x in rect.min.x..end.x {
                            hits[(y * size.x + x) as usize] += 1;
                        }
                    }
                }
            }
            prop_assert!(hits.iter().all(|n| *n == 1));
            prop_assert!((sum - 1.0).abs() < 1e-9, "{}", sum);
        }
    }
}
