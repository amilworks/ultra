//! Whether samples are labels: the numbers of objects, such as the cells that a program has found
//! or the parts of a brain.
//!
//! The metadata of many files do not say it. Then it shows in how samples beside each other differ:
//!
//! 1. An object is many samples with one number. In a picture there is noise, and a sample is
//!    seldom like those beside it.
//! 2. Where an object ends, any other one may begin. In a picture without noise, brightness rises
//!    and falls step by step, and what lies side by side differs by little.
//! 3. A number lies together, because it stands for one object. In a picture that has only a few
//!    levels, each of them is in many places.
//! 4. Objects are bent, at least at their ends. What a program has drawn has straight edges, and so
//!    has a picture with noise that was enlarged by repeating its samples.
//!
//! Some pictures are like labels in three of these, so it takes all four. `docs/picture.md` says
//! how far masks and pictures are from the limits.
//!
//! Only samples of level 0 can say it. The average of two numbers is that of a third object.

use std::collections::BTreeMap;

use lens_core::{Axis, num};

use crate::{chunk::Samples, probe::Number};

/// Fewer borders do not say what the others are like.
const ENOUGH: usize = 100;
/// More of them would not say anything else.
const PLENTY: usize = 1 << 18;
/// So many samples of a chunk are compared. In a larger one, slices are left out.
const SAMPLES: usize = 1 << 22;
/// After so many it is noise at once if it is noise at all. Most pictures are, and need no more.
const MANY: usize = 1 << 12;
/// So many samples may be alone for each border. In masks there are mostly up to 0.024, and in
/// pictures that are like labels otherwise at least 0.06.
const ALONE: f64 = 0.04;
/// This part of the borders may go on in a straight line. In masks it is mostly up to 0.21, and in
/// pictures that are like labels otherwise at least 0.34.
const STRAIGHT: f64 = 0.3;
/// The same for upright borders alone, and for those that lie. Where all objects lie along an axis,
/// it is up to 0.14 in one of the two, and in such pictures mostly at least 0.32 in both.
const BENT: f64 = 0.2;
/// In so many places a number may be in a slice. In masks there are up to 5.5, and in pictures that
/// are like labels otherwise at least 10.
const PARTS: f64 = 8.0;

/// What samples beside each other say about the numbers they have.
#[derive(Debug, Default)]
pub(crate) struct Neighbours {
    slices: u64,
    numbers: BTreeMap<u64, Found>,
    /// The numbers of two samples beside each other, wherever they differ, the smaller one first.
    borders: Vec<[u64; 2]>,
    /// Those between samples side by side, and those between samples one above the other.
    upright: Lines,
    lying: Lines,
    /// Samples that differ from all four beside them.
    alone: u64,
    /// Whether there are fractions, or numbers below zero.
    has_others: bool,
}

/// Borders in one direction.
#[derive(Clone, Copy, Debug, Default)]
struct Lines {
    borders: u64,
    /// How many of them have another one in the same line eight samples before.
    straight: u64,
}

/// What there is of a number.
#[derive(Debug, Default)]
struct Found {
    samples: u64,
    /// In how many slices it is, and how many parts it has in all of them together.
    slices: u64,
    parts: u64,
    /// The last one of these slices. They are counted from 1.
    last: u64,
}

/// Samples of a slice that touch and have the same number.
#[derive(Debug)]
struct Part {
    number: u64,
    samples: u64,
    /// The part that it turned out to be the same as, or itself.
    of: usize,
}

#[derive(Clone, Copy, Debug)]
struct Sample {
    number: u64,
    part: usize,
    /// Whether it differs from those beside it, as far as they were seen.
    is_alone: bool,
}

impl Neighbours {
    /// Compares the samples in each slice of a chunk.
    pub(crate) fn add(&mut self, chunk: &Samples<'_>) {
        let extent = chunk.grid.extent(chunk.chunk);
        let [width, height, depth] = Axis::ALL.map(|axis| extent.along(axis).len());
        let place = chunk.place(&extent, Axis::ALL);
        let [dx, dy, dz] = place.steps;
        let apart = (width * height * depth).div_ceil(SAMPLES).max(1);
        for z in (0..depth).step_by(apart) {
            self.add_slice([width, height], |x, y| {
                match Number::read(chunk, place.first + z * dz + y * dy + x * dx)? {
                    Number::Whole(number) => number.try_into().ok(),
                    Number::Half(_) | Number::Single(_) | Number::Double(_) => None,
                }
            });
        }
    }

    fn add_slice(
        &mut self,
        [width, height]: [usize; 2],
        number: impl Fn(usize, usize) -> Option<u64>,
    ) {
        let mut parts: Vec<Part> = Vec::new();
        let mut above: Vec<Sample> = Vec::new();
        // Where the last eight rows have a border to the left of each column, one bit for each row.
        let mut upright = vec![0; width];
        for y in 0..height {
            if self.is_told() {
                break;
            }
            let mut row: Vec<Sample> = Vec::with_capacity(width);
            // The same for borders between this row and the one above, one bit for each column.
            let mut lying = 0;
            for (x, upright) in upright.iter_mut().enumerate() {
                let Some(number) = number(x, y) else {
                    self.has_others = true;
                    return;
                };
                let mut is_alone = true;
                if let Some(left) = row.last_mut() {
                    let is_other = self.compare(left.number, number);
                    self.upright.add(is_other, upright);
                    left.is_alone &= is_other;
                    is_alone &= is_other;
                }
                if let Some(up) = above.get(x) {
                    let is_other = self.compare(up.number, number);
                    self.lying.add(is_other, &mut lying);
                    self.alone += u64::from(up.is_alone && is_other);
                    is_alone &= is_other;
                }
                let part = |sample: Option<&Sample>| {
                    sample.filter(|sample| sample.number == number).map(|sample| sample.part)
                };
                let before = part(row.last()).or_else(|| part(above.get(x.checked_sub(1)?)));
                let part = match (part(above.get(x)), before, part(above.get(x + 1))) {
                    // The others touch this one, so they are known to be the same part.
                    (Some(part), ..) => part,
                    (None, Some(part), Some(other)) => join(&mut parts, part, other),
                    (None, Some(part), None) | (None, None, Some(part)) => part,
                    (None, None, None) => {
                        parts.push(Part { number, samples: 0, of: parts.len() });
                        parts.len() - 1
                    }
                };
                if let Some(part) = parts.get_mut(part) {
                    part.samples += 1;
                }
                row.push(Sample { number, part, is_alone });
            }
            above = row;
        }
        self.alone += above.iter().filter(|sample| sample.is_alone).count() as u64;
        self.slices += 1;
        for (at, part) in parts.iter().enumerate() {
            let found = self.numbers.entry(part.number).or_default();
            found.samples += part.samples;
            found.parts += u64::from(part.of == at);
            if found.last < self.slices {
                (found.last, found.slices) = (self.slices, found.slices + 1);
            }
        }
    }

    /// Whether two samples beside each other differ.
    fn compare(&mut self, one: u64, other: u64) -> bool {
        let is_border = one != other;
        if is_border {
            self.borders.push([one.min(other), one.max(other)]);
        }
        is_border
    }

    fn is_noise(&self) -> bool {
        num::count(self.alone) > ALONE * num::count(self.borders.len() as u64)
    }

    fn is_told(&self) -> bool {
        let borders = self.borders.len();
        borders >= PLENTY || borders >= MANY && self.is_noise()
    }

    /// Whether the borders are bent. It is enough if either the upright ones are or those that lie:
    /// bacteria in a channel and vertebrae have straight sides, but round ends.
    fn are_bent(&self) -> bool {
        let Self { upright, lying, .. } = *self;
        let both = Lines {
            borders: upright.borders + lying.borders,
            straight: upright.straight + lying.straight,
        };
        both.are_bent(STRAIGHT) || upright.are_bent(BENT) || lying.are_bent(BENT)
    }

    /// Whether the samples are labels. `None` if they are too few or too much alike to tell.
    pub(crate) fn are_labels(&self) -> Option<bool> {
        if self.has_others || self.borders.len() >= ENOUGH && self.is_noise() {
            return Some(false);
        }
        let (&ground, _) = self.numbers.iter().max_by_key(|(_, found)| found.samples)?;
        let numbers: Vec<u64> = self.numbers.keys().copied().collect();
        // Borders between numbers that have another one between them, and the others.
        let (mut leaps, mut steps) = (0, 0);
        for &[low, high] in &self.borders {
            let next = numbers.get(numbers.partition_point(|&number| number <= low));
            if next.is_some_and(|&next| next < high) {
                leaps += 1;
            } else if low != ground && high != ground {
                steps += 1;
            }
            // Any object may be the one whose number is next to that of the ground, and it may be
            // the largest. So its border with the ground does not say anything.
        }
        if leaps + steps < ENOUGH {
            return None;
        }
        let objects = self.numbers.iter().filter(|&(&number, _)| number != ground);
        let (parts, slices) = objects.fold((0, 0), |(parts, slices), (_, found)| {
            (parts + found.parts, slices + found.slices)
        });
        let lie_together = num::count(parts) <= PARTS * num::count(slices);
        Some(leaps >= steps && lie_together && self.are_bent())
    }
}

impl Lines {
    /// Counts two samples beside each other. `line` says for the last eight pairs in the same line
    /// whether there is a border, one bit for each.
    fn add(&mut self, is_border: bool, line: &mut u8) {
        if is_border {
            self.borders += 1;
            self.straight += u64::from(*line >> 7);
        }
        *line = *line << 1 | u8::from(is_border);
    }

    /// Whether at most this part of them goes on in a straight line, if they are enough to say so.
    fn are_bent(self, most: f64) -> bool {
        self.borders >= ENOUGH as u64
            && num::count(self.straight) <= most * num::count(self.borders)
    }
}

/// Makes one part of two, and says which one it is.
fn join(parts: &mut [Part], one: usize, other: usize) -> usize {
    let [one, other] = [one, other].map(|part| root(parts, part));
    let (first, last) = (one.min(other), one.max(other));
    if let Some(part) = parts.get_mut(last) {
        part.of = first;
    }
    first
}

/// The part that this one is the same as. The way there is made shorter for the next time.
fn root(parts: &mut [Part], mut at: usize) -> usize {
    let of = |parts: &[Part], at: usize| parts.get(at).map_or(at, |part| part.of);
    loop {
        let next = of(parts, at);
        if next == at {
            return at;
        }
        let after = of(parts, next);
        if let Some(part) = parts.get_mut(at) {
            part.of = after;
        }
        at = after;
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    const SIZE: usize = 256;

    /// What these slices say, which are all there is.
    fn of(slices: usize, number: impl Fn(usize, usize, usize) -> u64) -> Option<bool> {
        let mut neighbours = Neighbours::default();
        for z in 0..slices {
            neighbours.add_slice([SIZE; 2], |x, y| Some(number(x, y, z)));
        }
        neighbours.are_labels()
    }

    #[track_caller]
    fn assert_labels(name: &str, number: impl Fn(usize, usize) -> u64) {
        assert_eq!(of(1, |x, y, _| number(x, y)), Some(true), "{name}");
    }

    #[track_caller]
    fn assert_picture(name: &str, number: impl Fn(usize, usize) -> u64) {
        assert_eq!(of(1, |x, y, _| number(x, y)), Some(false), "{name}");
    }

    /// A number that follows from others and looks like chance.
    fn chance(of: [usize; 3]) -> u64 {
        let mixed = of.iter().fold(9_u64, |mixed, &part| {
            let mixed = (mixed ^ part as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            mixed ^ mixed >> 29
        });
        mixed >> 20
    }

    /// The same from -0.5 to 0.5.
    fn part_of(chance: u64) -> f64 {
        num::count(chance % 4096) / 4096.0 - 0.5
    }

    fn real(sample: usize) -> f64 {
        num::count(sample as u64)
    }

    /// The nearest whole number that is not below zero.
    fn whole(value: f64) -> u64 {
        num::floor_i32(value + 0.5).max(0).unsigned_abs().into()
    }

    /// Nearly a normal deviate for each sample.
    fn noise(x: usize, y: usize) -> f64 {
        (0..4).map(|i| part_of(chance([x, y, i]))).sum::<f64>() * 3.0_f64.sqrt()
    }

    /// Hills and valleys, from 0 to 1.
    fn hills(x: usize, y: usize) -> f64 {
        let [x, y] = [x, y].map(real);
        let waves = [
            (x / 31.0 + y / 57.0).sin(),
            (y / 23.0 - x / 71.0).sin(),
            (x / 17.0 + 2.0).sin() * (y / 19.0).cos(),
        ];
        waves.iter().sum::<f64>() / 6.0 + 0.5
    }

    /// Which of the cells is the nearest one, and how far away its middle is. There is one in every
    /// square of so many samples, in some place of it.
    fn cell(across: usize, x: usize, y: usize) -> (usize, f64) {
        let columns = SIZE / across + 2;
        let around = (0..9).map(|i| {
            let [column, row] = [x / across + i % 3, y / across + i / 3];
            let middle = |square: usize, axis: usize| {
                (real(square) - 0.5 + 0.8 * part_of(chance([column, row, axis]))) * real(across)
            };
            let far = (middle(column, 7) - real(x)).hypot(middle(row, 8) - real(y));
            (row * columns + column, far)
        });
        around.min_by(|(_, one), (_, other)| one.total_cmp(other)).unwrap()
    }

    /// Numbers that nobody has put in order.
    fn any(object: usize) -> u64 {
        1 + chance([object, 5, 5]) % 2035
    }

    #[test]
    fn numbers_of_objects_are_labels() {
        let apart = |number: fn(usize) -> u64, radius: f64| {
            move |x: usize, y: usize| match cell(32, x, y) {
                (object, far) if far < radius => number(object),
                _ => 0,
            }
        };
        let in_order: fn(usize) -> u64 = |object| object as u64 + 1;
        assert_labels("cells in order", apart(in_order, 10.0));
        assert_labels("cells in any order", apart(any, 10.0));
        assert_labels("cells that touch here and there", apart(any, 16.0));
        assert_labels("cells without a ground", |x, y| any(cell(24, x, y).0));
        let cells = apart(any, 8.0);
        assert_labels("cells that were enlarged four times", |x, y| cells(x / 4, y / 4));
        assert_labels("a few small cells", |x, y| match cell(64, x, y) {
            (object, far) if far < 5.0 && object < 18 => object as u64 + 1,
            _ => 0,
        });
        assert_labels("a brain with a hundred parts", |x, y| {
            let [across, up] = [x, y].map(|at| (real(at) - 128.0) / 120.0);
            if across.hypot(1.2 * up) < 1.0 { any(cell(20, x, y).0) } else { 0 }
        });
        assert_labels("long thin objects", |x, y| {
            let at = real(y) + 12.0 * (real(x) / 25.0).sin();
            if at.rem_euclid(14.0) < 5.0 { whole(at / 14.0 + 1.5) } else { 0 }
        });
        // In each row there are two samples of such a line. They touch the next ones at a corner.
        let slanting: [fn(usize, usize) -> usize; 2] = [|x, y| x / 2 + y, |x, y| SIZE + y - x / 2];
        for line in slanting {
            assert_labels("slanting lines", |x, y| match line(x, y) {
                at if at.is_multiple_of(24) => any(at),
                _ => 0,
            });
        }
    }

    /// The largest object may have the number next to that of the ground.
    #[test]
    fn a_large_first_object_does_not_hide_the_others() {
        assert_labels("an organ and two lesions beside it", |x, y| {
            let is_in = |[cx, cy]: [usize; 2], radius: usize| {
                x.abs_diff(cx).pow(2) + y.abs_diff(cy).pow(2) < radius * radius
            };
            match () {
                () if is_in([90, 128], 70) => 1,
                () if is_in([200, 60], 14) => 2,
                () if is_in([200, 190], 14) => 3,
                () => 0,
            }
        });
    }

    /// Such as bacteria in channels. Their sides are straight, and their ends are not.
    #[test]
    fn objects_along_an_axis_are_labels() {
        let rod = |across: usize, along: usize| {
            let [aside, at] = [real(across % 20) - 9.5, real(along % 50) - 24.5];
            let is_in = aside.hypot(at - at.clamp(-15.0, 15.0)) < 5.0;
            if is_in { any(along / 50 * SIZE + across / 20) } else { 0 }
        };
        assert_labels("upright rods", rod);
        assert_labels("rods that lie", |x, y| rod(y, x));
    }

    #[test]
    fn noise_is_no_label() {
        for sigma in [0.4, 1.0, 3.0, 10.0, 40.0] {
            assert_picture("noise in 8 bits", |x, y| whole(120.0 + sigma * noise(x, y)));
        }
        for sigma in [2.0, 30.0, 400.0, 5000.0] {
            assert_picture("noise in 16 bits", |x, y| whole(20_000.0 + sigma * noise(x, y)));
        }
        assert_picture("cells with noise", |x, y| {
            whole(if cell(32, x, y).1 < 10.0 { 90.0 } else { 10.0 } + 2.0 * noise(x, y))
        });
        // Each number is in one place, they are far apart, and no line is straight.
        let is_lit = |x: usize, y: usize| chance([x, y, 1]).is_multiple_of(90);
        assert_picture("single bright samples on black", |x, y| {
            if is_lit(x, y) { 100 + chance([x, y, 2]) % 60_000 } else { 0 }
        });
    }

    /// There brightness rises and falls step by step.
    #[test]
    fn what_is_smooth_is_no_label() {
        assert_picture("heights in whole metres", |x, y| whole(900.0 * hills(x, y)));
        assert_picture("heights with a flat sea", |x, y| whole(900.0 * hills(x, y) - 400.0));
        assert_picture("a ramp", |x, y| (x / 3 + y / 5) as u64);
        assert_picture("8 levels", |x, y| whole(7.0 * hills(x, y)));
        assert_picture("16 levels, dark to bright", |x, y| 17 * whole(15.0 * hills(x, y)));
        assert_picture("a saturated place", |x, y| whole((500.0 * hills(x, y)).min(255.0)));
    }

    /// A number stands for one object, and objects are not everywhere.
    #[test]
    fn grays_that_are_in_many_places_are_no_labels() {
        let grays = |object: usize| [70, 140, 210][object % 3];
        assert_picture("three grays", |x, y| match cell(32, x, y) {
            (object, far) if far < 10.0 => grays(object),
            _ => 0,
        });
    }

    /// Each square has a number of its own, far from those beside it.
    #[test]
    fn what_has_straight_edges_is_no_label() {
        for across in [2, 5, 16, 40] {
            let name = format!("squares of {across}");
            assert_picture(&name, |x, y| any(y / across * SIZE + x / across));
        }
        // The tops of the narrowest ones are too short for a straight line, but they are too few.
        for [apart, width] in [[20, 14], [16, 11], [24, 6]] {
            assert_picture(&format!("bars of a chart, {width} wide"), |x, y| {
                let bar = x / apart;
                if x % apart < width && y > 40 + 15 * bar { any(bar) } else { 0 }
            });
        }
        assert_picture("stripes", |x, _| any(x / 6));
    }

    /// An object may have some parts in a slice. In the next one it has them again.
    #[test]
    fn parts_are_counted_in_every_slice() {
        // Three objects with five parts or less.
        let object = |x: usize, y: usize, z: usize| match cell(64, x + z, y) {
            (part, far) if far < 12.0 => 1 + part as u64 % 6 / 2,
            _ => 0,
        };
        assert_eq!(of(1, object), Some(true));
        assert_eq!(of(9, object), Some(true));
    }

    #[test]
    fn whoever_has_seen_too_little_does_not_tell() {
        assert_eq!(of(3, |_, _, _| 7), None, "no difference");
        // This may be a mask of many cells or of one thing. As it is, it is black and white.
        assert_eq!(of(1, |x, y, _| if cell(32, x, y).1 < 10.0 { 255 } else { 0 }), None);
        let two = |x: usize, y: usize, _| match cell(64, x, y) {
            (object @ (7 | 8), far) if far < 5.0 => object as u64,
            _ => 0,
        };
        assert_eq!(of(1, two), None, "two small cells");
        assert_eq!(Neighbours::default().are_labels(), None);
    }

    #[test]
    fn fractions_and_numbers_below_zero_name_nothing() {
        let mut neighbours = Neighbours::default();
        neighbours.add_slice([SIZE; 2], |x, y| Some(any(cell(24, x, y).0)));
        assert_eq!(neighbours.are_labels(), Some(true));
        neighbours.add_slice([SIZE; 2], |x, y| if [x, y] == [9, 200] { None } else { Some(0) });
        assert_eq!(neighbours.are_labels(), Some(false));
    }

    /// Nearly every file is a picture. It must not take long to find that out.
    #[test]
    fn noise_is_told_after_a_few_rows() {
        let read = Cell::new(0);
        let mut neighbours = Neighbours::default();
        neighbours.add_slice([1024; 2], |x, y| {
            read.set(read.get() + 1);
            Some(whole(1000.0 + 20.0 * noise(x, y)))
        });
        assert_eq!(neighbours.are_labels(), Some(false));
        assert_eq!(read.get(), 3 * 1024);
    }
}
