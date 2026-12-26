//! When to compile programs that nobody needs yet.
//!
//! Somebody who looks at a volume may choose another projection next. Its programs take the driver
//! a while, once for every kind of data, and that is best done while nothing else happens.
//!
//! Not every browser draws meanwhile. Then a gesture has to wait for the program that was begun, so
//! this ends as soon as one takes long, or as soon as it was in somebody's way.

/// Nothing has happened for so long.
const CALM_MS: f64 = 3000.0;
/// How often to look whether a program is there.
const LOOK_MS: f64 = 50.0;
/// So long a gesture may have to wait for a program that nobody has asked for.
const BRIEF_MS: f64 = 500.0;

/// Goes through a list of programs, one after the other.
#[derive(Debug, Default)]
pub(crate) struct Ahead {
    /// When there will have been nothing to do for long enough.
    calm_at: Option<f64>,
    /// The place in the list of the one that is on its way or comes next.
    place: usize,
    /// Since when it is on its way.
    begun_at: Option<f64>,
    /// Whether the GPU was given a pixel to draw meanwhile.
    is_tried: bool,
    /// Whether the GPU was seen to draw while a program was compiled.
    is_aside: bool,
    /// Whether somebody had to wait for one, or would have had to for too long.
    is_over: bool,
}

impl Ahead {
    /// Something else is to be done. `is_drawn` says that the GPU has drawn the last pixel.
    pub(crate) fn interrupt(&mut self, is_drawn: bool) {
        // What is drawn now has to wait as long as the pixel does.
        let is_in_the_way = self.is_tried && !is_drawn;
        *self = Self {
            is_aside: self.is_aside,
            is_over: self.is_over || is_in_the_way,
            ..Self::default()
        };
    }

    /// The place in the list of the program that is on its way or comes next.
    pub(crate) fn place(&self) -> usize {
        self.place
    }

    /// When it may begin, if nothing happens until then. `None` if none may.
    pub(crate) fn calm_at(&mut self, now: f64) -> Option<f64> {
        let calm_at = *self.calm_at.get_or_insert(now + CALM_MS);
        (!self.is_over).then_some(calm_at)
    }

    /// It is on its way. Returns when to look again, and whether the GPU is to draw a pixel until
    /// then. `is_drawn` says that it has drawn the last one.
    pub(crate) fn wait(&mut self, now: f64, is_drawn: bool) -> (f64, bool) {
        let lasts = now - *self.begun_at.get_or_insert(now);
        self.is_aside |= self.is_tried && is_drawn;
        self.is_over |= lasts > BRIEF_MS && !self.is_aside;
        let is_due = lasts >= LOOK_MS && !self.is_tried && !self.is_aside;
        self.is_tried |= is_due;
        (now + LOOK_MS, is_due)
    }

    /// It is there, or nobody needs it. That says nothing about how long it took: while the page is
    /// hidden, nobody looks.
    pub(crate) fn go_on(&mut self) {
        self.begun_at = None;
        self.is_tried = false;
        self.place += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Compiles programs that take so many milliseconds, and says how many of them may begin. The
    /// GPU draws a pixel at once if it `draws_meanwhile`, and else when the program is there.
    fn compile(ahead: &mut Ahead, programs: &[f64], draws_meanwhile: bool) -> usize {
        let mut now = 0.0;
        for (number, ms) in programs.iter().enumerate() {
            let Some(calm_at) = ahead.calm_at(now) else { return number };
            now = calm_at.max(now);
            let there_at = now + ms;
            let mut drawn_at = now;
            while now < there_at {
                let (at, is_due) = ahead.wait(now, drawn_at <= now);
                if is_due {
                    drawn_at = if draws_meanwhile { now } else { there_at };
                }
                now = at;
            }
            ahead.go_on();
        }
        programs.len()
    }

    #[test]
    fn after_a_program_that_held_up_drawing_for_long_there_is_no_other() {
        let mut ahead = Ahead::default();
        assert_eq!(compile(&mut ahead, &[450.0, 450.0, 600.0, 100.0], false), 3);
        ahead.interrupt(true);
        assert_eq!(compile(&mut ahead, &[100.0], false), 0);
    }

    #[test]
    fn beside_drawing_it_goes_on_however_long_one_takes() {
        let mut ahead = Ahead::default();
        assert_eq!(compile(&mut ahead, &[3000.0; 3], true), 3);
        // It has been seen once, and nobody looks again.
        ahead.interrupt(true);
        assert_eq!(compile(&mut ahead, &[3000.0; 3], false), 3);
    }

    #[test]
    fn a_pixel_that_comes_back_with_the_program_proves_nothing() {
        let mut ahead = Ahead::default();
        assert_eq!(compile(&mut ahead, &[300.0, 600.0, 100.0], false), 2);
    }

    /// One program is there and the next one on its way when somebody does something. The GPU has
    /// drawn its pixel by then or not.
    fn interrupted(is_drawn: bool) -> Ahead {
        let mut ahead = Ahead::default();
        assert_eq!(compile(&mut ahead, &[10.0], false), 1);
        let looks = [(3050.0, true), (3100.0, true), (3150.0, false)];
        let looks = looks.map(|(now, is_drawn)| ahead.wait(now, is_drawn));
        assert_eq!(looks, [(3100.0, false), (3150.0, true), (3200.0, false)]);
        ahead.interrupt(is_drawn);
        ahead
    }

    #[test]
    fn who_had_to_wait_for_a_program_waits_for_no_other() {
        assert!(interrupted(true).calm_at(4000.0).is_some());
        assert!(interrupted(false).calm_at(4000.0).is_none());
    }

    #[test]
    fn after_an_interruption_the_list_begins_again() {
        let mut ahead = interrupted(true);
        assert_eq!((ahead.place(), ahead.calm_at(4000.0)), (0, Some(7000.0)));
        assert_eq!(ahead.wait(7000.0, true), (7050.0, false));
        // The program may have been there with the pixel, so that has proved nothing.
        assert_eq!(compile(&mut interrupted(true), &[450.0, 600.0, 100.0], false), 2);
    }
}
