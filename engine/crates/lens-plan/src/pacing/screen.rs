//! How fast the screen is, and whether the GPU keeps up with it.

/// Milliseconds that the GPU should work for one frame: somewhat more than half of the time until
/// the screen shows the next one. The page around the picture needs the GPU too.
pub(super) const FRAME_MS: f64 = 9.0;
/// The same for a screen that shows more than 80 frames per second.
const QUICK_FRAME_MS: f64 = 5.0;
/// The same while nothing moves. Nobody sees then whether a frame is late, but it must not take
/// long until something can move again.
pub(super) const STILL_FRAME_MS: f64 = 12.0;
/// A tick that comes sooner after the one before belongs to such a screen.
const QUICK_MS: f64 = 12.5;
/// A tick that comes later follows a pause, and says nothing.
const PAUSE_MS: f64 = 40.0;
/// So many of the last 16 ticks have to come so soon. On a slower screen it happens now and then,
/// when the one before was late.
const PROOF: u32 = 6;

/// The GPU does not keep up if so many of the last 16 frames were skipped.
const SKIPPED: u32 = 2;

/// Learns from the ticks how fast the screen is. While something moves, there is one for every
/// frame.
#[derive(Debug, Default)]
pub(super) struct Screen {
    last: f64,
    /// A bit for each of the last ticks, set if it came soon.
    soon: u16,
    /// A bit for each of the last ticks with something new to show, set if the GPU was still
    /// busy with earlier frames.
    skipped: u16,
}

impl Screen {
    pub(super) fn tick(&mut self, now: f64) {
        let since = now - self.last;
        self.last = now;
        if since < PAUSE_MS {
            self.soon = self.soon << 1 | u16::from(since < QUICK_MS);
        }
    }

    /// There is something new to show, and the GPU can draw it or not.
    pub(super) fn show(&mut self, is_drawn: bool) {
        self.skipped = self.skipped << 1 | u16::from(!is_drawn);
    }

    /// Whether frames are skipped. After `true` the count begins anew, because then something
    /// is done about it.
    pub(super) fn is_behind(&mut self) -> bool {
        let is_behind = self.skipped.count_ones() >= SKIPPED;
        self.skipped = if is_behind { 0 } else { self.skipped };
        is_behind
    }

    /// Milliseconds that all strokes of one frame should take on the GPU together.
    pub(super) fn frame_ms(&self, is_moving: bool) -> f64 {
        let is_quick = self.soon.count_ones() >= PROOF;
        match (is_moving, is_quick) {
            (false, _) => STILL_FRAME_MS,
            (true, false) => FRAME_MS,
            (true, true) => QUICK_FRAME_MS,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Ticks this far apart, some of them late. Returns every budget.
    fn budgets(screen: &mut Screen, apart: f64, count: u32) -> Vec<f64> {
        let first = screen.last + 1000.0;
        let ticks = (0..count).map(|i| {
            let is_late = i % 5 == 0;
            screen.tick(first + f64::from(i) * apart + if is_late { 5.0 } else { 0.0 });
            assert_eq!(screen.frame_ms(false), STILL_FRAME_MS);
            screen.frame_ms(true)
        });
        ticks.collect()
    }

    #[test]
    fn a_single_skipped_frame_says_nothing() {
        let mut screen = Screen::default();
        for i in 0..112 {
            screen.show(i % 16 != 0);
            assert!(!screen.is_behind(), "{i}");
        }
        for _ in 0..2 {
            assert!(!screen.is_behind(), "the count begins anew");
            screen.show(false);
            screen.show(true);
            assert!(!screen.is_behind());
            screen.show(false);
            assert!(screen.is_behind());
        }
    }

    #[test]
    fn the_time_for_a_frame_follows_the_screen() {
        let mut screen = Screen::default();
        assert_eq!(budgets(&mut screen, 1000.0 / 60.0, 100), [FRAME_MS; 100]);
        assert_eq!(budgets(&mut screen, 1000.0 / 120.0, 100)[12..], [QUICK_FRAME_MS; 88]);
        // It is still the same screen after a pause.
        assert_eq!(budgets(&mut screen, 1000.0 / 120.0, 9), [QUICK_FRAME_MS; 9]);
        // The window is moved to another one.
        assert_eq!(budgets(&mut screen, 1000.0 / 60.0, 100)[20..], [FRAME_MS; 80]);
    }
}
