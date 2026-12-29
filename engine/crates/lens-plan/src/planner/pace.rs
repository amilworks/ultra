//! How fine a view is that plays.
//!
//! The next step may come only once the line has brought it, and there is room for it beside the one
//! on screen. If the finest level that suits the pixels needs more than that, a coarser one is
//! better than a picture that stands still. And if the coarsest one was taken at once, as it is
//! when a step has not come in time, much of the line and of the memory would be left over.
//!
//! After the last step comes the first. Once all of them are there, the line has nothing to do. Then
//! the next finer level is loaded for all steps, if there is room, and shown when it is complete. So
//! a short series gets sharper from round to round.

use std::collections::BTreeMap;

use lens_core::{
    BrickShape, num,
    view::{Playing, View},
};

use super::pages_for;
use crate::{
    atlas::{Atlas, BrickId},
    cameras::Subject,
    loading::Loader,
    moments::Moment,
    scene::{Scene, resident},
    sight::InSight,
};

/// There has to be room for so many moments: the one on screen, the next one, and those that arrive
/// in the meantime.
const MOMENTS: u64 = 6;
/// A step may take so many times as long as it is meant to, if it is finer for that,
const SLOWER: f64 = 2.0;
/// but not longer than this. Coarse steps would come after 500 ms.
const LONGEST_MS: f64 = 400.0;
/// Of the time and of the memory, a finer level than before may need no more than this. It would
/// come and go otherwise, because the line is never the same for long.
const SURE: f64 = 0.7;
/// What is left of the trust in the measured line after a step that came too late, at the least,
/// and how it grows with each one that did not.
const DOUBT: f64 = 0.5;
const LEAST: f64 = 0.2;
const REGAINED: f64 = 1.02;
/// How much a step counts that needs less memory than those before it.
const NEWS: f64 = 0.1;

/// What a view goes through, if it is meant to keep its pace.
pub(super) const fn played(view: &View) -> Option<Playing> {
    match view.step_ms {
        Some(_) => view.playing,
        None => None,
    }
}

/// Remembers how well what plays has kept up.
#[derive(Debug)]
pub(super) struct Pace {
    /// How many times a picture was made coarser. `None` while nothing plays.
    coarser: Option<usize>,
    /// Which part of the measured line counts, from 0 to 1.
    trust: f64,
    /// How long a step at the next finer level took when that was left. The little that comes for
    /// coarse ones makes the line look slower than it is.
    finer_ms: f64,
    full: Full,
}

impl Default for Pace {
    fn default() -> Self {
        let full = Full(BTreeMap::new());
        Self { coarser: None, trust: 1.0, finer_ms: f64::INFINITY, full }
    }
}

/// Which part of its bricks take memory, by level. A brick with a single value does not, and there
/// are many of these around an embryo or a cell.
#[derive(Debug)]
struct Full(BTreeMap<(BrickShape, u32), f64>);

impl Full {
    /// Looks at the levels of these pictures that are there as a whole.
    fn learn(&mut self, scenes: &[Scene<'_>], atlas: &Atlas) {
        for scene in scenes {
            for (_, seen) in scene.choice.loaded().filter(|(_, seen)| !seen.bricks.is_empty()) {
                let takes_memory =
                    |id: BrickId| atlas.get(&id).map(|brick| u32::from(brick.takes_memory()));
                let taken: Option<Vec<_>> = scene.every_id(seen).map(takes_memory).collect();
                let Some(taken) = taken else { continue };
                let part = f64::from(taken.iter().sum::<u32>()) / num::count(taken.len() as u64);
                let known = self.0.entry((scene.brick, seen.level)).or_insert(part);
                *known = part.max(*known + (part - *known) * NEWS);
            }
        }
    }

    /// The part for a level. If it has not been there yet, it is hardly more than that of the next
    /// coarser one: where that has a single value, there is little to see from near.
    fn part(&self, brick: BrickShape, level: u32) -> f64 {
        let mut coarser = self.0.range((brick, level)..=(brick, u32::MAX));
        coarser.next().map_or(1.0, |(_, part)| *part)
    }
}

/// What there is for the next steps.
#[derive(Clone, Copy, Debug)]
pub(super) struct Budget<'a> {
    pub(super) subject: Subject<'a>,
    pub(super) asked: Moment,
    pub(super) atlas: &'a Atlas,
    pub(super) loader: &'a Loader,
}

impl Pace {
    /// The view has taken a step by itself. `is_late` says whether the one before came without its
    /// details.
    pub(super) fn went_on(&mut self, is_late: bool) {
        let trust = if is_late { self.trust * DOUBT } else { self.trust * REGAINED };
        self.trust = trust.clamp(LEAST, 1.0);
    }

    /// Shows what plays coarser, always the picture that needs most, until the steps can follow each
    /// other. Returns finer pictures of all steps to load while the line has nothing else to do.
    pub(super) fn keep_up<'a>(
        &mut self,
        scenes: &mut [Scene<'a>],
        budget: &Budget<'_>,
    ) -> Vec<Scene<'a>> {
        let Some((playing, step_ms)) = played(budget.subject.view).zip(budget.subject.view.step_ms)
        else {
            *self = Self::default();
            return Vec::new();
        };
        let most_ms = step_ms.max(LONGEST_MS.min(step_ms * SLOWER)) * self.trust;
        let most_pages = f64::from(budget.atlas.spec().page_count());
        let mut coarser = 0;
        let mut finer = Vec::new();
        let mut finer_ms = f64::INFINITY;
        self.full.learn(scenes, budget.atlas);
        let mut needs = budget.needs(scenes, playing, &self.full);
        loop {
            let is_finer = self.coarser.is_some_and(|before| coarser < before);
            let part = if is_finer { SURE } else { 1.0 };
            let is_next = self.coarser == Some(coarser + 1);
            let ms = if is_next { needs.ms.min(self.finer_ms) } else { needs.ms };
            if needs.pages <= most_pages * part && ms <= most_ms * part {
                break;
            }
            let helps = |after: Needs| {
                let is_smaller = needs.pages > most_pages * part && after.pages < needs.pages;
                is_smaller || needs.ms > most_ms * part && after.ms < needs.ms
            };
            let Some((next, after)) = budget.coarser(scenes, playing, &self.full, helps) else {
                break;
            };
            finer = scenes.to_vec();
            scenes.clone_from_slice(&next);
            finer_ms = needs.ms;
            needs = after;
            coarser += 1;
        }
        if self.coarser != Some(coarser) {
            self.finer_ms = finer_ms;
        }
        self.coarser = Some(coarser);
        self.full.learn(scenes, budget.atlas);

        let round = budget.steps(playing);
        let steps = round.len() as u64;
        let pages = |scenes: &[Scene<'_>]| budget.pages(scenes, playing, steps, &self.full);
        let has_room = pages(scenes) + pages(&finer) <= most_pages;
        if finer.is_empty() || !has_room || !budget.is_there(scenes, playing) {
            return Vec::new();
        }
        let every = round.into_iter().flat_map(|step| {
            let moment = budget.moment(playing, step);
            let moving = finer.iter().filter(|scene| goes_on(scene, playing));
            moving.map(move |scene| scene.at(moment, |id| budget.has(id)))
        });
        every.collect()
    }
}

/// Whether a picture changes with every step.
fn goes_on(scene: &Scene<'_>, playing: Playing) -> bool {
    playing.normal().is_none() || playing.normal() == scene.normal()
}

/// What it takes that steps can follow each other.
#[derive(Clone, Copy, Debug)]
struct Needs {
    /// The memory for some of them, in pages,
    pages: f64,
    /// and how long the line is busy for each.
    ms: f64,
}

impl Budget<'_> {
    fn has(&self, id: &BrickId) -> bool {
        resident(self.subject, self.atlas, id).is_some()
    }

    fn needs(&self, scenes: &[Scene<'_>], playing: Playing, full: &Full) -> Needs {
        let pages = self.pages(scenes, playing, MOMENTS, full);

        // They may share the chunks of a level, so none counts for more than all of it.
        let mut samples: BTreeMap<u32, u64> = BTreeMap::new();
        for scene in scenes.iter().filter(|scene| goes_on(scene, playing)) {
            let costs: Vec<_> = scene.costs_per_step(playing).collect();
            // One picture alone does without a coarse one that costs more than its details.
            let wanted = costs.last().filter(|_| scenes.len() == 1).map(|(_, [cost, _])| *cost);
            for (level, [cost, all]) in costs {
                if wanted.is_some_and(|wanted| cost > wanted) {
                    continue;
                }
                let sum = samples.entry(level).or_default();
                *sum = sum.saturating_add(cost).min(all);
            }
        }
        let samples = samples.into_values().fold(0, u64::saturating_add);
        let size = self.subject.info.voxel.size() as u64;
        // As long as nothing is known about the line, it is taken for one that brings everything. A
        // coarser picture of a video would come no sooner.
        let ms = self.loader.busy_ms(samples.saturating_mul(size));
        let ms = ms.filter(|_| !self.subject.info.is_film).unwrap_or(0.0);
        let ms = if ms > 0.0 && self.is_there(scenes, playing) { 0.0 } else { ms };
        Needs { pages, ms }
    }

    /// The same pictures with one of them coarser, if that `helps`. It is the one that needs most,
    /// at its next level. But some files have a slice in a chunk of its own, and coarser ones in
    /// thick chunks. Then it is a level after that, or another picture.
    fn coarser<'a>(
        &self,
        scenes: &[Scene<'a>],
        playing: Playing,
        full: &Full,
        helps: impl Fn(Needs) -> bool,
    ) -> Option<(Vec<Scene<'a>>, Needs)> {
        let moving = (0..).zip(scenes).filter(|(_, scene)| goes_on(scene, playing));
        let mut places: Vec<(u64, usize)> =
            moving.map(|(place, scene)| (scene.cost(), place)).collect();
        // Of several, the last one on the stage.
        places.sort_unstable();
        places.into_iter().rev().find_map(|(_, place)| {
            let mut next = scenes.to_vec();
            while let Some(scene) = next.get_mut(place).filter(|scene| scene.has_coarser()) {
                *scene = scene.coarser();
                scene.keeps_pace = true;
                let needs = self.needs(&next, playing, full);
                if helps(needs) {
                    return Some((next, needs));
                }
            }
            None
        })
    }

    /// The memory for so many steps of what plays, and for the other pictures.
    fn pages(&self, scenes: &[Scene<'_>], playing: Playing, steps: u64, full: &Full) -> f64 {
        let channels = self.subject.view.channels.len().max(1) as u64;
        let bricks = |scene: &Scene<'_>, seen: &InSight| {
            let steps = if goes_on(scene, playing) { steps } else { 1 };
            let all = num::count(seen.bricks.len() as u64 * steps);
            u64::from(num::ceil_u32(all * full.part(scene.brick, seen.level)))
        };
        num::count(pages_for(scenes.iter(), channels, bricks))
    }

    /// All steps, from the next one on. The last one is followed by the first. A single step is
    /// followed by none.
    fn steps(&self, playing: Playing) -> Vec<u32> {
        let Moment { time, slices } = self.asked;
        let (at, count) = match playing.normal() {
            None => (time, self.subject.info.times),
            Some(axis) => {
                (num::to_u32(slices[axis.index()]), self.subject.info.size()[axis.index()])
            }
        };
        if count > 1 { (1..=count).map(|step| (at + step) % count).collect() } else { Vec::new() }
    }

    /// The moment at a step.
    fn moment(&self, playing: Playing, step: u32) -> Moment {
        let mut moment = self.asked;
        match playing.normal() {
            None => moment.time = step,
            Some(axis) => moment.slices[axis.index()] = num::to_i32(step),
        }
        moment
    }

    /// Whether all steps are there, so that nothing has to come over the line any more. If that is
    /// so for some of them only, they are no finer than the others: the picture would change between
    /// two levels in every round.
    fn is_there(&self, scenes: &[Scene<'_>], playing: Playing) -> bool {
        self.steps(playing).into_iter().all(|step| {
            let moment = self.moment(playing, step);
            let mut moving = scenes.iter().filter(|scene| goes_on(scene, playing));
            moving.all(|scene| {
                let scene = scene.at(moment, |id| self.has(id));
                let mut channels = self.subject.view.channels.iter();
                channels.all(|channel| scene.is_sharp(channel.channel, |id: &_| self.has(id)))
            })
        })
    }
}
