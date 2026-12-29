//! Which bricks are in GPU memory, where, and which one goes when a new one comes.
//!
//! Every plan [claims](Atlas::claim) the bricks it needs, the most important first. Claims
//! are counted in pages and never exceed the memory, so whatever was claimed finds a place
//! when it arrives. Usually only what nobody has claimed gives way. But bricks of another size
//! may be spread over more pages than they need, and then some of them are loaded again.

use lens_core::{BrickKey, BrickShape, BrickStats, glam::UVec3};

use crate::{
    frame::AtlasSpec,
    quick::{QuickMap, QuickSet},
};

/// Names a brick among all ways to cut the source.
pub(crate) type BrickId = (BrickShape, BrickKey);

/// Where the samples of a loaded brick are.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Place {
    /// In the atlas, starting at this sample.
    Atlas(UVec3),
    /// Nowhere: they all have this code.
    Constant(f64),
    /// Nowhere: they are all missing.
    Missing,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Resident {
    pub(crate) place: Place,
    pub(crate) stats: BrickStats,
    /// Page and slot, for one that takes memory.
    address: Option<(usize, usize)>,
    /// The plan that used it last.
    used: u64,
}

impl Resident {
    pub(crate) fn takes_memory(&self) -> bool {
        self.address.is_some()
    }
}

/// What a plan finds when it claims a brick.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Claim {
    /// It is in memory.
    There,
    /// It has to be loaded, and there is room for it.
    Missing {
        /// Whether this is the first claim of the present plan.
        first: bool,
    },
    /// The memory is needed for what was claimed before.
    NoRoom,
}

/// What became of a brick that arrived.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Arrival {
    /// Copy its samples to this place.
    Upload(UVec3),
    /// Known, and nothing to copy.
    Noted,
    /// All memory is in use for something more important.
    NoRoom,
}

/// A part of the atlas that holds bricks of one size.
#[derive(Clone, Debug, Default)]
struct Page {
    /// Size of its bricks in memory. Zero before the first one.
    size: UVec3,
    /// For each slot the plan that used it last, 0 for a vacant one. Kept apart from the
    /// names because finding the oldest of 16,000 has to be quick.
    used: Vec<u64>,
    bricks: Vec<Option<BrickId>>,
    /// The highest number in `used`.
    newest: u64,
    /// No number in `used` is lower. When all pages are full, each brick that arrives needs the
    /// oldest of all, and this says which page to search for it.
    oldest: u64,
}

impl Page {
    fn new(size: UVec3) -> Self {
        let slots = slots_per_page(size);
        Self { size, used: vec![0; slots], bricks: vec![None; slots], newest: 0, oldest: 0 }
    }

    fn put(&mut self, slot: usize, brick: BrickId, used: u64) {
        self.mark(slot, used);
        if let Some(entry) = self.bricks.get_mut(slot) {
            *entry = Some(brick);
        }
    }

    /// Notes which plan has used a slot. That is never an earlier one than before.
    fn mark(&mut self, slot: usize, used: u64) {
        if let Some(entry) = self.used.get_mut(slot) {
            debug_assert!(*entry <= used, "{used} after {entry}");
            *entry = used;
            self.newest = self.newest.max(used);
        }
    }

    /// The first slot that was used last by the plan `oldest`. If there is none, `oldest` was too
    /// low and is right from now on.
    fn find_oldest(&mut self) -> Option<usize> {
        let slot = self.used.iter().position(|used| *used == self.oldest);
        if slot.is_none() {
            self.oldest = self.used.iter().copied().min().unwrap_or(u64::MAX);
        }
        slot
    }

    /// Slots that the present plan does not need.
    fn idle(&self, now: u64) -> usize {
        self.used.iter().filter(|used| **used < now).count()
    }
}

fn slots_per_page(size: UVec3) -> usize {
    (AtlasSpec::PAGE / size.max(UVec3::ONE)).element_product() as usize
}

/// The bricks in GPU memory.
#[derive(Clone, Debug)]
pub(crate) struct Atlas {
    spec: AtlasSpec,
    bricks: QuickMap<BrickId, Resident>,
    pages: Vec<Page>,
    /// Counts plans. A brick that the present plan has claimed is evicted only to rearrange
    /// pages. The first plan is number 2, because 0 marks vacant slots and what nobody has
    /// claimed counts as used by the plan before.
    now: u64,
    /// Claimed bricks that are not in memory.
    awaited: QuickSet<BrickId>,
    /// Claimed bricks that take memory or will, by their size.
    claimed: Vec<(UVec3, usize)>,
    /// Bricks of volumes that took memory and had to go.
    gone: QuickSet<BrickId>,
}

/// Bricks without memory of their own are small. This many are remembered before those out
/// of sight are forgotten.
const MAX_SLOTLESS: usize = 1 << 16;

impl Atlas {
    pub(crate) fn new(spec: AtlasSpec) -> Self {
        Self {
            spec,
            bricks: QuickMap::default(),
            pages: (0..spec.page_count()).map(|_| Page::default()).collect(),
            now: 2,
            awaited: QuickSet::default(),
            claimed: Vec::new(),
            gone: QuickSet::default(),
        }
    }

    pub(crate) fn spec(&self) -> &AtlasSpec {
        &self.spec
    }

    pub(crate) fn get(&self, id: &BrickId) -> Option<&Resident> {
        self.bricks.get(id)
    }

    /// Whether a brick that is not there is known to take memory. It was there before.
    pub(crate) fn is_gone(&self, id: &BrickId) -> bool {
        self.gone.contains(id)
    }

    /// Starts a new plan. The claims of the previous one no longer count.
    pub(crate) fn begin(&mut self) {
        self.now += 1;
        self.awaited.clear();
        self.claimed.clear();
    }

    /// Claims a brick for the present plan.
    pub(crate) fn claim(&mut self, id: BrickId) -> Claim {
        let Some(brick) = self.bricks.get_mut(&id) else {
            if self.awaited.contains(&id) {
                return Claim::Missing { first: false };
            }
            if !reserve(&mut self.claimed, self.pages.len(), id.0) {
                return Claim::NoRoom;
            }
            self.awaited.insert(id);
            return Claim::Missing { first: true };
        };
        if brick.used < self.now {
            if let Some((page, slot)) = brick.address {
                if !reserve(&mut self.claimed, self.pages.len(), id.0) {
                    return Claim::NoRoom;
                }
                if let Some(page) = self.pages.get_mut(page) {
                    page.mark(slot, self.now);
                }
            }
            brick.used = self.now;
        }
        Claim::There
    }

    /// Whether the present plan has claimed a brick that is not there yet.
    pub(crate) fn awaits(&self, id: &BrickId) -> bool {
        self.awaited.contains(id)
    }

    /// Takes a brick in. One that the present plan has not claimed finds a place only
    /// where nothing recent is.
    pub(crate) fn arrive(&mut self, id: BrickId, stats: BrickStats) -> Arrival {
        if self.bricks.contains_key(&id) {
            // Loaded twice, for example after a cancelled request. The samples are the same.
            return Arrival::Noted;
        }
        let awaited = self.awaited.remove(&id);
        let used = if awaited { self.now } else { self.now - 1 };
        let mut address = None;
        let place = if stats.range.is_none() {
            Place::Missing
        } else if let Some(code) = stats.constant() {
            Place::Constant(code)
        } else {
            let Some((page, slot)) = self.make_room(id.0.stored_size(), used, awaited) else {
                self.forget(id);
                return Arrival::NoRoom;
            };
            if let Some(page) = self.pages.get_mut(page) {
                page.put(slot, id, used);
            }
            address = Some((page, slot));
            let number = |n: usize| u32::try_from(n).unwrap_or(0);
            Place::Atlas(self.spec.origin(number(page), number(slot), id.0))
        };
        if self.bricks.len() >= MAX_SLOTLESS {
            let now = self.now;
            self.bricks.retain(|_, brick| brick.address.is_some() || brick.used == now);
        }
        self.bricks.insert(id, Resident { place, stats, address, used });
        match place {
            Place::Atlas(origin) => Arrival::Upload(origin),
            Place::Constant(_) | Place::Missing => Arrival::Noted,
        }
    }

    /// Finds a vacant slot for a brick of this size, or makes one. Whatever was used by
    /// plan number `limit` or later stays where it is, unless `insist` is set and pages
    /// have to be rearranged.
    fn make_room(&mut self, size: UVec3, limit: u64, insist: bool) -> Option<(usize, usize)> {
        let may_grow = self.may_grow(size);
        if let Some(found) = self.vacant(size, may_grow) {
            return Some(found);
        }
        // The oldest brick of this size, or a page of others that are all older.
        let brick = self.oldest_brick(size, limit);
        let page = self.oldest_page(limit).filter(|_| may_grow);
        match (brick, page) {
            (Some((used, at)), page) if page.is_none_or(|(newest, _)| used <= newest) => {
                self.evict(at);
                return Some(at);
            }
            (_, Some((_, page))) => self.empty(page),
            (_, None) if insist => {
                let page = self.sparsest_page(size)?;
                self.empty(page);
            }
            (_, None) => return None,
        }
        self.vacant(size, true)
    }

    /// Whether bricks of this size may take another page. The pages that will be needed for what
    /// is claimed of other sizes are left to it, even if none of it is there yet. Otherwise slices
    /// would spread over all pages before a volume arrives, and be pushed out by it.
    fn may_grow(&self, size: UVec3) -> bool {
        let own = self.pages.iter().filter(|page| page.size == size).count();
        let others = self.claimed.iter().filter(|(other, _)| *other != size);
        let others: usize = others.map(|(size, count)| count.div_ceil(slots_per_page(*size))).sum();
        own + others < self.pages.len()
    }

    /// A vacant slot in a page of this size, or in an empty page if that may be taken.
    fn vacant(&mut self, size: UVec3, may_grow: bool) -> Option<(usize, usize)> {
        let own = self.pages.iter_mut().enumerate().filter(|(_, page)| page.size == size);
        for (index, page) in own.filter(|(_, page)| page.oldest == 0) {
            if let Some(slot) = page.find_oldest() {
                return Some((index, slot));
            }
        }
        let index = self.pages.iter().position(|page| may_grow && page.newest == 0)?;
        *self.pages.get_mut(index)? = Page::new(size);
        Some((index, 0))
    }

    /// The brick of this size that has not been used for the longest time.
    fn oldest_brick(&mut self, size: UVec3, limit: u64) -> Option<(u64, (usize, usize))> {
        loop {
            let own = self.pages.iter_mut().enumerate().filter(|(_, page)| page.size == size);
            let (index, page) = own.min_by_key(|(_, page)| page.oldest)?;
            if page.oldest >= limit {
                return None;
            }
            if let Some(slot) = page.find_oldest() {
                return Some((page.oldest, (index, slot)));
            }
        }
    }

    /// The page whose newest brick is the oldest.
    fn oldest_page(&self, limit: u64) -> Option<(u64, usize)> {
        self.pages
            .iter()
            .enumerate()
            .map(|(index, page)| (page.newest, index))
            .filter(|(newest, _)| *newest < limit)
            .min()
    }

    /// When everything is in use, another size may still have its bricks spread over more
    /// pages than they need. This is the page with the least in use. Its bricks are loaded
    /// again and fill the gaps in the other pages.
    fn sparsest_page(&self, except: UVec3) -> Option<usize> {
        let idle = |size: UVec3| -> usize {
            self.pages.iter().filter(|p| p.size == size).map(|p| p.idle(self.now)).sum()
        };
        self.pages
            .iter()
            .enumerate()
            .filter(|(_, page)| page.size != except && idle(page.size) >= page.used.len())
            .min_by_key(|(_, page)| {
                (page.used.len() - page.idle(self.now)) * page.size.element_product() as usize
            })
            .map(|(index, _)| index)
    }

    /// Takes a brick out. Another one follows at once in its place.
    fn evict(&mut self, (page, slot): (usize, usize)) {
        let page = self.pages.get_mut(page);
        if let Some(id) = page.and_then(|page| page.bricks.get_mut(slot)?.take()) {
            self.forget(id);
        }
    }

    fn empty(&mut self, index: usize) {
        if let Some(page) = self.pages.get_mut(index) {
            for id in std::mem::take(page).bricks.into_iter().flatten() {
                self.forget(id);
            }
        }
    }

    /// Takes a brick out that has no memory any more.
    fn forget(&mut self, id: BrickId) {
        self.bricks.remove(&id);
        if self.gone.len() >= MAX_SLOTLESS {
            self.gone.clear();
        }
        // Only of volumes somebody wants to know this.
        if !id.0.is_planar() {
            self.gone.insert(id);
        }
    }
}

/// Counts one more brick among the claims, if all of them still fit into the pages.
fn reserve(claimed: &mut Vec<(UVec3, usize)>, pages: usize, brick: BrickShape) -> bool {
    let size = brick.stored_size();
    let place = claimed.iter().position(|(s, _)| *s == size).unwrap_or_else(|| {
        claimed.push((size, 0));
        claimed.len() - 1
    });
    let needed: usize = claimed
        .iter()
        .enumerate()
        .map(|(i, (size, count))| (count + usize::from(i == place)).div_ceil(slots_per_page(*size)))
        .sum();
    if needed > pages {
        return false;
    }
    if let Some((_, count)) = claimed.get_mut(place) {
        *count += 1;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use lens_core::{Axis, VoxelType};
    use proptest::prelude::*;
    use std::collections::BTreeSet;

    const CUBE: BrickShape = BrickShape::CUBE;
    const PLANAR: BrickShape = BrickShape::planar(Axis::Z);
    const VARIED: BrickStats =
        BrickStats { range: Some((0.0, 9.0)), has_missing: false, absent: false, parts: 255 };

    fn atlas(pages: u32) -> Atlas {
        Atlas::new(AtlasSpec { pages: UVec3::new(1, 1, pages), voxel: VoxelType::U8 })
    }

    fn id(shape: BrickShape, x: u32) -> BrickId {
        (shape, BrickKey { time: 0, channel: 0, level: 0, coord: [x, 0, 0] })
    }

    /// Claims bricks and lets the missing ones arrive.
    fn load(atlas: &mut Atlas, shape: BrickShape, bricks: impl Iterator<Item = u32>) {
        for x in bricks {
            match atlas.claim(id(shape, x)) {
                Claim::Missing { .. } => {
                    let arrival = atlas.arrive(id(shape, x), VARIED);
                    assert!(matches!(arrival, Arrival::Upload(_)), "{x}: {arrival:?}");
                }
                claim => assert_eq!(claim, Claim::There, "{x}"),
            }
        }
    }

    /// Finds the oldest brick by looking at all of them.
    fn plainly_oldest(atlas: &Atlas, size: UVec3, limit: u64) -> Option<(u64, (usize, usize))> {
        let own = atlas.pages.iter().enumerate().filter(|(_, page)| page.size == size);
        own.flat_map(|(index, page)| {
            page.used.iter().enumerate().map(move |(slot, used)| (*used, (index, slot)))
        })
        .filter(|(used, _)| *used < limit)
        .min()
    }

    fn has(atlas: &Atlas, shape: BrickShape, x: u32) -> bool {
        atlas.get(&id(shape, x)).is_some()
    }

    #[test]
    fn the_brick_unused_for_longest_gives_way() {
        let mut atlas = atlas(1);
        load(&mut atlas, CUBE, 0..16);
        assert_eq!(atlas.claim(id(CUBE, 16)), Claim::NoRoom);
        atlas.begin();
        load(&mut atlas, CUBE, (0..16).filter(|x| *x != 5));
        load(&mut atlas, CUBE, 16..17);
        assert!(!has(&atlas, CUBE, 5));
        assert_eq!(atlas.claim(id(CUBE, 7)), Claim::There, "claimed twice");
    }

    #[test]
    fn slices_and_cubes_take_pages_from_each_other() {
        let mut atlas = atlas(2);
        load(&mut atlas, PLANAR, 0..128);
        assert_eq!(atlas.claim(id(CUBE, 0)), Claim::NoRoom);
        atlas.begin();
        load(&mut atlas, PLANAR, 0..64);
        load(&mut atlas, CUBE, 0..16);
        assert!(has(&atlas, PLANAR, 0) && !has(&atlas, PLANAR, 100), "its page holds cubes now");
        // Slices across other axes have the same form in memory and share pages.
        atlas.begin();
        load(&mut atlas, CUBE, 0..16);
        load(&mut atlas, BrickShape::planar(Axis::X), 0..64);
        assert!(has(&atlas, CUBE, 3) && !has(&atlas, PLANAR, 0));
    }

    #[test]
    fn a_late_brick_pushes_out_nothing_recent() {
        let mut atlas = atlas(1);
        load(&mut atlas, CUBE, 0..16);
        atlas.begin();
        assert_eq!(atlas.arrive(id(CUBE, 20), VARIED), Arrival::NoRoom);
        atlas.begin();
        assert!(matches!(atlas.arrive(id(CUBE, 20), VARIED), Arrival::Upload(_)));
    }

    /// None of the volume is there yet, and its pages look free. Slices that somebody has passed
    /// would fill them, and those on screen go with them when the volume arrives.
    #[test]
    fn slices_leave_the_pages_that_a_volume_will_need() {
        let mut atlas = atlas(4);
        for first in [0, 64, 128] {
            atlas.begin();
            for x in 0..32 {
                atlas.claim(id(CUBE, x));
            }
            load(&mut atlas, PLANAR, first..first + 64);
        }
        assert!(!has(&atlas, PLANAR, 0), "the oldest have made room for the last");
        load(&mut atlas, CUBE, 0..32);
        assert!((64..192).all(|x| has(&atlas, PLANAR, x)), "nothing else had to go");
    }

    #[test]
    fn half_used_pages_are_given_up_when_another_size_needs_one() {
        let mut atlas = atlas(2);
        load(&mut atlas, CUBE, 0..32);
        atlas.begin();
        // Eight cubes in each page are still in use. All of them would fit into one.
        load(&mut atlas, CUBE, (0..32).filter(|x| x % 2 == 0));
        load(&mut atlas, PLANAR, 0..1);
        let left: Vec<_> = (0..32).filter(|x| x % 2 == 0 && has(&atlas, CUBE, *x)).collect();
        assert_eq!(left.len(), 8);
        // Those that had to go come back, and everything has room.
        atlas.begin();
        load(&mut atlas, PLANAR, 0..64);
        load(&mut atlas, CUBE, (0..32).filter(|x| x % 2 == 0));
    }

    #[test]
    fn constant_and_missing_bricks_take_no_memory() {
        let mut atlas = atlas(1);
        let one_value = BrickStats { range: Some((4.0, 4.0)), ..VARIED };
        let nothing = BrickStats { range: None, has_missing: true, absent: true, parts: 0 };
        let holes = BrickStats { has_missing: true, ..one_value };
        assert_eq!(atlas.arrive(id(CUBE, 1), one_value), Arrival::Noted);
        assert_eq!(atlas.arrive(id(CUBE, 2), nothing), Arrival::Noted);
        assert_eq!(atlas.get(&id(CUBE, 1)).unwrap().place, Place::Constant(4.0));
        assert_eq!(atlas.get(&id(CUBE, 2)).unwrap().place, Place::Missing);
        assert_eq!(atlas.claim(id(CUBE, 2)), Claim::There);
        assert!(matches!(atlas.arrive(id(CUBE, 3), holes), Arrival::Upload(_)));
        load(&mut atlas, CUBE, 10..26);
        assert!(has(&atlas, CUBE, 1));
    }

    #[test]
    fn a_brick_that_had_to_go_is_known_to_take_memory() {
        let mut atlas = atlas(1);
        let gone = |atlas: &Atlas, shape| (0..80).filter(|x| atlas.is_gone(&id(shape, *x))).count();
        load(&mut atlas, CUBE, 0..16);
        assert_eq!(gone(&atlas, CUBE), 0);
        // One gives way to another, one finds no room, and then all of them make room for slices.
        atlas.begin();
        load(&mut atlas, CUBE, 16..17);
        assert_eq!(gone(&atlas, CUBE), 1);
        load(&mut atlas, CUBE, 17..32);
        assert_eq!(atlas.arrive(id(CUBE, 40), VARIED), Arrival::NoRoom);
        assert_eq!(gone(&atlas, CUBE), 17);
        atlas.begin();
        load(&mut atlas, PLANAR, 0..64);
        assert_eq!(gone(&atlas, CUBE), 33);
        atlas.begin();
        load(&mut atlas, PLANAR, 64..65);
        assert_eq!(gone(&atlas, PLANAR), 0, "nobody asks");
    }

    #[test]
    fn claims_end_where_the_memory_ends() {
        let mut atlas = atlas(2);
        let mut count = |shape| {
            (0..1000)
                .take_while(|&x| atlas.claim(id(shape, x)) == Claim::Missing { first: true })
                .count()
        };
        assert_eq!(count(BrickShape::planar(Axis::Y)), 128);
        assert_eq!(count(CUBE), 0);
        atlas.begin();
        atlas.claim(id(PLANAR, 0));
        let mut count = |shape| {
            (0..1000)
                .take_while(|&x| atlas.claim(id(shape, x)) == Claim::Missing { first: true })
                .count()
        };
        assert_eq!(count(CUBE), 16, "the other page is for slices");
        assert_eq!(count(BrickShape::planar(Axis::Y)), 63);
    }

    proptest! {
        /// Whatever happens, no two bricks share memory, every brick knows its place, what was
        /// claimed finds room, and what goes is the oldest.
        #[test]
        fn bricks_and_pages_always_agree(
            steps in prop::collection::vec((0_u32..40, 0_u8..8, 0_usize..3), 1..400),
        ) {
            let shapes = [CUBE, BrickShape::from_log2(6, 6, 5).unwrap(), PLANAR];
            let mut atlas = atlas(3);
            for (x, action, shape) in steps {
                let id = id(shapes[shape], x);
                match action {
                    0 => atlas.begin(),
                    1 => {
                        atlas.arrive(id, VARIED);
                    }
                    _ => {
                        if matches!(atlas.claim(id), Claim::Missing { .. }) {
                            let arrival = atlas.arrive(id, VARIED);
                            prop_assert!(matches!(arrival, Arrival::Upload(_)), "{:?}", arrival);
                        }
                    }
                }
                for (shape, limit) in shapes.into_iter().zip([atlas.now, atlas.now - 1, u64::MAX]) {
                    // What a search learns must not help the next one here.
                    let mut copy = atlas.clone();
                    let size = shape.stored_size();
                    let oldest = plainly_oldest(&atlas, size, limit);
                    prop_assert_eq!(copy.oldest_brick(size, limit), oldest);
                    prop_assert_eq!(copy.oldest_brick(size, limit), oldest);
                }
                let mut taken = BTreeSet::new();
                for (p, page) in atlas.pages.iter().enumerate() {
                    prop_assert_eq!(page.newest, page.used.iter().copied().max().unwrap_or(0));
                    for (s, (id, used)) in page.bricks.iter().zip(&page.used).enumerate() {
                        prop_assert_eq!(id.is_none(), *used == 0);
                        let Some(id) = id else { continue };
                        prop_assert_eq!(id.0.stored_size(), page.size);
                        let brick = atlas.get(id).unwrap();
                        prop_assert_eq!(brick.address, Some((p, s)));
                        prop_assert_eq!(brick.used, *used);
                        prop_assert!(taken.insert(*id));
                    }
                }
                prop_assert_eq!(taken.len(), atlas.bricks.len());
            }
        }
    }
}
