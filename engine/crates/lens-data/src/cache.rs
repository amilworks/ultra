//! Keeps what may be needed again, up to a number of bytes.

use std::collections::BTreeMap;

#[derive(Debug)]
struct Entry<V> {
    /// `None` for something that is not here any more.
    value: Option<V>,
    bytes: usize,
    /// When it was used last.
    used: u64,
    /// When it was used before that. 0 is never.
    before: u64,
}

/// What was not used for longest goes first, with one exception.
///
/// Whoever goes through more things than there is room for, over and over, would push each
/// of them out just before its turn, and never find anything. So something that comes back
/// does not push out what was used exactly once since it was here itself: on a round, that
/// has its turn first. Then a part of the things stays, and at least that part is found
/// every time.
///
/// Whoever turns back instead has passed everything twice. What is in the way then goes at
/// once.
#[derive(Debug)]
pub(crate) struct Cache<K, V> {
    /// What is here, and for a while what was here.
    entries: BTreeMap<K, Entry<V>>,
    /// What is here, in the order of its last use.
    order: BTreeMap<u64, K>,
    bytes: usize,
    limit: usize,
    /// Counts uses.
    clock: u64,
}

impl<K: Ord + Clone, V: Clone> Cache<K, V> {
    /// For so many uses it is remembered that something was here.
    const MEMORY: u64 = 4096;

    /// What a thing takes in here besides its value. A B-tree is at least half full.
    pub(crate) const ENTRY: usize = 2 * (size_of::<(K, Entry<V>)>() + size_of::<(u64, K)>());

    pub(crate) const fn new(limit: usize) -> Self {
        Self { entries: BTreeMap::new(), order: BTreeMap::new(), bytes: 0, limit, clock: 0 }
    }

    /// What all values together take.
    pub(crate) const fn bytes(&self) -> usize {
        self.bytes
    }

    /// Changes how much there is room for.
    pub(crate) fn set_limit(&mut self, limit: usize) {
        self.limit = limit;
        while self.bytes > self.limit
            && let Some((_, key)) = self.order.first_key_value()
        {
            self.remove(&key.clone());
        }
    }

    pub(crate) fn contains(&self, key: &K) -> bool {
        self.entries.get(key).is_some_and(|entry| entry.value.is_some())
    }

    pub(crate) fn get(&mut self, key: &K) -> Option<V> {
        let value = self.entries.get(key)?.value.clone()?;
        self.touch(key);
        Some(value)
    }

    /// Takes note that something was used that is here, or was.
    pub(crate) fn touch(&mut self, key: &K) {
        let Some(entry) = self.entries.get_mut(key) else { return };
        self.clock += 1;
        if entry.value.is_some() {
            self.order.remove(&entry.used);
            self.order.insert(self.clock, key.clone());
        }
        entry.before = entry.used;
        entry.used = self.clock;
    }

    /// Stores a value that takes `bytes` if there is room for it, or takes note that it was
    /// used if there is none.
    pub(crate) fn put(&mut self, key: K, bytes: usize, value: impl FnOnce() -> V) {
        self.remove(&key);
        let last = self.entries.get(&key).map_or(0, |entry| entry.used);
        let used_once_since = |entry: &Entry<V>| entry.before < last && last < entry.used;
        let mut room = self.limit.saturating_sub(self.bytes);
        let mut in_the_way = Vec::new();
        for other in self.order.values() {
            let Some(entry) = self.entries.get(other) else { continue };
            if room >= bytes || used_once_since(entry) {
                break;
            }
            room += entry.bytes;
            in_the_way.push(other.clone());
        }
        self.clock += 1;
        let fits = room >= bytes;
        if fits {
            for key in in_the_way {
                self.remove(&key);
            }
            self.bytes += bytes;
            self.order.insert(self.clock, key.clone());
        }
        let value = fits.then(value);
        self.entries.insert(key, Entry { value, bytes, used: self.clock, before: last });
        self.forget();
    }

    pub(crate) fn remove(&mut self, key: &K) {
        if let Some(entry) = self.entries.get_mut(key)
            && entry.value.take().is_some()
        {
            self.bytes -= entry.bytes;
            self.order.remove(&entry.used);
        }
    }

    /// Forgets what has not been here for long, once there is much of it. Not every time,
    /// because that would take time every time.
    fn forget(&mut self) {
        if (self.entries.len() - self.order.len()) as u64 > 2 * Self::MEMORY {
            let clock = self.clock;
            self.entries
                .retain(|_, entry| entry.value.is_some() || clock - entry.used < Self::MEMORY);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_was_not_used_for_longest_goes_first() {
        let mut cache = Cache::new(100);
        cache.put("a", 40, || 1);
        cache.put("b", 40, || 2);
        assert_eq!(cache.get(&"a"), Some(1));
        cache.put("c", 40, || 3);
        assert_eq!((cache.get(&"a"), cache.get(&"b"), cache.get(&"c")), (Some(1), None, Some(3)));
        cache.put("d", 101, || 4);
        assert_eq!(cache.get(&"d"), None, "larger than the cache");
        cache.put("e", 90, || 5);
        assert_eq!((cache.get(&"e"), cache.get(&"c")), (Some(5), None));
        assert_eq!(cache.bytes(), 90);
        cache.set_limit(89);
        assert_eq!((cache.get(&"e"), cache.bytes()), (None, 0));
    }

    /// Goes through things in this order. Returns how many were not there.
    fn missed(cache: &mut Cache<u32, ()>, keys: impl IntoIterator<Item = u32>) -> u32 {
        let mut missed = 0;
        for key in keys {
            if cache.get(&key).is_none() {
                cache.put(key, 1, || ());
                missed += 1;
            }
        }
        missed
    }

    /// How many of `count` things are found in each round of going through all of them.
    fn found(cache: &mut Cache<u32, ()>, count: u32, rounds: u32) -> Vec<u32> {
        (0..rounds).map(|_| count - missed(cache, 0..count)).collect()
    }

    #[test]
    fn a_round_that_is_too_long_finds_what_there_is_room_for() {
        assert_eq!(found(&mut Cache::new(100), 100, 3), [0, 100, 100]);
        assert_eq!(found(&mut Cache::new(100), 101, 3), [0, 100, 100], "not nothing");
        assert_eq!(found(&mut Cache::new(100), 400, 3), [0, 100, 100]);
    }

    #[test]
    fn what_is_new_or_comes_back_gets_in_at_once() {
        let mut cache = Cache::new(100);
        found(&mut cache, 100, 3);
        for key in 200..300 {
            cache.put(key, 1, || ());
            assert_eq!(cache.get(&key), Some(()), "it was never here before");
        }
        // Key 7 was here before all that is in the cache now.
        cache.put(7, 1, || ());
        assert_eq!(cache.get(&7), Some(()));
    }

    #[test]
    fn the_way_back_costs_no_more_than_the_way_there() {
        // Layers of ten things, each of which is needed twice in a row.
        let layer = |z: u32| (0..20).map(move |i| 10 * z + i % 10);
        for room in [10, 15, 20, 45] {
            let mut cache = Cache::new(room as usize);
            assert_eq!(missed(&mut cache, (0..20).flat_map(layer)), 200, "down");
            // The last layers are still here.
            let away = 20 - room / 10;
            let up = missed(&mut cache, (0..away).rev().flat_map(layer));
            assert!(up <= 10 * away, "{up} for {away} layers up, with room for {room}");
            let down = missed(&mut cache, (0..20).flat_map(layer));
            assert!(down <= 200, "{down} for the way down again, with room for {room}");
        }
    }

    #[test]
    fn a_note_is_a_use() {
        let mut cache = Cache::new(2);
        let here = |cache: &Cache<u32, ()>| [1, 2, 3].map(|key| cache.contains(&key));
        missed(&mut cache, [1, 2]);
        cache.touch(&1);
        missed(&mut cache, [3]);
        assert_eq!(here(&cache), [true, false, true]);
        // Without the note, it would be the turn of 1.
        cache.touch(&2);
        missed(&mut cache, [2]);
        assert_eq!(here(&cache), [false, true, true]);
    }

    #[test]
    fn the_past_is_forgotten() {
        let mut cache = Cache::new(1);
        for key in 0..100_000_u32 {
            cache.put(key, 1, || ());
            assert_eq!(cache.get(&key), Some(()), "what is here is not");
        }
        assert!(cache.entries.len() as u64 <= 2 * Cache::<u32, ()>::MEMORY + 1);
        assert_eq!(cache.order.len(), 1);
    }
}
