//! Bounded block bookkeeping; GPU ownership stays with the disk worker.
struct CacheValue<T> {
    value: T,
    touched: u64,
}
pub(super) struct BlockCache<T> {
    entries: std::collections::HashMap<u64, CacheValue<T>>,
    order: std::collections::BTreeSet<(u64, u64)>,
    clock: u64,
    pub(super) limit: usize,
    pub(super) slot_bytes: usize,
}
impl<T> BlockCache<T> {
    pub(super) fn new(limit: usize, slot_bytes: usize) -> Self {
        Self {
            entries: Default::default(),
            order: Default::default(),
            clock: 0,
            limit,
            slot_bytes,
        }
    }
    pub(super) fn contains(&self, key: u64) -> bool {
        self.entries.contains_key(&key)
    }
    pub(super) fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
    }
    pub(super) fn bytes(&self) -> usize {
        self.entries.len() * self.slot_bytes
    }
    pub(super) fn get_mut(&mut self, key: u64) -> Option<&mut T> {
        let entry = self.entries.get_mut(&key)?;
        self.order.remove(&(entry.touched, key));
        self.clock = self.clock.wrapping_add(1);
        entry.touched = self.clock;
        self.order.insert((entry.touched, key));
        Some(&mut entry.value)
    }
    pub(super) fn insert(&mut self, key: u64, value: T) {
        debug_assert!(self.bytes() + self.slot_bytes <= self.limit);
        debug_assert!(!self.entries.contains_key(&key));
        self.clock = self.clock.wrapping_add(1);
        self.entries.insert(
            key,
            CacheValue {
                value,
                touched: self.clock,
            },
        );
        self.order.insert((self.clock, key));
    }
    pub(super) fn evict(&mut self, pinned: &std::collections::HashSet<u64>) -> Option<T> {
        let &(touched, key) = self.order.iter().find(|(_, key)| !pinned.contains(key))?;
        self.order.remove(&(touched, key));
        self.entries.remove(&key).map(|e| e.value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lru_eviction_respects_pending_hits_and_releases_capacity() {
        let mut cache = BlockCache::new(20, 10);
        cache.insert(100, "first");
        cache.insert(200, "second");
        assert_eq!(cache.get_mut(100).copied(), Some("first"));
        let pinned = [200].into_iter().collect();
        assert_eq!(cache.evict(&pinned), Some("first"));
        assert_eq!(cache.bytes(), 10);
        assert_eq!(cache.evict(&pinned), None);
        cache.insert(300, "third");
        assert_eq!(cache.get_mut(200).copied(), Some("second"));
        assert_eq!(cache.evict(&Default::default()), Some("third"));
        assert_eq!(cache.evict(&Default::default()), Some("second"));
        assert_eq!(cache.bytes(), 0);
        assert!(cache.order.is_empty());
    }
}
