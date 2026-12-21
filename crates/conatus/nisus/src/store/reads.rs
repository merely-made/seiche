use super::*;
use std::mem::size_of_val;

#[derive(Clone, Debug)]
pub struct Root(Arc<()>);

impl Root {
    pub(super) fn new() -> Self {
        Self(Arc::new(()))
    }
    fn bytes(&self, seen: &mut BTreeSet<usize>) -> usize {
        usize::from(seen.insert(Arc::as_ptr(&self.0) as usize)) * 2 * size_of::<usize>()
    }
}

impl PartialEq for Root {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}
impl Eq for Root {}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct Entry {
    pub before: Root,
    pub changes: Tree<[i64; 3], u64>,
}

pub type Patches<T> = Vec<([i64; 3], VoxelPatch<T>)>;

#[derive(Debug)]
pub struct Transaction<T> {
    expected: Root,
    candidate: SiteStore<T>,
    patches: Patches<T>,
}

impl<T> Transaction<T> {
    pub fn patches(&self) -> &Patches<T> {
        &self.patches
    }
    pub fn candidate(&self) -> &SiteStore<T> {
        &self.candidate
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BrickRange {
    pub min: [i64; 3],
    pub max: [i64; 3],
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Source {
    pub branch: u64,
    pub generator: u64,
}

#[derive(Debug, Clone)]
pub struct Subscription {
    source: Source,
    ranges: Vec<BrickRange>,
    properties: u64,
    revision: u64,
    root: Root,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Refresh {
    Rebuild(Vec<BrickRange>),
    Dirty(BTreeSet<[i64; 3]>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Retention {
    pub current_bytes: usize,
    pub retained_bytes: usize,
}

#[derive(Debug)]
pub struct RangeRead<'a, T> {
    pub visited: usize,
    matches: std::vec::IntoIter<([i64; 3], &'a [T])>,
}

impl<'a, T> Iterator for RangeRead<'a, T> {
    type Item = ([i64; 3], &'a [T]);
    fn next(&mut self) -> Option<Self::Item> {
        self.matches.next()
    }
}

impl<T: Clone + Eq + Serialize> SiteStore<T> {
    pub fn root(&self) -> Root {
        self.root.clone()
    }

    pub fn stage_edits(
        &self,
        expected: &Root,
        max_edits: usize,
        edits: impl IntoIterator<Item = ([i64; 3], T)>,
        baseline: impl FnMut([i64; 3]) -> Option<Vec<T>>,
        properties: impl Fn(&T, &T) -> u64,
    ) -> Result<Transaction<T>, VoxelChunkError> {
        if &self.root != expected {
            return Err(VoxelChunkError::StaleRoot);
        }
        let mut candidate = self.clone();
        let patches = candidate.write(max_edits, edits, baseline, properties)?;
        Ok(Transaction {
            expected: expected.clone(),
            candidate,
            patches,
        })
    }

    pub fn commit(&mut self, transaction: Transaction<T>) -> Result<Patches<T>, VoxelChunkError> {
        if self.root != transaction.expected {
            return Err(VoxelChunkError::StaleRoot);
        }
        *self = transaction.candidate;
        Ok(transaction.patches)
    }

    pub fn deviations_in(&self, min: [i64; 3], max: [i64; 3]) -> RangeRead<'_, T> {
        let mut visited = 0;
        let matches = self
            .deviations
            .range(min, max, &mut visited)
            .into_iter()
            .map(|(key, (content, _))| (*key, &self.contents.get(content).unwrap().0[..]))
            .collect::<Vec<_>>()
            .into_iter();
        RangeRead { visited, matches }
    }

    pub fn subscribe(
        &self,
        source: Source,
        ranges: Vec<BrickRange>,
        properties: u64,
    ) -> Subscription {
        Subscription {
            source,
            ranges,
            properties,
            revision: self.revision,
            root: self.root(),
        }
    }

    pub fn refresh(&self, source: Source, reader: &mut Subscription) -> Refresh {
        let previous = reader.revision;
        let same = reader.source == source
            && if previous == self.revision {
                self.root == reader.root
            } else {
                previous < self.revision
                    && self
                        .log
                        .get(&(previous + 1))
                        .is_some_and(|entry| entry.before == reader.root)
            };
        reader.source = source;
        reader.root = self.root();
        reader.revision = self.revision;
        if !same {
            return Refresh::Rebuild(reader.ranges.clone());
        }
        let mut dirty = BTreeSet::new();
        for revision in previous..self.revision {
            let entry = self.log.get(&(revision + 1)).unwrap();
            for range in &reader.ranges {
                for (chunk, flags) in entry.changes.range(range.min, range.max, &mut 0) {
                    if flags & reader.properties != 0 {
                        dirty.insert(*chunk);
                    }
                }
            }
        }
        Refresh::Dirty(dirty)
    }

    fn bytes(&self, seen: &mut BTreeSet<usize>) -> usize {
        self.root.bytes(seen)
            + self.deviations.bytes(seen, &|_, _| 0)
            + self.contents.bytes(seen, &|(cells, _), seen| {
                if seen.insert(cells.as_ptr() as usize) {
                    size_of_val(&cells[..]) + 2 * size_of::<usize>()
                } else {
                    0
                }
            })
            + self.log.bytes(seen, &|entry, seen| {
                entry.before.bytes(seen) + entry.changes.bytes(seen, &|_, _| 0)
            })
    }

    pub fn retention<'a>(&self, other_roots: impl IntoIterator<Item = &'a Self>) -> Retention
    where
        T: 'a,
    {
        let mut seen = BTreeSet::new();
        let current_bytes = self.bytes(&mut seen);
        let retained_bytes = other_roots.into_iter().map(|s| s.bytes(&mut seen)).sum();
        Retention {
            current_bytes,
            retained_bytes,
        }
    }
}
