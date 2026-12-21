use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

mod index;
pub mod reads;
use index::Tree;
use reads::{Entry, Patches, Root};

use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error as _};
use sha2::{Digest, Sha256};

use crate::{
    VoxelCellChange, VoxelChunkError, VoxelEdit, VoxelPatch, VoxelRegion, cell_count,
    split_voxel_address,
};

const BRICK_DOMAIN: &[u8] = b"nisus.brick";

#[derive(Clone, Debug)]
pub struct SiteStore<T> {
    extent: [u32; 3],
    revision: u64,
    root: Root,
    deviations: Tree<[i64; 3], ([u8; 32], [u8; 32])>,
    contents: Tree<[u8; 32], (Arc<[T]>, u32)>,
    log: Tree<u64, Entry>,
    retain: usize,
}

impl<T: PartialEq> PartialEq for SiteStore<T> {
    fn eq(&self, other: &Self) -> bool {
        self.extent == other.extent
            && self.revision == other.revision
            && self.deviations == other.deviations
            && self.contents == other.contents
    }
}

impl<T: Eq> Eq for SiteStore<T> {}

type StagedCells<T> = (usize, BTreeMap<usize, ([u32; 3], T)>);

struct Staged<T> {
    chunk: [i64; 3],
    requested: usize,
    baseline: [u8; 32],
    changes: Vec<VoxelCellChange<T>>,
    cells: Vec<T>,
}

impl<T: Clone + Eq + Serialize> SiteStore<T> {
    pub fn new(extent: [u32; 3], retain: usize) -> Result<Self, VoxelChunkError> {
        cell_count(extent)?;
        Ok(Self {
            extent,
            revision: 0,
            root: Root::new(),
            deviations: Tree::default(),
            contents: Tree::default(),
            log: Tree::default(),
            retain,
        })
    }

    pub const fn extent(&self) -> [u32; 3] {
        self.extent
    }

    pub const fn revision(&self) -> u64 {
        self.revision
    }

    pub const fn retain(&self) -> usize {
        self.retain
    }

    pub fn set_retain(&mut self, retain: usize) {
        if retain == self.retain {
            return;
        }
        self.root = Root::new();
        self.retain = retain;
        self.trim_log();
    }

    pub fn deviation(&self, chunk: [i64; 3]) -> Option<&[T]> {
        let (content, _) = self.deviations.get(&chunk)?;
        self.contents.get(content).map(|(cells, _)| &cells[..])
    }

    pub fn get(&self, cell: [i64; 3]) -> Option<&T> {
        let address = split_voxel_address(cell, self.extent).ok()?;
        let cells = self.deviation(address.chunk)?;
        cells.get(self.index(address.local))
    }

    pub fn deviations(&self) -> impl Iterator<Item = ([i64; 3], &[T])> {
        self.deviations.iter().filter_map(|(chunk, (content, _))| {
            self.contents
                .get(content)
                .map(|(cells, _)| (*chunk, &cells[..]))
        })
    }

    pub fn deviation_count(&self) -> usize {
        self.deviations.len()
    }

    pub fn content_count(&self) -> usize {
        self.contents.len()
    }

    pub fn apply_edits(
        &mut self,
        expected_revision: u64,
        max_edits: usize,
        edits: impl IntoIterator<Item = ([i64; 3], T)>,
        baseline: impl FnMut([i64; 3]) -> Option<Vec<T>>,
    ) -> Result<Patches<T>, VoxelChunkError> {
        if expected_revision != self.revision {
            return Err(VoxelChunkError::StaleRevision {
                expected: expected_revision,
                actual: self.revision,
            });
        }
        let tx = self.stage_edits(&self.root, max_edits, edits, baseline, |_, _| u64::MAX)?;
        self.commit(tx)
    }

    fn write(
        &mut self,
        max_edits: usize,
        edits: impl IntoIterator<Item = ([i64; 3], T)>,
        mut baseline: impl FnMut([i64; 3]) -> Option<Vec<T>>,
        properties: impl Fn(&T, &T) -> u64,
    ) -> Result<Patches<T>, VoxelChunkError> {
        let edits: Vec<_> = edits
            .into_iter()
            .take(max_edits.saturating_add(1))
            .collect();
        if edits.len() > max_edits {
            return Err(VoxelChunkError::BatchTooLarge {
                requested: edits.len(),
                limit: max_edits,
            });
        }

        let staged = self.stage(edits, &mut baseline)?;

        let previous_revision = self.revision;
        let changing = staged.iter().any(|chunk| !chunk.changes.is_empty());
        let revision = if changing {
            previous_revision
                .checked_add(1)
                .ok_or(VoxelChunkError::RevisionOverflow)?
        } else {
            previous_revision
        };

        let mut changed = Tree::default();
        let mut patches = Vec::with_capacity(staged.len());
        for chunk in staged {
            if !chunk.changes.is_empty() {
                let content = brick_address(self.extent, &chunk.cells);
                self.release(chunk.chunk);
                if content != chunk.baseline {
                    self.hold(content, chunk.cells)?;
                    self.deviations
                        .insert(chunk.chunk, (content, chunk.baseline));
                }
                let flags = chunk
                    .changes
                    .iter()
                    .fold(0, |mask, c| mask | properties(&c.previous, &c.value));
                changed.insert(chunk.chunk, flags);
            }
            let dirty_regions = VoxelRegion::covering(&chunk.changes).into_iter().collect();
            patches.push((
                chunk.chunk,
                VoxelPatch {
                    previous_revision,
                    revision,
                    requested: chunk.requested,
                    changes: chunk.changes,
                    dirty_regions,
                },
            ));
        }
        if changing {
            self.revision = revision;
            if self.retain > 0 {
                self.log.insert(
                    revision,
                    Entry {
                        before: self.root(),
                        changes: changed,
                    },
                );
            }
            self.root = Root::new();
            self.trim_log();
        }
        Ok(patches)
    }

    pub fn changes_since(&self, revision: u64) -> Result<BTreeSet<[i64; 3]>, VoxelChunkError> {
        if revision == self.revision {
            return Ok(BTreeSet::new());
        }
        if revision > self.revision {
            return Err(VoxelChunkError::LogAhead {
                since: revision,
                revision: self.revision,
            });
        }
        let oldest = self.revision - self.log.len() as u64;
        if revision < oldest {
            return Err(VoxelChunkError::LogBehind {
                since: revision,
                oldest,
            });
        }
        let mut dirty = BTreeSet::new();
        for n in revision..self.revision {
            dirty.extend(
                self.log
                    .get(&(n + 1))
                    .unwrap()
                    .changes
                    .iter()
                    .map(|(chunk, _)| *chunk),
            );
        }
        Ok(dirty)
    }

    pub fn occupancy_edits(
        &self,
        patches: &[([i64; 3], VoxelPatch<T>)],
        occupied: impl Fn(&T) -> bool,
    ) -> Result<Vec<VoxelEdit>, VoxelChunkError> {
        let mut edits = Vec::new();
        for (chunk, patch) in patches {
            for change in &patch.changes {
                let filled = occupied(&change.value);
                if occupied(&change.previous) == filled {
                    continue;
                }
                let wide: [i128; 3] = std::array::from_fn(|axis| {
                    i128::from(chunk[axis]) * i128::from(self.extent[axis])
                        + i128::from(change.cell[axis])
                });
                let narrow = wide.map(i32::try_from);
                if narrow.iter().any(Result::is_err) {
                    return Err(VoxelChunkError::StoreCellTooLarge {
                        cell: wide.map(|value| {
                            i64::try_from(value).unwrap_or(if value < 0 {
                                i64::MIN
                            } else {
                                i64::MAX
                            })
                        }),
                    });
                }
                edits.push(VoxelEdit {
                    cell: narrow.map(|value| value.unwrap_or_default()),
                    filled,
                });
            }
        }
        Ok(edits)
    }

    fn stage(
        &self,
        edits: Vec<([i64; 3], T)>,
        baseline: &mut impl FnMut([i64; 3]) -> Option<Vec<T>>,
    ) -> Result<Vec<Staged<T>>, VoxelChunkError> {
        let mut by_chunk: BTreeMap<[i64; 3], StagedCells<T>> = BTreeMap::new();
        for (cell, value) in edits {
            let address = split_voxel_address(cell, self.extent)?;
            let index = self.index(address.local);
            let entry = by_chunk.entry(address.chunk).or_default();
            entry.0 += 1;
            entry.1.insert(index, (address.local, value));
        }

        let expected = cell_count(self.extent)?;
        let mut staged = Vec::with_capacity(by_chunk.len());
        for (chunk, (requested, cells_edited)) in by_chunk {
            let (mut cells, baseline_address) = match self.deviations.get(&chunk) {
                Some((content, baseline_address)) => {
                    let cells = &self.contents.get(content).unwrap().0;
                    (cells.to_vec(), *baseline_address)
                },
                None => {
                    let cells =
                        baseline(chunk).ok_or(VoxelChunkError::MissingBaseline { chunk })?;
                    if cells.len() != expected {
                        return Err(VoxelChunkError::BaselineLength {
                            chunk,
                            expected,
                            actual: cells.len(),
                        });
                    }
                    let address = brick_address(self.extent, &cells);
                    (cells, address)
                },
            };
            let mut changes = Vec::new();
            for (index, (local, value)) in cells_edited {
                if cells[index] != value {
                    let previous = std::mem::replace(&mut cells[index], value.clone());
                    changes.push(VoxelCellChange {
                        cell: local,
                        previous,
                        value,
                    });
                }
            }
            staged.push(Staged {
                chunk,
                requested,
                baseline: baseline_address,
                changes,
                cells,
            });
        }

        Ok(staged)
    }

    fn release(&mut self, chunk: [i64; 3]) {
        let Some((content, _)) = self.deviations.remove(&chunk) else {
            return;
        };
        if let Some((cells, holders)) = self.contents.remove(&content)
            && holders > 1
        {
            self.contents.insert(content, (cells, holders - 1));
        }
    }

    fn hold(&mut self, content: [u8; 32], cells: Vec<T>) -> Result<(), VoxelChunkError> {
        let (data, count) = self
            .contents
            .get(&content)
            .cloned()
            .unwrap_or_else(|| (Arc::from(cells), 0));
        self.contents.insert(
            content,
            (
                data,
                count
                    .checked_add(1)
                    .ok_or(VoxelChunkError::RevisionOverflow)?,
            ),
        );
        Ok(())
    }

    fn trim_log(&mut self) {
        while self.log.len() > self.retain {
            self.log
                .remove(&(self.revision - self.log.len() as u64 + 1));
        }
    }

    fn index(&self, local: [u32; 3]) -> usize {
        let [x, y, z] = local.map(|value| value as usize);
        let [ex, _, ez] = self.extent.map(|value| value as usize);
        (y * ez + z) * ex + x
    }
}

pub fn brick_address<T: Serialize>(extent: [u32; 3], cells: &[T]) -> [u8; 32] {
    let mut hash = Sha256::new();
    hash.update(BRICK_DOMAIN);
    for axis in extent {
        hash.update(axis.to_le_bytes());
    }
    postcard::serialize_with_flavor(cells, HashFlavor(hash))
        .expect("cell data serializes")
        .finalize()
        .into()
}

struct HashFlavor(Sha256);

impl postcard::ser_flavors::Flavor for HashFlavor {
    type Output = Sha256;

    fn try_extend(&mut self, data: &[u8]) -> postcard::Result<()> {
        self.0.update(data);
        Ok(())
    }

    fn try_push(&mut self, data: u8) -> postcard::Result<()> {
        self.0.update([data]);
        Ok(())
    }

    fn finalize(self) -> postcard::Result<Sha256> {
        Ok(self.0)
    }
}

#[derive(Serialize, Deserialize)]
struct SiteStoreWire<T> {
    extent: [u32; 3],
    revision: u64,
    deviations: Vec<([i64; 3], [u8; 32], [u8; 32])>,
    contents: Vec<([u8; 32], Vec<T>)>,
}

#[derive(Serialize)]
struct SiteStoreWireRef<'a, T> {
    extent: [u32; 3],
    revision: u64,
    deviations: Vec<([i64; 3], [u8; 32], [u8; 32])>,
    contents: Vec<([u8; 32], &'a [T])>,
}

impl<T: Serialize> Serialize for SiteStore<T> {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        SiteStoreWireRef {
            extent: self.extent,
            revision: self.revision,
            deviations: self
                .deviations
                .iter()
                .map(|(chunk, (content, baseline))| (*chunk, *content, *baseline))
                .collect(),
            contents: self
                .contents
                .iter()
                .map(|(address, (cells, _))| (*address, &cells[..]))
                .collect(),
        }
        .serialize(serializer)
    }
}

impl<'de, T: Deserialize<'de> + Clone + Eq + Serialize> Deserialize<'de> for SiteStore<T> {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let wire = SiteStoreWire::<T>::deserialize(deserializer)?;
        SiteStore::from_wire(wire).map_err(D::Error::custom)
    }
}

impl<T: Clone + Eq + Serialize> SiteStore<T> {
    fn from_wire(wire: SiteStoreWire<T>) -> Result<Self, VoxelChunkError> {
        let mut store = Self::new(wire.extent, 0)?;
        store.revision = wire.revision;
        let expected = cell_count(wire.extent)?;
        for (address, cells) in wire.contents {
            if cells.len() != expected {
                return Err(VoxelChunkError::CellCountMismatch {
                    expected,
                    actual: cells.len(),
                });
            }
            if brick_address(wire.extent, &cells) != address {
                return Err(VoxelChunkError::AddressMismatch { address });
            }
            store.contents.insert(address, (Arc::from(cells), 0));
        }
        for (chunk, content, baseline) in wire.deviations {
            let Some((cells, held)) = store.contents.get(&content).cloned() else {
                return Err(VoxelChunkError::DanglingAddress { chunk });
            };
            if content == baseline
                || store
                    .deviations
                    .insert(chunk, (content, baseline))
                    .is_some()
            {
                return Err(VoxelChunkError::AddressMismatch { address: content });
            }
            store.contents.insert(
                content,
                (
                    cells,
                    held.checked_add(1)
                        .ok_or(VoxelChunkError::RevisionOverflow)?,
                ),
            );
        }
        if let Some((address, _)) = store
            .contents
            .iter()
            .find(|(_, (_, holders))| *holders == 0)
        {
            return Err(VoxelChunkError::UnheldContent { address: *address });
        }
        Ok(store)
    }
}

#[cfg(test)]
#[path = "store_tests.rs"]
mod tests;
