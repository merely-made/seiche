// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The site store: bricks that differ from a product-derived baseline,
//! content-addressed, under one revision, with a revision log at brick grain
//! (Isocosm rulings 330, 331, 1312; Seiche's hunk seams plan, S1).

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error as _};
use sha2::{Digest, Sha256};

use crate::{
    VoxelCellChange, VoxelChunkError, VoxelEdit, VoxelPatch, VoxelRegion, cell_count,
    split_voxel_address,
};

/// The domain that opens every brick address.
const BRICK_DOMAIN: &[u8] = b"nisus.brick";

/// A site's volume as the bricks that differ from a baseline the product
/// derives, keyed by chunk, their cells stored once per content address.
///
/// `nisus` never derives a baseline: each write takes a closure that answers
/// a chunk's baseline cells in Y-Z-X order. The revision log is projection
/// policy, kept for consumers that read changes by revision, and is neither
/// saved nor compared.
#[derive(Clone, Debug)]
pub struct SiteStore<T> {
    extent: [u32; 3],
    revision: u64,
    /// chunk: (content address, baseline address).
    deviations: BTreeMap<[i64; 3], ([u8; 32], [u8; 32])>,
    /// address: (cells in Y-Z-X order, holder count).
    contents: BTreeMap<[u8; 32], (Box<[T]>, u32)>,
    /// (revision, chunks that write changed), oldest first.
    log: VecDeque<(u64, Box<[[i64; 3]]>)>,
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

/// A touched chunk's edit count and its edits by index: (local, value).
type StagedCells<T> = (usize, BTreeMap<usize, ([u32; 3], T)>);

/// A chunk touched by a write, staged before anything mutates.
struct Staged<T> {
    chunk: [i64; 3],
    requested: usize,
    baseline: [u8; 32],
    changes: Vec<VoxelCellChange<T>>,
    cells: Vec<T>,
}

impl<T: Clone + Eq + Serialize> SiteStore<T> {
    /// An empty store: every brick reads as its baseline, at revision 0.
    ///
    /// # Errors
    ///
    /// Refuses an extent with a zero axis (`EmptyExtent`), an axis past
    /// `i32::MAX` (`ExtentTooLarge`) or a cell count past `usize`
    /// (`CellCountOverflow`).
    pub fn new(extent: [u32; 3], retain: usize) -> Result<Self, VoxelChunkError> {
        cell_count(extent)?;
        Ok(Self {
            extent,
            revision: 0,
            deviations: BTreeMap::new(),
            contents: BTreeMap::new(),
            log: VecDeque::new(),
            retain,
        })
    }

    pub const fn extent(&self) -> [u32; 3] {
        self.extent
    }

    pub const fn revision(&self) -> u64 {
        self.revision
    }

    /// Log entries kept; a loaded store keeps none until this is set.
    pub const fn retain(&self) -> usize {
        self.retain
    }

    /// Set how many log entries are kept, trimming the oldest.
    pub fn set_retain(&mut self, retain: usize) {
        self.retain = retain;
        self.trim_log();
    }

    /// A chunk's deviation cells in Y-Z-X order; `None` reads its baseline.
    pub fn deviation(&self, chunk: [i64; 3]) -> Option<&[T]> {
        let (content, _) = self.deviations.get(&chunk)?;
        self.contents.get(content).map(|(cells, _)| &cells[..])
    }

    /// One store cell; `None` reads the baseline.
    pub fn get(&self, cell: [i64; 3]) -> Option<&T> {
        let address = split_voxel_address(cell, self.extent).ok()?;
        let cells = self.deviation(address.chunk)?;
        cells.get(self.index(address.local))
    }

    /// Every deviation in chunk order.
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

    /// Write store cells under the revision, one patch per touched chunk in
    /// chunk order. `baseline` is called at most once per chunk per write,
    /// only for a touched chunk without a deviation, and answers its cells
    /// in Y-Z-X order.
    ///
    /// # Errors
    ///
    /// Refuses, leaving the store unchanged: a revision other than the
    /// current one (`StaleRevision`); more than `max_edits` edits
    /// (`BatchTooLarge`); a baseline the closure does not answer
    /// (`MissingBaseline`) or answers with the wrong cell count
    /// (`BaselineLength`); a changing write at `u64::MAX`
    /// (`RevisionOverflow`).
    ///
    /// # Panics
    ///
    /// When `T`'s own `Serialize` fails, which plain cell data cannot.
    #[allow(clippy::type_complexity)] // the patch list is the seam's contract
    pub fn apply_edits(
        &mut self,
        expected_revision: u64,
        max_edits: usize,
        edits: impl IntoIterator<Item = ([i64; 3], T)>,
        mut baseline: impl FnMut([i64; 3]) -> Option<Vec<T>>,
    ) -> Result<Vec<([i64; 3], VoxelPatch<T>)>, VoxelChunkError> {
        if expected_revision != self.revision {
            return Err(VoxelChunkError::StaleRevision {
                expected: expected_revision,
                actual: self.revision,
            });
        }
        let edits: Vec<_> = edits.into_iter().collect();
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

        // Nothing below refuses.
        let mut changed = Vec::new();
        let mut patches = Vec::with_capacity(staged.len());
        for chunk in staged {
            if !chunk.changes.is_empty() {
                let content = brick_address(self.extent, &chunk.cells);
                self.release(chunk.chunk);
                if content != chunk.baseline {
                    self.hold(content, chunk.cells);
                    self.deviations
                        .insert(chunk.chunk, (content, chunk.baseline));
                }
                changed.push(chunk.chunk);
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
            self.log.push_back((revision, changed.into_boxed_slice()));
            self.trim_log();
        }
        Ok(patches)
    }

    /// The chunks changed after a consumer's last-read `revision`.
    ///
    /// # Errors
    ///
    /// Refuses a revision past the store's (`LogAhead`) and one older than
    /// the log holds (`LogBehind`), after which the consumer rebuilds from
    /// [`Self::deviations`] and its baseline.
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
        let oldest = self
            .log
            .front()
            .map_or(self.revision, |(first, _)| first - 1);
        if revision < oldest {
            return Err(VoxelChunkError::LogBehind {
                since: revision,
                oldest,
            });
        }
        Ok(self
            .log
            .iter()
            .filter(|(entry, _)| *entry > revision)
            .flat_map(|(_, chunks)| chunks.iter().copied())
            .collect())
    }

    /// Patches as occupancy edits in store cells (`chunk * extent + local`),
    /// omitting material-only changes.
    ///
    /// # Errors
    ///
    /// Refuses a store cell outside `i32` on any axis (`StoreCellTooLarge`).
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

    /// Each touched chunk's cells after the edits, in chunk order; nothing
    /// mutates.
    fn stage(
        &self,
        edits: Vec<([i64; 3], T)>,
        baseline: &mut impl FnMut([i64; 3]) -> Option<Vec<T>>,
    ) -> Result<Vec<Staged<T>>, VoxelChunkError> {
        // chunk: (requested, index: (local, value)); a later edit replaces.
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
                    let cells = &self.contents[content].0;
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

    /// Drop a chunk's deviation, releasing its content.
    fn release(&mut self, chunk: [i64; 3]) {
        let Some((content, _)) = self.deviations.remove(&chunk) else {
            return;
        };
        if let Some((_, holders)) = self.contents.get_mut(&content) {
            *holders -= 1;
            if *holders == 0 {
                self.contents.remove(&content);
            }
        }
    }

    fn hold(&mut self, content: [u8; 32], cells: Vec<T>) {
        self.contents
            .entry(content)
            .or_insert_with(|| (cells.into_boxed_slice(), 0))
            .1 += 1;
    }

    fn trim_log(&mut self) {
        while self.log.len() > self.retain {
            self.log.pop_front();
        }
    }

    fn index(&self, local: [u32; 3]) -> usize {
        let [x, y, z] = local.map(|value| value as usize);
        let [ex, _, ez] = self.extent.map(|value| value as usize);
        (y * ez + z) * ex + x
    }
}

/// SHA-256 over `nisus.brick`, the extent as three little-endian `u32`, and
/// the postcard encoding of `cells` in Y-Z-X order.
///
/// # Panics
///
/// When `T`'s own `Serialize` fails, which plain cell data cannot.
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

/// Streams postcard's bytes into the hash, so no buffer is built.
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
            store
                .contents
                .insert(address, (cells.into_boxed_slice(), 0));
        }
        for (chunk, content, baseline) in wire.deviations {
            if !store.contents.contains_key(&content) {
                return Err(VoxelChunkError::DanglingAddress { chunk });
            }
            if let Some((previous, _)) = store.deviations.insert(chunk, (content, baseline))
                && let Some((_, held)) = store.contents.get_mut(&previous)
            {
                *held -= 1;
            }
            if let Some((_, held)) = store.contents.get_mut(&content) {
                *held += 1;
            }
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
