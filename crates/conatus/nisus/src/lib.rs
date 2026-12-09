// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! Generic revisioned voxel chunks, the site store and occupancy edits.
//!
//! This package owns value mechanics only: chunk coordinates, revision-gated
//! edits, dirty regions, a sparse store of the bricks that differ from a
//! product-derived baseline ([`SiteStore`]), and lowering material changes
//! into occupancy changes.
//! Products retain durable voxel identity and admission policy; spatial
//! runtimes decide how accepted occupancy edits affect colliders.

use std::{collections::BTreeMap, error::Error, fmt};

use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error as _};

mod store;
pub use store::{SiteStore, brick_address};

/// One backend-neutral occupancy edit in collider-local cell coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoxelEdit {
    pub cell: [i32; 3],
    pub filled: bool,
}

/// A world cell split into a product-owned chunk coordinate and chunk-local cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoxelAddress {
    pub chunk: [i64; 3],
    pub local: [u32; 3],
}

/// Split a world-space cell with Euclidean division, including negative cells.
pub fn split_voxel_address(
    cell: [i64; 3],
    chunk_extent: [u32; 3],
) -> Result<VoxelAddress, VoxelChunkError> {
    validate_extent(chunk_extent)?;
    let mut chunk = [0; 3];
    let mut local = [0; 3];
    for axis in 0..3 {
        let extent = i64::from(chunk_extent[axis]);
        chunk[axis] = cell[axis].div_euclid(extent);
        local[axis] = cell[axis].rem_euclid(extent) as u32;
    }
    Ok(VoxelAddress { chunk, local })
}

/// A chunk-local dirty box. `extent` is exclusive from `origin`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoxelRegion {
    pub origin: [u32; 3],
    pub extent: [u32; 3],
}

impl VoxelRegion {
    pub fn contains(self, cell: [u32; 3]) -> bool {
        (0..3).all(|axis| {
            cell[axis] >= self.origin[axis]
                && cell[axis] < self.origin[axis].saturating_add(self.extent[axis])
        })
    }

    fn covering<T>(changes: &[VoxelCellChange<T>]) -> Option<Self> {
        let first = changes.first()?.cell;
        let mut min = first;
        let mut max = first;
        for change in &changes[1..] {
            for axis in 0..3 {
                min[axis] = min[axis].min(change.cell[axis]);
                max[axis] = max[axis].max(change.cell[axis]);
            }
        }
        Some(Self {
            origin: min,
            extent: std::array::from_fn(|axis| max[axis] - min[axis] + 1),
        })
    }
}

/// One requested replacement in a chunk-local cell.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoxelCellEdit<T> {
    pub cell: [u32; 3],
    pub value: T,
}

/// One effective replacement, including the prior value for derived consumers.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoxelCellChange<T> {
    pub cell: [u32; 3],
    pub previous: T,
    pub value: T,
}

/// The effective result of one accepted, revision-gated chunk patch.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoxelPatch<T> {
    pub previous_revision: u64,
    pub revision: u64,
    pub requested: usize,
    pub changes: Vec<VoxelCellChange<T>>,
    pub dirty_regions: Vec<VoxelRegion>,
}

impl<T> VoxelPatch<T> {
    /// Lower material changes into collision edits, omitting material-only changes.
    pub fn occupancy_edits(
        &self,
        occupied: impl Fn(&T) -> bool,
    ) -> Result<Vec<VoxelEdit>, VoxelChunkError> {
        self.changes
            .iter()
            .map(|change| {
                let previous = occupied(&change.previous);
                let current = occupied(&change.value);
                if previous == current {
                    return Ok(None);
                }
                let mut cell = [0; 3];
                for (target, coordinate) in cell.iter_mut().zip(change.cell) {
                    *target = i32::try_from(coordinate).map_err(|_| {
                        VoxelChunkError::CellCoordinateTooLarge { cell: change.cell }
                    })?;
                }
                Ok(Some(VoxelEdit {
                    cell,
                    filled: current,
                }))
            })
            .filter_map(Result::transpose)
            .collect()
    }
}

/// Dense, opaque chunk storage with record-friendly revisions and disposable dirt.
///
/// A product owns the chunk's durable identity and decides which values are occupied.
/// Conatus supplies storage and patch mechanics only. Dirty regions are projection work
/// and are deliberately omitted from serialization and equality.
/// Serialized cells are ordered by Y, then Z, then X, with X contiguous, matching the
/// incumbent Mesocosm brick order. This CPU record layout is not a resident GPU ABI.
#[derive(Clone, Debug)]
pub struct VoxelChunk<T> {
    extent: [u32; 3],
    cells: Vec<T>,
    revision: u64,
    dirty_regions: Vec<VoxelRegion>,
}

impl<T: PartialEq> PartialEq for VoxelChunk<T> {
    fn eq(&self, other: &Self) -> bool {
        self.extent == other.extent && self.cells == other.cells && self.revision == other.revision
    }
}

impl<T: Eq> Eq for VoxelChunk<T> {}

impl<T: Clone> VoxelChunk<T> {
    pub fn new(extent: [u32; 3], empty: T) -> Result<Self, VoxelChunkError> {
        let count = cell_count(extent)?;
        let mut cells = Vec::new();
        cells
            .try_reserve_exact(count)
            .map_err(|_| VoxelChunkError::AllocationFailed { cells: count })?;
        cells.resize(count, empty);
        Ok(Self {
            extent,
            cells,
            revision: 0,
            dirty_regions: Vec::new(),
        })
    }
}

impl<T> VoxelChunk<T> {
    pub fn from_cells(
        extent: [u32; 3],
        cells: Vec<T>,
        revision: u64,
    ) -> Result<Self, VoxelChunkError> {
        let expected = cell_count(extent)?;
        if cells.len() != expected {
            return Err(VoxelChunkError::CellCountMismatch {
                expected,
                actual: cells.len(),
            });
        }
        Ok(Self {
            extent,
            cells,
            revision,
            dirty_regions: Vec::new(),
        })
    }

    pub const fn extent(&self) -> [u32; 3] {
        self.extent
    }

    pub const fn revision(&self) -> u64 {
        self.revision
    }

    pub fn get(&self, cell: [u32; 3]) -> Option<&T> {
        self.index(cell).map(|index| &self.cells[index])
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = ([u32; 3], &T)> {
        let extent = self.extent;
        self.cells.iter().enumerate().map(move |(index, value)| {
            let x = index % extent[0] as usize;
            let yz = index / extent[0] as usize;
            let z = yz % extent[2] as usize;
            let y = yz / extent[2] as usize;
            ([x as u32, y as u32, z as u32], value)
        })
    }

    pub fn occupied_cells(&self, occupied: impl Fn(&T) -> bool) -> Vec<[i32; 3]> {
        self.iter()
            .filter(|&(_, value)| occupied(value))
            .map(|(cell, _)| cell.map(|value| value as i32))
            .collect()
    }

    pub fn dirty_regions(&self) -> &[VoxelRegion] {
        &self.dirty_regions
    }

    pub fn drain_dirty_regions(&mut self) -> Vec<VoxelRegion> {
        std::mem::take(&mut self.dirty_regions)
    }

    pub fn apply_edits(
        &mut self,
        expected_revision: u64,
        max_edits: usize,
        edits: impl IntoIterator<Item = VoxelCellEdit<T>>,
    ) -> Result<VoxelPatch<T>, VoxelChunkError>
    where
        T: Clone + PartialEq,
    {
        if expected_revision != self.revision {
            return Err(VoxelChunkError::StaleRevision {
                expected: expected_revision,
                actual: self.revision,
            });
        }

        let edits: Vec<_> = edits.into_iter().collect();
        let requested = edits.len();
        if requested > max_edits {
            return Err(VoxelChunkError::BatchTooLarge {
                requested,
                limit: max_edits,
            });
        }

        let mut staged = BTreeMap::new();
        for edit in edits {
            let index = self
                .index(edit.cell)
                .ok_or(VoxelChunkError::CellOutOfBounds {
                    cell: edit.cell,
                    extent: self.extent,
                })?;
            staged.insert(index, edit);
        }

        let mut changes = Vec::new();
        for (index, edit) in staged {
            if self.cells[index] != edit.value {
                changes.push(VoxelCellChange {
                    cell: edit.cell,
                    previous: self.cells[index].clone(),
                    value: edit.value,
                });
            }
        }

        let previous_revision = self.revision;
        if changes.is_empty() {
            return Ok(VoxelPatch {
                previous_revision,
                revision: previous_revision,
                requested,
                changes,
                dirty_regions: Vec::new(),
            });
        }
        let revision = previous_revision
            .checked_add(1)
            .ok_or(VoxelChunkError::RevisionOverflow)?;
        let dirty = VoxelRegion::covering(&changes).expect("effective changes are non-empty");
        for change in &changes {
            let index = self.index(change.cell).expect("validated cell");
            self.cells[index] = change.value.clone();
        }
        self.revision = revision;
        self.dirty_regions.push(dirty);

        Ok(VoxelPatch {
            previous_revision,
            revision,
            requested,
            changes,
            dirty_regions: vec![dirty],
        })
    }

    fn index(&self, cell: [u32; 3]) -> Option<usize> {
        if (0..3).any(|axis| cell[axis] >= self.extent[axis]) {
            return None;
        }
        Some(
            ((cell[1] as usize * self.extent[2] as usize + cell[2] as usize)
                * self.extent[0] as usize)
                + cell[0] as usize,
        )
    }
}

#[derive(Serialize, Deserialize)]
struct VoxelChunkWire<T> {
    extent: [u32; 3],
    cells: Vec<T>,
    revision: u64,
}

#[derive(Serialize)]
struct VoxelChunkWireRef<'a, T> {
    extent: [u32; 3],
    cells: &'a [T],
    revision: u64,
}

impl<T: Serialize> Serialize for VoxelChunk<T> {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        VoxelChunkWireRef {
            extent: self.extent,
            cells: &self.cells,
            revision: self.revision,
        }
        .serialize(serializer)
    }
}

impl<'de, T: Deserialize<'de>> Deserialize<'de> for VoxelChunk<T> {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let wire = VoxelChunkWire::<T>::deserialize(deserializer)?;
        Self::from_cells(wire.extent, wire.cells, wire.revision).map_err(D::Error::custom)
    }
}

/// Why a chunk or site store refused.
///
/// The site store's: `LogBehind` (a consumer read at `since`, older than the
/// log answers; `oldest` is the oldest last-read revision it answers),
/// `LogAhead` (a read past the store's revision), `MissingBaseline` and
/// `BaselineLength` (the baseline closure answered nothing or the wrong cell
/// count), `AddressMismatch`, `DanglingAddress` and `UnheldContent` (a save
/// whose content does not hash to its address, a deviation naming absent
/// content, content no deviation names), `StoreCellTooLarge` (a store cell
/// outside collider coordinates).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VoxelChunkError {
    EmptyExtent,
    ExtentTooLarge {
        extent: [u32; 3],
    },
    CellCountOverflow {
        extent: [u32; 3],
    },
    CellCountMismatch {
        expected: usize,
        actual: usize,
    },
    AllocationFailed {
        cells: usize,
    },
    StaleRevision {
        expected: u64,
        actual: u64,
    },
    BatchTooLarge {
        requested: usize,
        limit: usize,
    },
    CellOutOfBounds {
        cell: [u32; 3],
        extent: [u32; 3],
    },
    CellCoordinateTooLarge {
        cell: [u32; 3],
    },
    RevisionOverflow,
    LogBehind {
        since: u64,
        oldest: u64,
    },
    LogAhead {
        since: u64,
        revision: u64,
    },
    MissingBaseline {
        chunk: [i64; 3],
    },
    BaselineLength {
        chunk: [i64; 3],
        expected: usize,
        actual: usize,
    },
    AddressMismatch {
        address: [u8; 32],
    },
    DanglingAddress {
        chunk: [i64; 3],
    },
    UnheldContent {
        address: [u8; 32],
    },
    StoreCellTooLarge {
        cell: [i64; 3],
    },
}

impl fmt::Display for VoxelChunkError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyExtent => formatter.write_str("voxel chunk extents must be non-zero"),
            Self::ExtentTooLarge { extent } => {
                write!(
                    formatter,
                    "voxel chunk extent exceeds collider coordinates: {extent:?}"
                )
            },
            Self::CellCountOverflow { extent } => {
                write!(
                    formatter,
                    "voxel chunk cell count overflows usize: {extent:?}"
                )
            },
            Self::CellCountMismatch { expected, actual } => write!(
                formatter,
                "voxel chunk expected {expected} cells but received {actual}"
            ),
            Self::AllocationFailed { cells } => {
                write!(formatter, "voxel chunk could not allocate {cells} cells")
            },
            Self::StaleRevision { expected, actual } => write!(
                formatter,
                "voxel patch expected revision {expected}, current revision is {actual}"
            ),
            Self::BatchTooLarge { requested, limit } => {
                write!(
                    formatter,
                    "voxel patch has {requested} edits, limit is {limit}"
                )
            },
            Self::CellOutOfBounds { cell, extent } => {
                write!(
                    formatter,
                    "voxel cell {cell:?} is outside extent {extent:?}"
                )
            },
            Self::CellCoordinateTooLarge { cell } => {
                write!(
                    formatter,
                    "voxel cell {cell:?} exceeds collider coordinates"
                )
            },
            Self::RevisionOverflow => formatter.write_str("voxel chunk revision overflow"),
            Self::LogBehind { since, oldest } => write!(
                formatter,
                "site store log answers reads from revision {oldest}, consumer read at {since}"
            ),
            Self::LogAhead { since, revision } => write!(
                formatter,
                "consumer read at revision {since}, past the site store's {revision}"
            ),
            Self::MissingBaseline { chunk } => {
                write!(formatter, "no baseline for site chunk {chunk:?}")
            },
            Self::BaselineLength {
                chunk,
                expected,
                actual,
            } => write!(
                formatter,
                "baseline for site chunk {chunk:?} has {actual} cells, expected {expected}"
            ),
            Self::AddressMismatch { address } => write!(
                formatter,
                "site content does not hash to its address {}",
                hex(address)
            ),
            Self::DanglingAddress { chunk } => write!(
                formatter,
                "site chunk {chunk:?} names content the store does not hold"
            ),
            Self::UnheldContent { address } => write!(
                formatter,
                "site content {} is held by no chunk",
                hex(address)
            ),
            Self::StoreCellTooLarge { cell } => {
                write!(
                    formatter,
                    "store cell {cell:?} exceeds collider coordinates"
                )
            },
        }
    }
}

impl Error for VoxelChunkError {}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn validate_extent(extent: [u32; 3]) -> Result<(), VoxelChunkError> {
    if extent.contains(&0) {
        return Err(VoxelChunkError::EmptyExtent);
    }
    if extent.iter().any(|value| *value > i32::MAX as u32) {
        return Err(VoxelChunkError::ExtentTooLarge { extent });
    }
    Ok(())
}

fn cell_count(extent: [u32; 3]) -> Result<usize, VoxelChunkError> {
    validate_extent(extent)?;
    extent
        .into_iter()
        .try_fold(1usize, |count, axis| count.checked_mul(axis as usize))
        .ok_or(VoxelChunkError::CellCountOverflow { extent })
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
