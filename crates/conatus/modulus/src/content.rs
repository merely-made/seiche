// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! Content grids in the brick atlas (Seiche's hunk seams plan, S4): each
//! content's bricks in atlas rows above a terrain map's, its pointer grid in a
//! page of a second pointer texture, the pool, shared by its instances.

use std::collections::{BTreeMap, BTreeSet};

use crate::{
    ATLAS_SLOTS_X, ATLAS_SLOTS_Z, AtlasLimits, BRICK_EDGE, BrickKey, BrickMapError,
    BrickProjectionRevision, BrickTraceSpace, zeroed,
};

mod pages;

use pages::Pages;

/// Slots in one atlas row.
const ROW_SLOTS: u32 = ATLAS_SLOTS_X * ATLAS_SLOTS_Z;
const BRICK_BYTES: usize = BRICK_EDGE.pow(3) as usize;

/// One resident content: its page origin and grid in pointer cells, and its
/// pointer per grid brick (X fastest, then Y, then Z; 0 for air).
type Resident = ([u32; 3], [u32; 3], Vec<u32>);

/// Contents keyed by 32 opaque bytes, their bricks in this map's atlas rows
/// and their pointer grids in the pool.
///
/// Slot `s` is atlas index `s - 1`, as in [`crate::BrickMap`]: a map from row
/// `f` over `n` rows owns slots `f * 256 + 1 ..= (f + n) * 256`, and a terrain
/// map of `f` rows uses at most slot `f * 256 - 1`, so one atlas texture holds
/// both. An all-air brick takes no slot and its pointer is 0.
#[derive(Clone, Debug)]
pub struct ContentMap {
    projection_revision: BrickProjectionRevision,
    first_row: u32,
    rows: u32,
    /// Pointer cells a side of the largest page, a power of two.
    page_edge: u32,
    /// The pool's extent, a power-of-two multiple of `page_edge` a side.
    pool: [u32; 3],
    /// The pool, X fastest, then Y, then Z.
    pointers: Vec<u32>,
    /// This map's rows, texel layout as `BrickMap`'s.
    atlas: Vec<u8>,
    resident: BTreeMap<[u8; 32], Resident>,
    pages: Pages,
    free_slots: BTreeSet<u32>,
}

/// One new content's admission, planned before any write.
struct Admission<'a> {
    address: [u8; 32],
    grid: [u32; 3],
    edge: u32,
    /// Each grid brick's bytes, `None` for air, in pointer order.
    bricks: Vec<Option<&'a [u8]>>,
}

impl ContentMap {
    /// An empty map of the rows holding `bricks` from `first_row` up, over a
    /// pool `pool_edge` pointer cells a side cut into pages of `page_edge`.
    ///
    /// # Errors
    ///
    /// Refuses a page edge that is not a power of two, a pool edge that is
    /// not `page_edge` times a power of two or exceeds the limits' texture
    /// edge (`PoolExceeded`); rows past what the limits allow the shared
    /// atlas, by bytes or texture edge (`RowsExceeded`); buffers that cannot
    /// be allocated (`AllocationFailed`).
    pub fn with_limits(
        projection_revision: BrickProjectionRevision,
        first_row: u32,
        bricks: usize,
        page_edge: u32,
        pool_edge: u32,
        limits: AtlasLimits,
    ) -> Result<Self, BrickMapError> {
        let maximum = limits.max_texture_dimension_3d;
        if !page_edge.is_power_of_two()
            || !pool_edge.is_power_of_two()
            || pool_edge < page_edge
            || pool_edge > maximum
        {
            return Err(BrickMapError::PoolExceeded { pool_edge, maximum });
        }
        let rows = u32::try_from(bricks.div_ceil(ROW_SLOTS as usize).max(1)).unwrap_or(u32::MAX);
        let total = first_row.saturating_add(rows);
        if total > limits.max_rows() {
            return Err(BrickMapError::RowsExceeded {
                rows: total,
                maximum: limits.max_rows(),
            });
        }
        let cells =
            (pool_edge as usize)
                .checked_pow(3)
                .ok_or(BrickMapError::PointerVolumeOverflow {
                    pointer_extent: [pool_edge; 3],
                })?;
        let atlas_bytes = rows as usize * ROW_SLOTS as usize * BRICK_BYTES;
        let first_slot = first_row * ROW_SLOTS + 1;
        Ok(Self {
            projection_revision,
            first_row,
            rows,
            page_edge,
            pool: [pool_edge; 3],
            pointers: zeroed(cells)?,
            atlas: zeroed(atlas_bytes)?,
            resident: BTreeMap::new(),
            pages: Pages::new(page_edge, pool_edge),
            free_slots: (first_slot..first_slot + rows * ROW_SLOTS).collect(),
        })
    }

    /// Make the wanted contents resident, nearest first.
    ///
    /// `wanted` is (address, grid in bricks) in priority order; repeats are
    /// ignored. `brick` answers a grid brick's bytes in Y-Z-X order. Resident
    /// contents not wanted are evicted. A resident content keeps its page and
    /// slots; a new one is admitted when a page and its slots are free, and
    /// otherwise resident contents later in `wanted` are evicted, latest
    /// first, until it fits. If it would not fit with all of them gone, none
    /// is evicted and it is skipped: the host draws its mip, then its
    /// sprite. Everything is decided before any write. An unchanged set is a
    /// no-op; a changed one must advance the projection revision.
    ///
    /// Returns the contents this call made resident, in priority order:
    /// their pointer boxes and slots need uploading.
    ///
    /// # Errors
    ///
    /// Refuses, changing nothing: a grid past the page edge on any axis
    /// (`ContentTooLarge`); a brick the closure does not answer
    /// (`MissingBrick`, keyed by its grid coordinate) or answers with the
    /// wrong length (`InvalidBrickLength`); a changed set without an
    /// advanced revision (`ProjectionNotAdvanced`).
    pub fn retarget<'a>(
        &mut self,
        revision: BrickProjectionRevision,
        wanted: impl IntoIterator<Item = ([u8; 32], [u32; 3])>,
        mut brick: impl FnMut([u8; 32], [u32; 3]) -> Option<&'a [u8]>,
    ) -> Result<Vec<[u8; 32]>, BrickMapError> {
        let mut seen = BTreeSet::new();
        let wanted: Vec<_> = wanted
            .into_iter()
            .filter(|(address, _)| seen.insert(*address))
            .collect();

        let mut pages = self.pages.clone();
        let mut free = self.free_slots.len();
        let mut keep: BTreeMap<[u8; 32], usize> = BTreeMap::new();
        for (address, (page, grid, pointers)) in &self.resident {
            if seen.contains(address) {
                keep.insert(*address, slots_held(pointers));
            } else {
                pages.give(*page, Pages::edge_for(*grid));
                free += slots_held(pointers);
            }
        }
        let mut admitted: Vec<(Admission<'a>, [u32; 3])> = Vec::new();
        for (index, (address, grid)) in wanted.iter().enumerate() {
            if keep.contains_key(address) {
                continue;
            }
            if grid.iter().any(|axis| *axis > self.page_edge || *axis == 0) {
                return Err(BrickMapError::ContentTooLarge {
                    grid: *grid,
                    page_edge: self.page_edge,
                });
            }
            let admission = fetch(*address, *grid, &mut brick)?;
            let need = admission.bricks.iter().flatten().count();
            // Resident contents later in `wanted`, latest first.
            let later: Vec<_> = wanted[index + 1..]
                .iter()
                .rev()
                .filter(|(other, _)| keep.contains_key(other))
                .map(|(other, _)| *other)
                .collect();
            let mut trial = pages.clone();
            let mut trial_free = free;
            for other in &later {
                let (page, grid, _) = &self.resident[other];
                trial.give(*page, Pages::edge_for(*grid));
                trial_free += keep[other];
            }
            if trial_free < need || trial.take(admission.edge).is_none() {
                continue;
            }
            let mut evict = later.into_iter();
            while free < need || pages.clone().take(admission.edge).is_none() {
                let other = evict.next().expect("it fits with all of them gone");
                let (page, grid, _) = &self.resident[&other];
                pages.give(*page, Pages::edge_for(*grid));
                free += keep.remove(&other).expect("resident");
            }
            let page = pages.take(admission.edge).expect("checked to fit");
            free -= need;
            admitted.push((admission, page));
        }

        let unchanged = admitted.is_empty() && keep.len() == self.resident.len();
        if unchanged {
            return Ok(Vec::new());
        }
        if revision.0 <= self.projection_revision.0 {
            return Err(BrickMapError::ProjectionNotAdvanced {
                current: self.projection_revision.0,
                offered: revision.0,
            });
        }

        let loaded = admitted
            .iter()
            .map(|(admission, _)| admission.address)
            .collect();
        self.apply(&keep, pages, admitted);
        self.projection_revision = revision;
        Ok(loaded)
    }

    /// Replays a plan [`retarget`](Self::retarget) checked: evicts what
    /// `keep` leaves out, takes `pages`, and loads `admitted` in priority
    /// order into the lowest free slots. Nothing here refuses.
    fn apply(
        &mut self,
        keep: &BTreeMap<[u8; 32], usize>,
        pages: Pages,
        admitted: Vec<(Admission<'_>, [u32; 3])>,
    ) {
        let evicted: Vec<_> = self
            .resident
            .keys()
            .filter(|address| !keep.contains_key(*address))
            .copied()
            .collect();
        for address in evicted {
            let (page, grid, pointers) = self.resident.remove(&address).expect("resident");
            self.write_box(page, grid, |_| 0);
            self.free_slots
                .extend(pointers.into_iter().filter(|slot| *slot != 0));
        }
        self.pages = pages;
        for (admission, page) in admitted {
            let mut pointers = Vec::with_capacity(admission.bricks.len());
            for raw in &admission.bricks {
                let slot = match raw {
                    Some(raw) => {
                        let slot = self
                            .free_slots
                            .pop_first()
                            .expect("the plan reserved these slots");
                        self.write_slot(slot, raw);
                        slot
                    },
                    None => 0,
                };
                pointers.push(slot);
            }
            let grid = admission.grid;
            self.write_box(page, grid, |index| pointers[index]);
            self.resident
                .insert(admission.address, (page, grid, pointers));
        }
    }

    /// A resident content's trace space: content-local voxels from the
    /// origin, its page as the pointer base.
    pub fn space(&self, address: [u8; 32]) -> Option<BrickTraceSpace> {
        let (page, grid, _) = self.resident.get(&address)?;
        Some(BrickTraceSpace {
            world_min: [0.0; 4],
            pointer_extent: [grid[0], grid[1], grid[2], 0],
            atlas_slots: [ATLAS_SLOTS_X, self.first_row + self.rows, ATLAS_SLOTS_Z, 0],
            pointer_base: [page[0], page[1], page[2], 0],
        })
    }

    /// A resident content's pointer per grid brick, X fastest, then Y, then
    /// Z; 0 for air.
    pub fn slots(&self, address: [u8; 32]) -> Option<&[u32]> {
        self.resident
            .get(&address)
            .map(|(_, _, pointers)| &pointers[..])
    }

    /// A content-local voxel's material, read as `brick_material_at` reads
    /// the textures; 0 outside the grid or for a content not resident.
    pub fn material_at(&self, address: [u8; 32], voxel: [i32; 3]) -> u8 {
        let Some(space) = self.space(address) else {
            return 0;
        };
        let edge = BRICK_EDGE as i32;
        if voxel.iter().any(|axis| *axis < 0) {
            return 0;
        }
        let cell = voxel.map(|axis| axis / edge);
        if (0..3).any(|axis| cell[axis] >= space.pointer_extent[axis] as i32) {
            return 0;
        }
        let at: [u32; 3] = std::array::from_fn(|axis| cell[axis] as u32 + space.pointer_base[axis]);
        let Some(index) = self
            .pool_index(at)
            .and_then(|i| self.pointers[i].checked_sub(1))
        else {
            return 0;
        };
        let [sx, _, sz] = [space.atlas_slots[0], 0, space.atlas_slots[2]];
        let spot = [index % sx, index / (sx * sz), (index / sx) % sz];
        let texel: [u32; 3] =
            std::array::from_fn(|axis| spot[axis] * BRICK_EDGE + (voxel[axis] % edge) as u32);
        self.texel(texel).unwrap_or(0)
    }

    pub fn pointers(&self) -> &[u32] {
        &self.pointers
    }

    pub const fn pool_extent(&self) -> [u32; 3] {
        self.pool
    }

    /// This map's rows of the shared atlas, texel layout as `BrickMap`'s.
    pub fn atlas(&self) -> &[u8] {
        &self.atlas
    }

    /// This map's rows' extent in texels.
    pub const fn atlas_extent(&self) -> [u32; 3] {
        [
            ATLAS_SLOTS_X * BRICK_EDGE,
            self.rows * BRICK_EDGE,
            ATLAS_SLOTS_Z * BRICK_EDGE,
        ]
    }

    /// Where this map's rows start in the shared atlas texture.
    pub const fn atlas_origin(&self) -> [u32; 3] {
        [0, self.first_row * BRICK_EDGE, 0]
    }

    pub const fn projection_revision(&self) -> BrickProjectionRevision {
        self.projection_revision
    }

    /// `slot`'s atlas bytes in Z-Y-X order, X contiguous, for a slot this map
    /// owns.
    pub fn slot_texels(&self, slot: u32) -> Option<Vec<u8>> {
        let origin = self.slot_origin(slot)?;
        let mut out = Vec::with_capacity(BRICK_BYTES);
        for z in 0..BRICK_EDGE {
            for y in 0..BRICK_EDGE {
                for x in 0..BRICK_EDGE {
                    out.push(self.texel([origin[0] + x, origin[1] + y, origin[2] + z])?);
                }
            }
        }
        Some(out)
    }

    /// A slot's texel origin in the shared atlas, for a slot this map owns.
    fn slot_origin(&self, slot: u32) -> Option<[u32; 3]> {
        let first = self.first_row * ROW_SLOTS + 1;
        if slot < first || slot >= first + self.rows * ROW_SLOTS {
            return None;
        }
        let index = slot - 1;
        let x = index % ATLAS_SLOTS_X;
        let z = (index / ATLAS_SLOTS_X) % ATLAS_SLOTS_Z;
        let y = index / ROW_SLOTS;
        Some([x * BRICK_EDGE, y * BRICK_EDGE, z * BRICK_EDGE])
    }

    /// A shared-atlas texel in this map's rows.
    fn texel(&self, at: [u32; 3]) -> Option<u8> {
        let y = at[1].checked_sub(self.first_row * BRICK_EDGE)?;
        let [width, height, _] = self.atlas_extent();
        (y < height).then(|| self.atlas[((at[2] * height + y) * width + at[0]) as usize])
    }

    fn pool_index(&self, at: [u32; 3]) -> Option<usize> {
        let [w, h, d] = self.pool;
        (at[0] < w && at[1] < h && at[2] < d).then(|| ((at[2] * h + at[1]) * w + at[0]) as usize)
    }

    fn write_box(&mut self, page: [u32; 3], grid: [u32; 3], value: impl Fn(usize) -> u32) {
        for z in 0..grid[2] {
            for y in 0..grid[1] {
                for x in 0..grid[0] {
                    let index = ((z * grid[1] + y) * grid[0] + x) as usize;
                    let at = [page[0] + x, page[1] + y, page[2] + z];
                    let pool = self.pool_index(at).expect("pages lie in the pool");
                    self.pointers[pool] = value(index);
                }
            }
        }
    }

    fn write_slot(&mut self, slot: u32, raw: &[u8]) {
        let origin = self.slot_origin(slot).expect("a slot this map owns");
        let [width, height, _] = self.atlas_extent();
        let base_y = origin[1] - self.first_row * BRICK_EDGE;
        for z in 0..BRICK_EDGE {
            for y in 0..BRICK_EDGE {
                for x in 0..BRICK_EDGE {
                    let source = ((y * BRICK_EDGE + z) * BRICK_EDGE + x) as usize;
                    let destination =
                        (((origin[2] + z) * height + base_y + y) * width + origin[0] + x) as usize;
                    self.atlas[destination] = raw[source];
                }
            }
        }
    }
}

/// A new content's bricks, fetched and checked, in pointer order.
fn fetch<'a>(
    address: [u8; 32],
    grid: [u32; 3],
    brick: &mut impl FnMut([u8; 32], [u32; 3]) -> Option<&'a [u8]>,
) -> Result<Admission<'a>, BrickMapError> {
    let mut bricks = Vec::with_capacity((grid[0] * grid[1] * grid[2]) as usize);
    for z in 0..grid[2] {
        for y in 0..grid[1] {
            for x in 0..grid[0] {
                let key: BrickKey = [x as i16, y as i16, z as i16];
                let raw = brick(address, [x, y, z]).ok_or(BrickMapError::MissingBrick { key })?;
                if raw.len() != BRICK_BYTES {
                    return Err(BrickMapError::InvalidBrickLength {
                        key,
                        actual: raw.len(),
                        expected: BRICK_BYTES,
                    });
                }
                bricks.push(raw.iter().any(|material| *material != 0).then_some(raw));
            }
        }
    }
    Ok(Admission {
        address,
        grid,
        edge: Pages::edge_for(grid),
        bricks,
    })
}

fn slots_held(pointers: &[u32]) -> usize {
    pointers.iter().filter(|slot| **slot != 0).count()
}

#[cfg(test)]
#[path = "content_tests.rs"]
mod tests;
