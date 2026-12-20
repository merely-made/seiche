use std::collections::{BTreeMap, BTreeSet};

use crate::{
    ATLAS_SLOTS_X, ATLAS_SLOTS_Z, AtlasLimits, BRICK_EDGE, BrickKey, BrickMapError,
    BrickProjectionRevision, MAX_BRICKS, atlas_extent, bounds, limits, zeroed,
};

#[derive(Clone, Debug)]
pub struct BrickMap {
    pub(crate) projection_revision: BrickProjectionRevision,
    pub(crate) origin: BrickKey,
    pub(crate) pointer_extent: [u32; 3],
    pub(crate) slots: [u32; 3],
    pub(crate) pointers: Vec<u32>,
    pub(crate) atlas: Vec<u8>,
    pub(crate) key_slots: BTreeMap<BrickKey, u32>,
}

impl BrickMap {
    pub fn from_keys<'a>(
        projection_revision: BrickProjectionRevision,
        keys: impl IntoIterator<Item = BrickKey>,
        mut brick: impl FnMut(BrickKey) -> Option<&'a [u8]>,
    ) -> Result<Self, BrickMapError> {
        let keys: Vec<_> = keys
            .into_iter()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        if keys.len() > MAX_BRICKS {
            return Err(BrickMapError::TooManyBricks {
                actual: keys.len(),
                maximum: MAX_BRICKS,
            });
        }

        let (origin, pointer_extent) = bounds(&keys);
        let pointer_len = pointer_extent
            .into_iter()
            .try_fold(1usize, |total, axis| total.checked_mul(axis as usize))
            .ok_or(BrickMapError::PointerVolumeOverflow { pointer_extent })?;
        let pointers = zeroed(pointer_len)?;

        let slot_count = keys.len() as u32 + 1;
        let slots = [
            ATLAS_SLOTS_X,
            slot_count.div_ceil(ATLAS_SLOTS_X * ATLAS_SLOTS_Z).max(1),
            ATLAS_SLOTS_Z,
        ];
        let atlas_extent = atlas_extent(slots);
        let atlas_len = atlas_extent
            .into_iter()
            .try_fold(1usize, |total, axis| total.checked_mul(axis as usize))
            .expect("the fixed atlas bounds fit usize");
        let key_slots = keys
            .iter()
            .enumerate()
            .map(|(index, key)| (*key, index as u32 + 1))
            .collect();
        let mut map = Self {
            projection_revision,
            origin,
            pointer_extent,
            slots,
            pointers,
            atlas: vec![0; atlas_len],
            key_slots,
        };
        map.refresh(keys, &mut brick)?;
        Ok(map)
    }

    pub fn refresh<'a>(
        &mut self,
        changed: impl IntoIterator<Item = BrickKey>,
        mut brick: impl FnMut(BrickKey) -> Option<&'a [u8]>,
    ) -> Result<Vec<u32>, BrickMapError> {
        let mut staged = BTreeMap::new();
        for key in changed {
            let Some(&slot) = self.key_slots.get(&key) else {
                return Err(BrickMapError::UnknownKey { key });
            };
            let raw = brick(key).ok_or(BrickMapError::MissingBrick { key })?;
            if raw.len() != BRICK_EDGE.pow(3) as usize {
                return Err(BrickMapError::InvalidBrickLength {
                    key,
                    actual: raw.len(),
                    expected: BRICK_EDGE.pow(3) as usize,
                });
            }
            staged.insert(slot, (key, raw));
        }

        for (&slot, &(key, raw)) in &staged {
            let pointer = self.pointer_index(key);
            self.pointers[pointer] = u32::from(raw.iter().any(|material| *material != 0)) * slot;
            self.write_slot(slot, raw);
        }
        Ok(staged.into_keys().collect())
    }

    pub fn with_capacity(
        projection_revision: BrickProjectionRevision,
        capacity_rows: u32,
        pointer_extent: [u32; 3],
    ) -> Result<Self, BrickMapError> {
        let rows = capacity_rows.max(1);
        if rows > AtlasLimits::DEFAULT.max_rows() {
            return Err(BrickMapError::TooManyBricks {
                actual: limits::bricks_in(rows),
                maximum: MAX_BRICKS,
            });
        }
        Self::capacity_fixed(projection_revision, rows, pointer_extent)
    }

    pub fn with_limits(
        projection_revision: BrickProjectionRevision,
        bricks: usize,
        pointer_extent: [u32; 3],
        limits: AtlasLimits,
    ) -> Result<Self, BrickMapError> {
        let rows = limits
            .rows_for(bricks)
            .ok_or(BrickMapError::TooManyBricks {
                actual: bricks,
                maximum: limits.max_bricks(),
            })?;
        let maximum = limits.max_texture_dimension_3d;
        if pointer_extent.iter().any(|axis| *axis > maximum) {
            return Err(BrickMapError::TextureDimensionExceeded {
                pointer_extent,
                maximum,
            });
        }
        Self::capacity_fixed(projection_revision, rows, pointer_extent)
    }

    fn capacity_fixed(
        projection_revision: BrickProjectionRevision,
        rows: u32,
        pointer_extent: [u32; 3],
    ) -> Result<Self, BrickMapError> {
        let pointer_len = pointer_extent
            .into_iter()
            .try_fold(1usize, |total, axis| {
                total.checked_mul(axis as usize).filter(|_| axis > 0)
            })
            .ok_or(BrickMapError::PointerVolumeOverflow { pointer_extent })?;
        let slots = [ATLAS_SLOTS_X, rows, ATLAS_SLOTS_Z];
        let atlas_len = atlas_extent(slots)
            .into_iter()
            .try_fold(1usize, |total, axis| total.checked_mul(axis as usize))
            .expect("checked limits keep the atlas under 4 GiB");
        Ok(Self {
            projection_revision,
            origin: [0; 3],
            pointer_extent,
            slots,
            pointers: zeroed(pointer_len)?,
            atlas: zeroed(atlas_len)?,
            key_slots: BTreeMap::new(),
        })
    }

    pub const fn capacity(&self) -> usize {
        (self.slots[0] * self.slots[1] * self.slots[2] - 1) as usize
    }

    pub fn retarget<'a>(
        &mut self,
        projection_revision: BrickProjectionRevision,
        keys: impl IntoIterator<Item = BrickKey>,
        mut brick: impl FnMut(BrickKey) -> Option<&'a [u8]>,
    ) -> Result<RetargetDelta, BrickMapError> {
        let keys: BTreeSet<_> = keys.into_iter().collect();
        if keys.len() > self.capacity() {
            return Err(BrickMapError::TooManyBricks {
                actual: keys.len(),
                maximum: self.capacity(),
            });
        }
        if keys.iter().eq(self.key_slots.keys()) {
            return Ok(RetargetDelta {
                loaded_slots: Vec::new(),
                evicted: 0,
                retained: keys.len(),
            });
        }
        if projection_revision.0 <= self.projection_revision.0 {
            return Err(BrickMapError::ProjectionNotAdvanced {
                current: self.projection_revision.0,
                offered: projection_revision.0,
            });
        }
        let sorted: Vec<_> = keys.iter().copied().collect();
        let (origin, extent) = bounds(&sorted);
        if (0..3).any(|axis| extent[axis] > self.pointer_extent[axis]) {
            return Err(BrickMapError::ExtentExceeded {
                extent,
                maximum: self.pointer_extent,
            });
        }
        let loaded: Vec<_> = keys
            .iter()
            .filter(|key| !self.key_slots.contains_key(*key))
            .copied()
            .collect();
        let mut payloads = Vec::with_capacity(loaded.len());
        for key in &loaded {
            let raw = brick(*key).ok_or(BrickMapError::MissingBrick { key: *key })?;
            if raw.len() != BRICK_EDGE.pow(3) as usize {
                return Err(BrickMapError::InvalidBrickLength {
                    key: *key,
                    actual: raw.len(),
                    expected: BRICK_EDGE.pow(3) as usize,
                });
            }
            payloads.push(raw);
        }

        let mut occupancy: BTreeMap<BrickKey, bool> = BTreeMap::new();
        let mut retained_slots = BTreeSet::new();
        let previous: Vec<_> = self.key_slots.iter().map(|(k, s)| (*k, *s)).collect();
        let mut next_slots: BTreeMap<BrickKey, u32> = BTreeMap::new();
        let mut evicted = 0;
        for (key, slot) in previous {
            if keys.contains(&key) {
                occupancy.insert(key, self.pointers[self.pointer_index(key)] != 0);
                retained_slots.insert(slot);
                next_slots.insert(key, slot);
            } else {
                evicted += 1;
            }
        }
        let mut free = (1..=self.capacity() as u32).filter(|slot| !retained_slots.contains(slot));
        let mut loaded_slots = Vec::with_capacity(loaded.len());
        for (key, raw) in loaded.iter().zip(&payloads) {
            let slot = free.next().expect("capacity was checked before writes");
            next_slots.insert(*key, slot);
            loaded_slots.push((slot, *key, *raw));
            occupancy.insert(*key, raw.iter().any(|material| *material != 0));
        }

        self.origin = origin;
        self.key_slots = next_slots;
        self.projection_revision = projection_revision;
        self.pointers.fill(0);
        let entries: Vec<_> = self.key_slots.iter().map(|(k, s)| (*k, *s)).collect();
        for (key, slot) in entries {
            let index = self.pointer_index(key);
            self.pointers[index] = u32::from(occupancy[&key]) * slot;
        }
        for (slot, _, raw) in &loaded_slots {
            self.write_slot(*slot, raw);
        }
        Ok(RetargetDelta {
            loaded_slots: loaded_slots.into_iter().map(|(slot, ..)| slot).collect(),
            evicted,
            retained: keys.len() - payloads.len(),
        })
    }

    pub const fn projection_revision(&self) -> BrickProjectionRevision {
        self.projection_revision
    }

    pub const fn origin(&self) -> BrickKey {
        self.origin
    }

    pub const fn pointer_extent(&self) -> [u32; 3] {
        self.pointer_extent
    }

    pub fn atlas_extent(&self) -> [u32; 3] {
        atlas_extent(self.slots)
    }

    pub const fn slots(&self) -> [u32; 3] {
        self.slots
    }

    pub fn pointers(&self) -> &[u32] {
        &self.pointers
    }

    pub fn pointer_at(&self, coord: [u32; 3]) -> Option<u32> {
        let [x, y, z] = coord;
        let [width, height, depth] = self.pointer_extent;
        (x < width && y < height && z < depth)
            .then(|| self.pointers[(z * height * width + y * width + x) as usize])
    }

    pub fn atlas(&self) -> &[u8] {
        &self.atlas
    }

    pub fn pointer_coord(&self, slot: u32) -> Option<[u32; 3]> {
        self.key_slots
            .iter()
            .find_map(|(key, found)| (*found == slot).then(|| self.key_coord(*key)))
    }

    pub fn slot_texels(&self, slot: u32) -> Option<Vec<u8>> {
        let [base_x, base_y, base_z] = self.atlas_slot_origin(slot)?;
        let [width, height, _] = self.atlas_extent();
        let mut out = Vec::with_capacity(BRICK_EDGE.pow(3) as usize);
        for z in 0..BRICK_EDGE {
            for y in 0..BRICK_EDGE {
                for x in 0..BRICK_EDGE {
                    out.push(
                        self.atlas[((base_z + z) * height * width
                            + (base_y + y) * width
                            + base_x
                            + x) as usize],
                    );
                }
            }
        }
        Some(out)
    }

    pub fn material_at(&self, at: [i32; 3]) -> u8 {
        let key = at.map(|axis| axis.div_euclid(BRICK_EDGE as i32) as i16);
        let local = at.map(|axis| axis.rem_euclid(BRICK_EDGE as i32) as u32);
        let Some(&slot) = self.key_slots.get(&key) else {
            return 0;
        };
        if self.pointers[self.pointer_index(key)] == 0 {
            return 0;
        }
        let Some([base_x, base_y, base_z]) = self.atlas_slot_origin(slot) else {
            return 0;
        };
        let [width, height, _] = self.atlas_extent();
        self.atlas[((base_z + local[2]) * height * width
            + (base_y + local[1]) * width
            + base_x
            + local[0]) as usize]
    }

    pub fn atlas_slot_origin(&self, slot: u32) -> Option<[u32; 3]> {
        if slot == 0 || slot as usize > self.capacity() {
            return None;
        }
        let index = slot - 1;
        let x = index % self.slots[0];
        let z = (index / self.slots[0]) % self.slots[2];
        let y = index / (self.slots[0] * self.slots[2]);
        Some([x * BRICK_EDGE, y * BRICK_EDGE, z * BRICK_EDGE])
    }

    fn key_coord(&self, key: BrickKey) -> [u32; 3] {
        [0, 1, 2].map(|axis| (i32::from(key[axis]) - i32::from(self.origin[axis])) as u32)
    }

    fn pointer_index(&self, key: BrickKey) -> usize {
        let [x, y, z] = self.key_coord(key);
        let [width, height, _] = self.pointer_extent;
        (z * height * width + y * width + x) as usize
    }

    fn write_slot(&mut self, slot: u32, raw: &[u8]) {
        let [base_x, base_y, base_z] = self.atlas_slot_origin(slot).expect("assigned slot");
        let [width, height, _] = self.atlas_extent();
        for z in 0..BRICK_EDGE {
            for y in 0..BRICK_EDGE {
                for x in 0..BRICK_EDGE {
                    let source = ((y * BRICK_EDGE + z) * BRICK_EDGE + x) as usize;
                    let destination =
                        ((base_z + z) * height * width + (base_y + y) * width + base_x + x)
                            as usize;
                    self.atlas[destination] = raw[source];
                }
            }
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RetargetDelta {
    pub loaded_slots: Vec<u32>,
    pub evicted: usize,
    pub retained: usize,
}
