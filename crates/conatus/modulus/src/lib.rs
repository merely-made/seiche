use bytemuck::{Pod, Zeroable};

mod content;
mod error;
mod limits;
mod map;
pub mod pages;
mod trace;

pub use content::ContentMap;
pub use error::BrickMapError;
pub use limits::AtlasLimits;
pub use map::{BrickMap, RetargetDelta};
pub use trace::{BrickHit, BrickTrace};

pub const BRICK_EDGE: u32 = 8;
pub const ATLAS_SLOTS_X: u32 = 16;
pub const ATLAS_SLOTS_Z: u32 = 16;
pub const MAX_ATLAS_SLOTS_Y: u32 = 8;
pub const MAX_BRICKS: usize = AtlasLimits::DEFAULT.max_bricks();

pub const BRICK_DDA_WGSL: &str =
    concat!(include_str!("atlas.wgsl"), include_str!("brick_dda.wgsl"));
pub const PAGE_DDA_WGSL: &str = concat!(include_str!("pages.wgsl"), include_str!("brick_dda.wgsl"));

pub type BrickKey = [i16; 3];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct BrickProjectionRevision(pub u64);

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct BrickTraceSpace {
    pub world_min: [f32; 4],
    pub pointer_extent: [u32; 4],
    pub atlas_slots: [u32; 4],
    pub pointer_base: [u32; 4],
}

impl BrickTraceSpace {
    pub fn from_map(map: &BrickMap) -> Self {
        Self {
            world_min: [
                f32::from(map.origin[0]) * BRICK_EDGE as f32,
                f32::from(map.origin[1]) * BRICK_EDGE as f32,
                f32::from(map.origin[2]) * BRICK_EDGE as f32,
                0.0,
            ],
            pointer_extent: [
                map.pointer_extent[0],
                map.pointer_extent[1],
                map.pointer_extent[2],
                0,
            ],
            atlas_slots: [map.slots[0], map.slots[1], map.slots[2], 0],
            pointer_base: [0; 4],
        }
    }
}

fn bounds(keys: &[BrickKey]) -> (BrickKey, [u32; 3]) {
    let mut min = [0; 3];
    let mut max = [0; 3];
    if let Some(first) = keys.first() {
        min = *first;
        max = *first;
        for key in keys {
            for axis in 0..3 {
                min[axis] = min[axis].min(key[axis]);
                max[axis] = max[axis].max(key[axis]);
            }
        }
    }
    let extent = [0, 1, 2].map(|axis| (i32::from(max[axis]) - i32::from(min[axis]) + 1) as u32);
    (min, extent)
}

fn atlas_extent(slots: [u32; 3]) -> [u32; 3] {
    slots.map(|axis| axis * BRICK_EDGE)
}

fn zeroed<T: Clone + Default>(len: usize) -> Result<Vec<T>, BrickMapError> {
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(len)
        .map_err(|_| BrickMapError::AllocationFailed { entries: len })?;
    buffer.resize(len, T::default());
    Ok(buffer)
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod traversal_tests;
