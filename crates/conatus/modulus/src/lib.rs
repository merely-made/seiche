// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! Product-neutral sparse-brick carriage and voxel traversal.
//!
//! This crate owns one presentation ABI: a three-dimensional pointer volume
//! whose zero value means air and whose other values select dense 8-cubed
//! material slots in an R8 atlas. [`BRICK_DDA_WGSL`] traverses that ABI from a
//! caller-supplied ray, and [`BrickMap::trace`] walks it the same way on the
//! CPU, for picks that land on what the shader draws. Products still own
//! working-set selection, source revision, camera construction, material
//! appearance, and final composition.

use bytemuck::{Pod, Zeroable};

mod content;
mod error;
mod limits;
mod map;
mod trace;

pub use content::ContentMap;
pub use error::BrickMapError;
pub use limits::AtlasLimits;
pub use map::{BrickMap, RetargetDelta};
pub use trace::{BrickHit, BrickTrace};

pub const BRICK_EDGE: u32 = 8;
pub const ATLAS_SLOTS_X: u32 = 16;
pub const ATLAS_SLOTS_Z: u32 = 16;
/// Atlas rows under [`AtlasLimits::DEFAULT`].
pub const MAX_ATLAS_SLOTS_Y: u32 = 8;
/// The brick cap of [`AtlasLimits::DEFAULT`], which [`BrickMap::from_keys`]
/// and [`BrickMap::with_capacity`] keep; [`BrickMap::with_limits`] sizes an
/// atlas to the host's card instead.
pub const MAX_BRICKS: usize = AtlasLimits::DEFAULT.max_bricks();

/// The shared WGSL module for pointer lookup, ray-box clipping, and voxel DDA.
///
/// It declares pointer and atlas textures at group 0 bindings 0 and 1. A
/// product shader supplies rays and passes its [`BrickTraceSpace`] plus its own
/// far cut to `brick_dda`. The module contains no camera, lighting, material,
/// body, or composition policy.
///
/// `brick_dda` times each voxel boundary afresh from the eye, as
/// `(boundary - eye) / direction` in f32, never by adding `1 / |direction|`
/// per step. Its rounding therefore does not grow along the walk, and a
/// voxel's next step does not depend on where the walk entered the pointer
/// box. It starts 1e-4 past where the ray enters the box, in a first voxel
/// clamped inside it, since far from the eye f32 cannot hold that offset,
/// and a path through the box shorter than the offset is a miss.
/// [`BrickMap::trace`] is the same walk on the CPU; a pick should call it
/// rather than keep its own copy.
pub const BRICK_DDA_WGSL: &str = include_str!("brick_dda.wgsl");

pub type BrickKey = [i16; 3];

/// Host-issued revision of one selected key-to-slot projection.
///
/// This is disposable presentation identity, separate from a product's source
/// revision. The working-set owner advances it when selection or slot
/// assignment changes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct BrickProjectionRevision(pub u64);

/// The exact map fields consumed by [`BRICK_DDA_WGSL`], 64 bytes.
///
/// `pointer_base` is the grid's texel origin in its pointer texture: zero for
/// a [`BrickMap`], a content's page for a [`ContentMap`]. The walk's slot
/// arithmetic reads `atlas_slots.x` and `.z` only, so one atlas holds a
/// terrain map's rows and a content map's rows above them.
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

/// A zeroed buffer, refused rather than aborting when it cannot be allocated.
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
