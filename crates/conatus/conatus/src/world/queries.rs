use serde::{Deserialize, Serialize};

use super::rapier::VoxelCellWalk;
use super::{BodyError, BodyWorld, finite3, validate_shape, validate_transform};
use crate::{ColliderId, ColliderShape, SpatialFilter, Transform};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct VoxelBox {
    pub min: [i32; 3],
    pub max: [i32; 3],
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ShapeContact {
    pub collider: ColliderId,
    pub point: [f32; 3],
    pub normal: [f32; 3],
    pub distance: f32,
}

pub struct VoxelCells<'a>(VoxelCellWalk<'a>);

impl Iterator for VoxelCells<'_> {
    type Item = [i32; 3];

    fn next(&mut self) -> Option<[i32; 3]> {
        self.0.next()
    }
}

impl BodyWorld {
    pub fn refresh_queries(&mut self) {
        for id in std::mem::take(&mut self.query_stale) {
            self.backend.refresh_body(id);
        }
    }

    pub fn colliders_at_point(
        &self,
        point: [f32; 3],
        filter: SpatialFilter,
    ) -> Result<Vec<ColliderId>, BodyError> {
        if !finite3(point) {
            return Err(BodyError::InvalidQuery("point must be finite"));
        }
        if !filter.include_sensors && !filter.include_solids {
            return Ok(Vec::new());
        }
        self.backend.colliders_at_point(point, filter)
    }

    pub fn voxel_filled(&self, collider: ColliderId, cell: [i32; 3]) -> Result<bool, BodyError> {
        self.collider_slot(collider)?;
        self.backend.voxel_filled(collider, cell)
    }

    pub fn voxel_cells(
        &self,
        collider: ColliderId,
        within: Option<VoxelBox>,
    ) -> Result<VoxelCells<'_>, BodyError> {
        if within.is_some_and(|bounds| (0..3).any(|axis| bounds.min[axis] > bounds.max[axis])) {
            return Err(BodyError::InvalidQuery(
                "voxel box minimum must not exceed its maximum",
            ));
        }
        self.collider_slot(collider)?;
        self.backend.voxel_cells(collider, within).map(VoxelCells)
    }

    pub fn contacts(
        &self,
        transform: Transform,
        shape: &ColliderShape,
        prediction: f32,
        filter: SpatialFilter,
    ) -> Result<Vec<ShapeContact>, BodyError> {
        validate_transform(transform).map_err(BodyError::InvalidQuery)?;
        validate_shape(shape).map_err(BodyError::InvalidQuery)?;
        if !prediction.is_finite() || prediction < 0.0 {
            return Err(BodyError::InvalidQuery(
                "contact prediction must be finite and non-negative",
            ));
        }
        if !filter.include_sensors && !filter.include_solids {
            return Ok(Vec::new());
        }
        self.backend.contacts(transform, shape, prediction, filter)
    }
}
