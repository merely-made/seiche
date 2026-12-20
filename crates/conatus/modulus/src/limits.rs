use crate::{ATLAS_SLOTS_X, ATLAS_SLOTS_Z, BRICK_EDGE, MAX_ATLAS_SLOTS_Y};

const SLOTS_PER_ROW: u32 = ATLAS_SLOTS_X * ATLAS_SLOTS_Z;
const ROW_BYTES: u64 = SLOTS_PER_ROW as u64 * BRICK_EDGE.pow(3) as u64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AtlasLimits {
    pub max_texture_dimension_3d: u32,
    pub max_atlas_bytes: u64,
}

impl AtlasLimits {
    pub const DEFAULT: Self = Self {
        max_texture_dimension_3d: 2048,
        max_atlas_bytes: MAX_ATLAS_SLOTS_Y as u64 * ROW_BYTES,
    };

    pub const fn max_bricks(&self) -> usize {
        bricks_in(self.max_rows())
    }

    pub const fn max_rows(&self) -> u32 {
        let edge = self.max_texture_dimension_3d;
        if edge < ATLAS_SLOTS_X * BRICK_EDGE || edge < ATLAS_SLOTS_Z * BRICK_EDGE {
            return 0;
        }
        let budget = if self.max_atlas_bytes < u32::MAX as u64 {
            self.max_atlas_bytes
        } else {
            u32::MAX as u64
        };
        let by_budget = (budget / ROW_BYTES) as u32;
        let by_edge = edge / BRICK_EDGE;
        if by_budget < by_edge {
            by_budget
        } else {
            by_edge
        }
    }

    pub fn rows_for(&self, bricks: usize) -> Option<u32> {
        let spots = (bricks as u64).saturating_add(1);
        let rows = spots.div_ceil(u64::from(SLOTS_PER_ROW));
        (rows <= u64::from(self.max_rows())).then_some(rows as u32)
    }
}

impl Default for AtlasLimits {
    fn default() -> Self {
        Self::DEFAULT
    }
}

pub(crate) const fn bricks_in(rows: u32) -> usize {
    (rows as usize)
        .saturating_mul(SLOTS_PER_ROW as usize)
        .saturating_sub(1)
}
