use crate::{BRICK_EDGE, BrickMap, BrickTraceSpace, ContentMap};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BrickHit {
    pub voxel: [i32; 3],
    pub material: u8,
    pub t: f32,
    pub normal: [f32; 3],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BrickTrace {
    Hit(BrickHit),
    Clear,
    Exhausted,
}

impl BrickMap {
    pub fn trace(&self, eye: [f32; 3], direction: [f32; 3], far: f32) -> BrickTrace {
        let space = BrickTraceSpace::from_map(self);
        walk(&space, eye, direction, far, |voxel| {
            brick_material_at(self, voxel)
        })
    }
}

impl ContentMap {
    pub fn trace(
        &self,
        address: [u8; 32],
        eye: [f32; 3],
        direction: [f32; 3],
        far: f32,
    ) -> Option<BrickTrace> {
        let space = self.space(address)?;
        Some(walk(&space, eye, direction, far, |voxel| {
            self.material_at(address, voxel)
        }))
    }
}

pub(crate) fn walk(
    space: &BrickTraceSpace,
    eye: [f32; 3],
    direction: [f32; 3],
    far: f32,
    material_at: impl Fn([i32; 3]) -> u8,
) -> BrickTrace {
    checked_walk(space, eye, direction, far, |at| Some(material_at(at)))
        .expect("dense mapping covers the walk")
}

pub(crate) fn checked_walk(
    space: &BrickTraceSpace,
    eye: [f32; 3],
    direction: [f32; 3],
    far: f32,
    material_at: impl Fn([i32; 3]) -> Option<u8>,
) -> Result<BrickTrace, [i32; 3]> {
    let [enter, exit] = brick_ray_box(space, far, eye, direction);
    let start_t = enter.max(0.0) + 0.0001;
    if enter > exit || start_t > exit {
        return Ok(BrickTrace::Clear);
    }
    let low = [0, 1, 2].map(|i| space.world_min[i] as i32);
    let high = [0, 1, 2].map(|i| low[i] + space.pointer_extent[i] as i32 * 8 - 1);
    let mut voxel = [0, 1, 2].map(|i| {
        let floor = (eye[i] + direction[i] * start_t).floor() as i32;
        floor.max(low[i]).min(high[i])
    });
    let step = direction.map(|v| if v >= 0.0 { 1 } else { -1 });
    let mut crossing = [0, 1, 2].map(|i| brick_crossing(eye[i], direction[i], voxel[i]));
    let mut t = start_t;
    let mut normal = [0.0, 1.0, 0.0];
    for _ in 0..1024 {
        let material = material_at(voxel).ok_or(voxel)?;
        if material != 0 {
            return Ok(BrickTrace::Hit(BrickHit {
                voxel,
                material,
                t,
                normal,
            }));
        }
        let axis = if crossing[0] <= crossing[1] && crossing[0] <= crossing[2] {
            0
        } else if crossing[1] <= crossing[2] {
            1
        } else {
            2
        };
        t = crossing[axis];
        voxel[axis] += step[axis];
        crossing[axis] = brick_crossing(eye[axis], direction[axis], voxel[axis]);
        normal = [0.0; 3];
        normal[axis] = -step[axis] as f32;
        if t > exit || t > far {
            return Ok(BrickTrace::Clear);
        }
    }
    Ok(BrickTrace::Exhausted)
}

pub(crate) fn brick_ray_box(
    space: &BrickTraceSpace,
    far: f32,
    eye: [f32; 3],
    direction: [f32; 3],
) -> [f32; 2] {
    let low = [0, 1, 2].map(|i| space.world_min[i]);
    let high = [0, 1, 2].map(|i| low[i] + space.pointer_extent[i] as f32 * 8.0);
    let mut enter = 0.0f32;
    let mut exit = far;
    for axis in 0..3 {
        let d = direction[axis];
        if d.abs() < 1e-6 {
            if eye[axis] < low[axis] || eye[axis] >= high[axis] {
                return [1.0, -1.0];
            }
            continue;
        }
        let a = (low[axis] - eye[axis]) / d;
        let b = (high[axis] - eye[axis]) / d;
        enter = enter.max(a.min(b));
        exit = exit.min(a.max(b));
    }
    [enter, exit]
}

fn brick_crossing(origin: f32, direction: f32, voxel: i32) -> f32 {
    if direction > 1e-6 {
        return ((voxel + 1) as f32 - origin) / direction;
    }
    if direction < -1e-6 {
        return (voxel as f32 - origin) / direction;
    }
    1e30
}

pub(crate) fn brick_material_at(map: &BrickMap, at: [i32; 3]) -> u8 {
    let edge = BRICK_EDGE as i32;
    let local = [0, 1, 2].map(|axis| at[axis] - i32::from(map.origin()[axis]) * edge);
    if local.iter().any(|axis| *axis < 0) {
        return 0;
    }
    let slot = map.pointer_at(local.map(|axis| (axis / edge) as u32));
    let Some(index) = slot.and_then(|slot| slot.checked_sub(1)) else {
        return 0;
    };
    let [sx, _, sz] = map.slots();
    let spot = [index % sx, index / (sx * sz), (index / sx) % sz];
    let texel = [0, 1, 2].map(|axis| spot[axis] * BRICK_EDGE + (local[axis] % edge) as u32);
    let [width, height, _] = map.atlas_extent();
    map.atlas()[((texel[2] * height + texel[1]) * width + texel[0]) as usize]
}
