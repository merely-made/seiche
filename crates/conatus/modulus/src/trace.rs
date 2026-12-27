use crate::{BRICK_EDGE, BrickMap, BrickTraceSpace, ContentMap};

pub const MAX_WALK_STEPS: usize = 2048;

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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Probe {
    Empty(i32),
    Solid(u8),
    Missing,
}

impl BrickMap {
    pub fn trace(&self, eye: [f32; 3], direction: [f32; 3], far: f32) -> BrickTrace {
        self.trace_skip(eye, direction, far, i32::MAX, 0)
    }

    pub fn trace_skip(
        &self,
        eye: [f32; 3],
        direction: [f32; 3],
        far: f32,
        cut_y: i32,
        skip_material: u8,
    ) -> BrickTrace {
        let space = BrickTraceSpace::from_map(self);
        checked_walk_probe(&space, eye, direction, far, cut_y, |voxel| {
            brick_probe_at(self, voxel, skip_material)
        })
        .expect("dense mapping covers the walk")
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
        Some(
            checked_walk_probe(&space, eye, direction, far, i32::MAX, |voxel| {
                content_probe_at(self, &space, voxel, 0)
            })
            .expect("dense mapping covers the walk"),
        )
    }
}

fn sync_other(
    origin: f32,
    direction: f32,
    step: i32,
    start_v: i32,
    end_v: i32,
    t: f32,
    wins_ties: bool,
) -> i32 {
    if start_v == end_v {
        return start_v;
    }
    let lo = start_v.min(end_v);
    let hi = start_v.max(end_v);
    let mut v = ((origin + direction * t).floor() as i32).clamp(lo, hi);
    for _ in 0..8 {
        if v == end_v {
            break;
        }
        let c = brick_crossing(origin, direction, v);
        if c < t || (wins_ties && c <= t) {
            v += step;
        } else {
            break;
        }
    }
    for _ in 0..8 {
        if v == start_v {
            break;
        }
        let prev = brick_crossing(origin, direction, v - step);
        if prev > t || (!wins_ties && prev >= t) {
            v -= step;
        } else {
            break;
        }
    }
    v
}

pub(crate) fn checked_walk_probe(
    space: &BrickTraceSpace,
    eye: [f32; 3],
    direction: [f32; 3],
    far: f32,
    cut_y: i32,
    probe_at: impl Fn([i32; 3]) -> Probe,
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
    for _ in 0..MAX_WALK_STEPS {
        let rel_y = voxel[1] - low[1];
        let bmin_y = low[1] + (rel_y / 8) * 8;
        let probe = if bmin_y > cut_y || (voxel[1] > cut_y && step[1] >= 0) {
            Probe::Empty(8)
        } else if voxel[1] > cut_y {
            Probe::Empty(1)
        } else {
            probe_at(voxel)
        };
        let span = match probe {
            Probe::Missing => return Err(voxel),
            Probe::Solid(material) => {
                return Ok(BrickTrace::Hit(BrickHit {
                    voxel,
                    material,
                    t,
                    normal,
                }));
            },
            Probe::Empty(span) => span,
        };
        if span > 1 {
            let box_min = [0, 1, 2].map(|i| low[i] + ((voxel[i] - low[i]) / span) * span);
            let box_max = box_min.map(|v| v + span - 1);
            let end_v = [0, 1, 2].map(|i| if step[i] > 0 { box_max[i] } else { box_min[i] });
            let box_exit = [0, 1, 2].map(|i| brick_crossing(eye[i], direction[i], end_v[i]));
            let start_v = voxel;
            if box_exit[0] <= box_exit[1] && box_exit[0] <= box_exit[2] {
                t = box_exit[0];
                voxel[0] = end_v[0] + step[0];
                voxel[1] = sync_other(
                    eye[1],
                    direction[1],
                    step[1],
                    start_v[1],
                    end_v[1],
                    t,
                    false,
                );
                voxel[2] = sync_other(
                    eye[2],
                    direction[2],
                    step[2],
                    start_v[2],
                    end_v[2],
                    t,
                    false,
                );
                normal = [-step[0] as f32, 0.0, 0.0];
            } else if box_exit[1] <= box_exit[2] {
                t = box_exit[1];
                voxel[0] = sync_other(eye[0], direction[0], step[0], start_v[0], end_v[0], t, true);
                voxel[1] = end_v[1] + step[1];
                voxel[2] = sync_other(
                    eye[2],
                    direction[2],
                    step[2],
                    start_v[2],
                    end_v[2],
                    t,
                    false,
                );
                normal = [0.0, -step[1] as f32, 0.0];
            } else {
                t = box_exit[2];
                voxel[0] = sync_other(eye[0], direction[0], step[0], start_v[0], end_v[0], t, true);
                voxel[1] = sync_other(eye[1], direction[1], step[1], start_v[1], end_v[1], t, true);
                voxel[2] = end_v[2] + step[2];
                normal = [0.0, 0.0, -step[2] as f32];
            }
            crossing = [0, 1, 2].map(|i| brick_crossing(eye[i], direction[i], voxel[i]));
        } else {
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
        }
        if t > exit
            || t > far
            || (0..3).any(|i| voxel[i] < low[i] || voxel[i] > high[i])
        {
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

fn brick_probe_at(map: &BrickMap, at: [i32; 3], skip_material: u8) -> Probe {
    let edge = BRICK_EDGE as i32;
    let local = [0, 1, 2].map(|axis| at[axis] - i32::from(map.origin()[axis]) * edge);
    if local.iter().any(|axis| *axis < 0) {
        return Probe::Empty(8);
    }
    let slot = map.pointer_at(local.map(|axis| (axis / edge) as u32));
    let Some(index) = slot.and_then(|slot| slot.checked_sub(1)) else {
        return Probe::Empty(8);
    };
    let [sx, _, sz] = map.slots();
    let spot = [index % sx, index / (sx * sz), (index / sx) % sz];
    let texel = [0, 1, 2].map(|axis| spot[axis] * BRICK_EDGE + (local[axis] % edge) as u32);
    let [width, height, _] = map.atlas_extent();
    let mat = map.atlas()[((texel[2] * height + texel[1]) * width + texel[0]) as usize];
    if mat == 0 || (skip_material != 0 && mat == skip_material) {
        Probe::Empty(1)
    } else {
        Probe::Solid(mat)
    }
}

fn content_probe_at(
    map: &ContentMap,
    space: &BrickTraceSpace,
    voxel: [i32; 3],
    skip_material: u8,
) -> Probe {
    let edge = BRICK_EDGE as i32;
    if voxel.iter().any(|axis| *axis < 0) {
        return Probe::Empty(8);
    }
    let cell = voxel.map(|axis| axis / edge);
    if (0..3).any(|axis| cell[axis] >= space.pointer_extent[axis] as i32) {
        return Probe::Empty(8);
    }
    let at: [u32; 3] = std::array::from_fn(|axis| cell[axis] as u32 + space.pointer_base[axis]);
    let slot = map.pointer_in_pool(at);
    if slot == 0 {
        return Probe::Empty(8);
    }
    let index = slot - 1;
    let [sx, _, sz] = [space.atlas_slots[0], 0, space.atlas_slots[2]];
    let spot = [index % sx, index / (sx * sz), (index / sx) % sz];
    let texel: [u32; 3] =
        std::array::from_fn(|axis| spot[axis] * BRICK_EDGE + (voxel[axis] % edge) as u32);
    let mat = map.texel_at(texel).unwrap_or(0);
    if mat == 0 || (skip_material != 0 && mat == skip_material) {
        Probe::Empty(1)
    } else {
        Probe::Solid(mat)
    }
}

#[cfg(test)]
pub(crate) fn brick_material_at(map: &BrickMap, at: [i32; 3]) -> u8 {
    match brick_probe_at(map, at, 0) {
        Probe::Solid(m) => m,
        Probe::Empty(_) | Probe::Missing => 0,
    }
}
