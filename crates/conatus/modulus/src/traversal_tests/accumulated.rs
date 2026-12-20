use super::*;
use crate::trace::brick_ray_box;

fn initial_crossing(position: f32, direction: f32, voxel: i32, start_t: f32) -> f32 {
    if direction > 1e-6 {
        return start_t + ((voxel + 1) as f32 - position) / direction;
    }
    if direction < -1e-6 {
        return start_t + (voxel as f32 - position) / direction;
    }
    1e30
}

pub(super) fn accumulated(
    map: &BrickMap,
    far: f32,
    eye: [f32; 3],
    direction: [f32; 3],
) -> Option<BrickHit> {
    let space = BrickTraceSpace::from_map(map);
    let [enter, exit] = brick_ray_box(&space, far, eye, direction);
    if enter > exit || exit < 0.0 {
        return None;
    }
    let start_t = enter.max(0.0) + 0.0001;
    let start = [0, 1, 2].map(|i| eye[i] + direction[i] * start_t);
    let mut voxel = start.map(|v| v.floor() as i32);
    let step = direction.map(|v| if v >= 0.0 { 1 } else { -1 });
    let mut crossing =
        [0, 1, 2].map(|i| initial_crossing(start[i], direction[i], voxel[i], start_t));
    let delta = direction.map(|v| if v.abs() > 1e-6 { 1.0 / v.abs() } else { 1e30 });
    let mut t = start_t;
    let mut normal = [0.0, 1.0, 0.0];
    for _ in 0..1024 {
        let material = brick_material_at(map, voxel);
        if material != 0 {
            return Some(BrickHit {
                voxel,
                material,
                t,
                normal,
            });
        }
        let axis = if crossing[0] <= crossing[1] && crossing[0] <= crossing[2] {
            0
        } else if crossing[1] <= crossing[2] {
            1
        } else {
            2
        };
        t = crossing[axis];
        crossing[axis] += delta[axis];
        voxel[axis] += step[axis];
        normal = [0.0; 3];
        normal[axis] = -step[axis] as f32;
        if t > exit || t > far {
            break;
        }
    }
    None
}
