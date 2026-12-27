struct BrickTraceSpace {
    world_min: vec4<f32>,
    pointer_extent: vec4<u32>,
    atlas_slots: vec4<u32>,
    pointer_base: vec4<u32>,
};

struct BrickHit {
    material: u32,
    t: f32,
    normal: vec3<f32>,
    found: bool,
};

fn brick_ray_box(
    space: BrickTraceSpace,
    far: f32,
    eye: vec3<f32>,
    direction: vec3<f32>,
) -> vec2<f32> {
    let low = space.world_min.xyz;
    let high = low + vec3<f32>(space.pointer_extent.xyz) * 8.0;
    var enter = 0.0;
    var exit = far;
    for (var axis = 0; axis < 3; axis = axis + 1) {
        let d = direction[axis];
        if (abs(d) < 1e-6) {
            if (eye[axis] < low[axis] || eye[axis] >= high[axis]) {
                return vec2(1.0, -1.0);
            }
            continue;
        }
        let a = (low[axis] - eye[axis]) / d;
        let b = (high[axis] - eye[axis]) / d;
        enter = max(enter, min(a, b));
        exit = min(exit, max(a, b));
    }
    return vec2(enter, exit);
}

fn brick_crossing(origin: f32, direction: f32, voxel: i32) -> f32 {
    if (direction > 1e-6) {
        return (f32(voxel + 1) - origin) / direction;
    }
    if (direction < -1e-6) {
        return (f32(voxel) - origin) / direction;
    }
    return 1e30;
}

struct BrickWalk {
    hit: BrickHit,
    voxel: vec3<i32>,
    status: u32,
    generation: u32,
    placement: u32,
};

fn brick_sync_other(
    origin: f32,
    direction: f32,
    step: i32,
    start_v: i32,
    end_v: i32,
    t: f32,
    wins_ties: bool,
) -> i32 {
    if (start_v == end_v) {
        return start_v;
    }
    let lo = min(start_v, end_v);
    let hi = max(start_v, end_v);
    var v = clamp(i32(floor(origin + direction * t)), lo, hi);
    for (var guard = 0; guard < 8; guard = guard + 1) {
        if (v == end_v) {
            break;
        }
        let c = brick_crossing(origin, direction, v);
        if (c < t || (wins_ties && c <= t)) {
            v = v + step;
        } else {
            break;
        }
    }
    for (var guard = 0; guard < 8; guard = guard + 1) {
        if (v == start_v) {
            break;
        }
        let prev = brick_crossing(origin, direction, v - step);
        if (prev > t || (!wins_ties && prev >= t)) {
            v = v - step;
        } else {
            break;
        }
    }
    return v;
}

fn brick_walk_skip(
    space: BrickTraceSpace,
    cut_y: i32,
    skip_material: u32,
    far: f32,
    eye: vec3<f32>,
    direction: vec3<f32>,
) -> BrickWalk {
    let miss = BrickHit(0u, far, vec3(0.0, 1.0, 0.0), false);
    let clear = BrickWalk(miss, vec3<i32>(0), 0u, space.pointer_base.w, space.atlas_slots.w);
    let interval = brick_ray_box(space, far, eye, direction);
    let start_t = max(interval.x, 0.0) + 0.0001;
    if (interval.x > interval.y || start_t > interval.y) {
        return clear;
    }
    let low = vec3<i32>(space.world_min.xyz);
    let high = low + vec3<i32>(space.pointer_extent.xyz) * 8 - vec3(1);
    var voxel = clamp(vec3<i32>(floor(eye + direction * start_t)), low, high);
    let step = vec3<i32>(
        select(-1, 1, direction.x >= 0.0),
        select(-1, 1, direction.y >= 0.0),
        select(-1, 1, direction.z >= 0.0),
    );
    var crossing = vec3(
        brick_crossing(eye.x, direction.x, voxel.x),
        brick_crossing(eye.y, direction.y, voxel.y),
        brick_crossing(eye.z, direction.z, voxel.z),
    );
    var t = start_t;
    var normal = vec3(0.0, 1.0, 0.0);
    for (var count = 0; count < 2048; count = count + 1) {
        let rel_y = voxel.y - low.y;
        let bmin_y = low.y + (rel_y / 8) * 8;
        var probe = vec2(0u, 1u);
        if (bmin_y > cut_y || (voxel.y > cut_y && step.y >= 0)) {
            probe = vec2(0u, 8u);
        } else if (voxel.y <= cut_y) {
            probe = brick_probe(space, voxel, skip_material);
        }
        let material = probe.x;
        let span = i32(probe.y);
        if (material > 255u) {
            return BrickWalk(miss, voxel, 2u, space.pointer_base.w, space.atlas_slots.w);
        }
        if (material != 0u) {
            return BrickWalk(
                BrickHit(material, t, normal, true),
                voxel,
                1u,
                space.pointer_base.w,
                space.atlas_slots.w,
            );
        }
        if (span > 1) {
            let rel = voxel - low;
            let box_min = low + (rel / span) * span;
            let box_max = box_min + vec3(span - 1);
            let end_v = vec3<i32>(
                select(box_min.x, box_max.x, step.x > 0),
                select(box_min.y, box_max.y, step.y > 0),
                select(box_min.z, box_max.z, step.z > 0),
            );
            let box_exit = vec3(
                brick_crossing(eye.x, direction.x, end_v.x),
                brick_crossing(eye.y, direction.y, end_v.y),
                brick_crossing(eye.z, direction.z, end_v.z),
            );
            let start_v = voxel;
            if (box_exit.x <= box_exit.y && box_exit.x <= box_exit.z) {
                t = box_exit.x;
                voxel.x = end_v.x + step.x;
                voxel.y = brick_sync_other(eye.y, direction.y, step.y, start_v.y, end_v.y, t, false);
                voxel.z = brick_sync_other(eye.z, direction.z, step.z, start_v.z, end_v.z, t, false);
                normal = vec3(-f32(step.x), 0.0, 0.0);
            } else if (box_exit.y <= box_exit.z) {
                t = box_exit.y;
                voxel.x = brick_sync_other(eye.x, direction.x, step.x, start_v.x, end_v.x, t, true);
                voxel.y = end_v.y + step.y;
                voxel.z = brick_sync_other(eye.z, direction.z, step.z, start_v.z, end_v.z, t, false);
                normal = vec3(0.0, -f32(step.y), 0.0);
            } else {
                t = box_exit.z;
                voxel.x = brick_sync_other(eye.x, direction.x, step.x, start_v.x, end_v.x, t, true);
                voxel.y = brick_sync_other(eye.y, direction.y, step.y, start_v.y, end_v.y, t, true);
                voxel.z = end_v.z + step.z;
                normal = vec3(0.0, 0.0, -f32(step.z));
            }
            crossing = vec3(
                brick_crossing(eye.x, direction.x, voxel.x),
                brick_crossing(eye.y, direction.y, voxel.y),
                brick_crossing(eye.z, direction.z, voxel.z),
            );
        } else if (crossing.x <= crossing.y && crossing.x <= crossing.z) {
            t = crossing.x;
            voxel.x = voxel.x + step.x;
            crossing.x = brick_crossing(eye.x, direction.x, voxel.x);
            normal = vec3(-f32(step.x), 0.0, 0.0);
        } else if (crossing.y <= crossing.z) {
            t = crossing.y;
            voxel.y = voxel.y + step.y;
            crossing.y = brick_crossing(eye.y, direction.y, voxel.y);
            normal = vec3(0.0, -f32(step.y), 0.0);
        } else {
            t = crossing.z;
            voxel.z = voxel.z + step.z;
            crossing.z = brick_crossing(eye.z, direction.z, voxel.z);
            normal = vec3(0.0, 0.0, -f32(step.z));
        }
        if (t > interval.y || t > far || any(voxel < low) || any(voxel > high)) {
            return clear;
        }
    }
    return BrickWalk(miss, voxel, 3u, space.pointer_base.w, space.atlas_slots.w);
}

fn brick_walk(
    space: BrickTraceSpace,
    cut_y: i32,
    far: f32,
    eye: vec3<f32>,
    direction: vec3<f32>,
) -> BrickWalk {
    return brick_walk_skip(space, cut_y, 0u, far, eye, direction);
}

fn brick_dda(space: BrickTraceSpace, far: f32, eye: vec3<f32>, direction: vec3<f32>) -> BrickHit {
    return brick_walk_skip(space, 2147483647, 0u, far, eye, direction).hit;
}
