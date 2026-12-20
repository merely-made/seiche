use super::*;

pub(super) struct Exact {
    pub(super) hit: Option<BrickHit>,
    pub(super) margin: f64,
    pub(super) exhausted: bool,
}

pub(super) fn ulp32(x: f64) -> f64 {
    let f = (x.abs() as f32).max(f32::MIN_POSITIVE);
    if !f.is_finite() {
        return f64::INFINITY;
    }
    f64::from(f32::from_bits(f.to_bits() + 1) - f)
}

fn apart(a: f64, b: f64) -> f64 {
    (a - b).abs() / ulp32(a.abs().max(b.abs()))
}

pub(super) fn exact(
    space: &BrickTraceSpace,
    far: f32,
    eye: [f32; 3],
    direction: [f32; 3],
    material: impl Fn([i32; 3]) -> u8,
) -> Exact {
    let o = eye.map(f64::from);
    let d = direction.map(f64::from);
    let low = [0, 1, 2].map(|i| f64::from(space.world_min[i]));
    let high = [0, 1, 2].map(|i| low[i] + f64::from(space.pointer_extent[i]) * 8.0);
    let far = f64::from(far);
    let miss = |margin| Exact {
        hit: None,
        margin,
        exhausted: false,
    };
    let (mut enter, mut exit, mut entry) = (0.0f64, far, None);
    for axis in 0..3 {
        if d[axis].abs() < 1e-6 {
            if o[axis] < low[axis] || o[axis] >= high[axis] {
                return miss(f64::INFINITY);
            }
            continue;
        }
        let a = (low[axis] - o[axis]) / d[axis];
        let b = (high[axis] - o[axis]) / d[axis];
        if a.min(b) > enter {
            (enter, entry) = (a.min(b), Some(axis));
        }
        exit = exit.min(a.max(b));
    }
    let mut margin = apart(enter, exit);
    if enter > exit || exit < 0.0 {
        return miss(margin.min(apart(exit, 0.0)));
    }
    let start_t = enter.max(0.0) + 1e-4;
    margin = margin.min(apart(start_t, exit));
    if start_t > exit {
        return miss(margin);
    }
    let start = [0, 1, 2].map(|i| o[i] + d[i] * start_t);
    let mut voxel = start.map(|v| v.floor() as i32);
    for i in (0..3).filter(|i| Some(*i) != entry) {
        let scale = o[i].abs().max(start[i].abs()).max((d[i] * start_t).abs());
        margin = margin.min((start[i] - start[i].round()).abs() / ulp32(scale));
    }
    let step = d.map(|v| if v >= 0.0 { 1 } else { -1 });
    let mut t = start_t;
    let mut normal = [0.0, 1.0, 0.0];
    for _ in 0..1024 {
        let found = material(voxel);
        if found != 0 {
            let hit = BrickHit {
                voxel,
                material: found,
                t: t as f32,
                normal,
            };
            return Exact {
                hit: Some(hit),
                margin,
                exhausted: false,
            };
        }
        let crossing = [0, 1, 2].map(|i| {
            if d[i] > 1e-6 {
                (f64::from(voxel[i] + 1) - o[i]) / d[i]
            } else if d[i] < -1e-6 {
                (f64::from(voxel[i]) - o[i]) / d[i]
            } else {
                f64::INFINITY
            }
        });
        let axis = if crossing[0] <= crossing[1] && crossing[0] <= crossing[2] {
            0
        } else if crossing[1] <= crossing[2] {
            1
        } else {
            2
        };
        for other in (0..3).filter(|other| *other != axis && crossing[*other].is_finite()) {
            margin = margin.min(apart(crossing[axis], crossing[other]));
        }
        t = crossing[axis];
        voxel[axis] += step[axis];
        normal = [0.0; 3];
        normal[axis] = -step[axis] as f32;
        margin = margin.min(apart(t, exit)).min(apart(t, far));
        if t > exit || t > far {
            return miss(margin);
        }
    }
    Exact {
        hit: None,
        margin,
        exhausted: true,
    }
}
