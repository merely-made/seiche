// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! Joints (Seiche's hunk seams plan, S2) over seeded draws: groups of 2 to 8
//! dynamic boxes joined on shared faces or corners, dropped onto a fixed
//! slab, 600 steps at 60 Hz, cell size 1.

use conatus::{
    BodyCommand, BodyDesc, BodyError, BodyId, BodyState, BodyWorld, ColliderDesc, ColliderShape,
    CommandEffect, Engine, EngineConfig, Interaction, InteractionState, JointDesc, JointId,
    JointKind, Transform,
};
use sha2::{Digest, Sha256};

const DT: f32 = 1.0 / 60.0;
const STEPS: usize = 600;
const SLACK: f32 = 1.0 / 16.0;
const ANGLE: f32 = 2.0 * std::f32::consts::PI / 180.0;
/// The plan's bounds hold from here on: the drop has landed and settled.
const SETTLED: usize = 150;
/// The bounds through the landing's impact, from the measurement in the
/// seams plan's Findings (2026-12-09): Rapier's impulse joints open by up
/// to 0.093 cell and 10.5 degrees there at any solver iteration count tried.
const IMPACT_SLACK: f32 = 1.0 / 6.0;
const IMPACT_ANGLE: f32 = 14.0 * std::f32::consts::PI / 180.0;

fn draw(seed: u64, domain: &str, values: &[u64]) -> u64 {
    let mut hash = Sha256::new();
    hash.update(seed.to_le_bytes());
    hash.update((domain.len() as u64).to_le_bytes());
    hash.update(domain.as_bytes());
    for value in values {
        hash.update(value.to_le_bytes());
    }
    u64::from_le_bytes(hash.finalize()[..8].try_into().unwrap())
}

fn unit(seed: u64, domain: &str, values: &[u64]) -> f32 {
    (draw(seed, domain, values) % 1_000_001) as f32 / 1_000_000.0
}

type Quat = [f32; 4];

fn mul(a: Quat, b: Quat) -> Quat {
    let [ax, ay, az, aw] = a;
    let [bx, by, bz, bw] = b;
    [
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ]
}

fn conj(q: Quat) -> Quat {
    [-q[0], -q[1], -q[2], q[3]]
}

fn rotate(q: Quat, v: [f32; 3]) -> [f32; 3] {
    let p = mul(mul(q, [v[0], v[1], v[2], 0.0]), conj(q));
    [p[0], p[1], p[2]]
}

fn apply(t: Transform, v: [f32; 3]) -> [f32; 3] {
    let r = rotate(t.rotation, v);
    [0, 1, 2].map(|k| r[k] + t.translation[k])
}

fn compose(a: Transform, b: Transform) -> Transform {
    Transform {
        translation: apply(a, b.translation),
        rotation: mul(a.rotation, b.rotation),
    }
}

fn distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f32>().sqrt()
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    (0..3).map(|k| a[k] * b[k]).sum()
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// The angle of the rotation `q`.
fn angle(q: Quat) -> f32 {
    2.0 * q[3].abs().min(1.0).acos()
}

/// A quarter or half turn about a drawn axis, or none: the hinge's x axis.
fn axis_turn(choice: u64) -> Quat {
    let h = std::f32::consts::FRAC_1_SQRT_2;
    match choice % 6 {
        0 => [0.0, 0.0, 0.0, 1.0],
        1 => [0.0, 0.0, h, h],
        2 => [0.0, h, 0.0, h],
        3 => [0.0, 0.0, 1.0, 0.0],
        4 => [0.0, 0.0, -h, h],
        _ => [0.0, -h, 0.0, h],
    }
}

struct Group {
    world: BodyWorld,
    bodies: Vec<BodyId>,
    /// Each box's mass at density 1.
    masses: Vec<f32>,
    joints: Vec<(JointId, JointDesc, Transform)>,
}

/// A drawn group: boxes side by side along drawn directions, each joined to
/// the one before at its shared face's centre or a corner of it.
fn group(seed: u64, g: u64) -> (Vec<BodyDesc>, Vec<(usize, usize, JointDesc)>) {
    let count = 2 + (draw(seed, "count", &[g]) % 7) as usize;
    let mut descs = Vec::new();
    let mut halves = Vec::new();
    let mut centres: Vec<[f32; 3]> = Vec::new();
    let mut joints = Vec::new();
    let base = [
        unit(seed, "x", &[g]) * 4.0 - 2.0,
        2.0 + unit(seed, "y", &[g]) * 3.0,
        unit(seed, "z", &[g]) * 4.0 - 2.0,
    ];
    for i in 0..count {
        let half: [f32; 3] = std::array::from_fn(|k| {
            0.25 + (draw(seed, "half", &[g, i as u64, k as u64]) % 4) as f32 * 0.125
        });
        let centre = if i == 0 {
            base
        } else {
            let previous = centres[i - 1];
            let prev_half: [f32; 3] = halves[i - 1];
            // The first drawn direction whose box overlaps no earlier box.
            let start = draw(seed, "direction", &[g, i as u64]);
            let (axis, sign, centre) = (0..5)
                .map(|turn| match (start + turn) % 5 {
                    0 => (0, 1.0),
                    1 => (0, -1.0),
                    2 => (2, 1.0),
                    3 => (2, -1.0),
                    _ => (1, 1.0),
                })
                .map(|(axis, sign)| {
                    let mut centre = previous;
                    centre[axis] += sign * (prev_half[axis] + half[axis]);
                    (axis, sign, centre)
                })
                .find(|(_, _, centre)| {
                    centres.iter().zip(&halves).all(|(other, other_half)| {
                        (0..3)
                            .any(|k| (centre[k] - other[k]).abs() >= half[k] + other_half[k] - 1e-6)
                    })
                })
                .expect("a chain always has a free side upward");
            // The face point: its centre, or a corner of the smaller face.
            let mut point = previous;
            point[axis] += sign * prev_half[axis];
            if draw(seed, "corner", &[g, i as u64]).is_multiple_of(2) {
                for k in (0..3).filter(|k| *k != axis) {
                    let s = if draw(seed, "corner-side", &[g, i as u64, k as u64]).is_multiple_of(2)
                    {
                        1.0
                    } else {
                        -1.0
                    };
                    point[k] += s * prev_half[k].min(half[k]);
                }
            }
            let kind = match draw(seed, "kind", &[g, i as u64]) % 4 {
                0 | 1 => JointKind::Fixed,
                2 => JointKind::Hinge {
                    limits: draw(seed, "limited", &[g, i as u64])
                        .is_multiple_of(2)
                        .then(|| {
                            let a = unit(seed, "min", &[g, i as u64]) * 1.5;
                            let b = unit(seed, "max", &[g, i as u64]) * 1.5;
                            [-a, b]
                        }),
                },
                _ => JointKind::Ball,
            };
            let turn = axis_turn(draw(seed, "turn", &[g, i as u64]));
            let frame = |c: [f32; 3]| Transform {
                translation: [0, 1, 2].map(|k| point[k] - c[k]),
                rotation: turn,
            };
            joints.push((i - 1, i, (frame(previous), frame(centre), kind)));
            centre
        };
        halves.push(half);
        centres.push(centre);
        descs.push(
            BodyDesc::dynamic()
                .at(Transform::from_translation(centre))
                .with_collider(ColliderDesc::new(ColliderShape::cuboid(half))),
        );
    }
    let joints = joints
        .into_iter()
        .map(|(a, b, (frame_a, frame_b, kind))| {
            // Ids are filled once the bodies exist.
            (
                a,
                b,
                JointDesc::new(
                    BodyId::from_raw(0),
                    BodyId::from_raw(0),
                    frame_a,
                    frame_b,
                    kind,
                ),
            )
        })
        .collect();
    (descs, joints)
}

fn slab() -> BodyDesc {
    BodyDesc::fixed()
        .at(Transform::from_translation([0.0, -0.5, 0.0]))
        .with_collider(ColliderDesc::new(ColliderShape::cuboid([32.0, 0.5, 32.0])))
}

fn build(seed: u64, g: u64) -> Group {
    let (descs, joints) = group(seed, g);
    let masses = descs
        .iter()
        .map(|desc| match desc.colliders[0].shape {
            ColliderShape::Box {
                half_extents: [x, y, z],
            } => 8.0 * x * y * z,
            _ => unreachable!(),
        })
        .collect();
    let mut world = BodyWorld::default();
    world.spawn(slab()).unwrap();
    let bodies: Vec<_> = descs.into_iter().map(|d| world.spawn(d).unwrap()).collect();
    let joints = joints
        .into_iter()
        .map(|(a, b, mut desc)| {
            desc.a = bodies[a];
            desc.b = bodies[b];
            let id = world.spawn_joint(desc.clone()).unwrap();
            let relative = relative(&world, &desc);
            (id, desc, relative)
        })
        .collect();
    Group {
        world,
        bodies,
        masses,
        joints,
    }
}

/// `b`'s pose in `a`'s frame.
fn relative(world: &BodyWorld, joint: &JointDesc) -> Transform {
    let a = world.state(joint.a).unwrap().transform;
    let b = world.state(joint.b).unwrap().transform;
    let inverse = Transform {
        translation: rotate(conj(a.rotation), a.translation.map(|v| -v)),
        rotation: conj(a.rotation),
    };
    compose(inverse, b)
}

fn transforms(world: &BodyWorld) -> Vec<BodyState> {
    world.states()
}

/// One joint's error against its bounds; the worst of each measure goes
/// into `worst` (fixed offset, fixed angle, hinge axis, ball anchor).
fn check(
    world: &BodyWorld,
    joint: &JointDesc,
    spawned: &Transform,
    (slack, bound): (f32, f32),
    at: &str,
    worst: &mut [f32; 4],
) {
    let a = world.state(joint.a).unwrap().transform;
    let b = world.state(joint.b).unwrap().transform;
    let anchor_a = apply(a, joint.frame_a.translation);
    let anchor_b = apply(b, joint.frame_b.translation);
    match joint.kind {
        JointKind::Fixed => {
            let now = relative(world, joint);
            let offset = distance(now.translation, spawned.translation);
            let turn = angle(mul(conj(spawned.rotation), now.rotation));
            worst[0] = worst[0].max(offset);
            worst[1] = worst[1].max(turn);
            assert!(offset <= slack, "fixed offset {offset} at {at}");
            assert!(turn <= bound, "fixed angle {turn} at {at}");
        },
        JointKind::Hinge { limits } => {
            let frame_a = mul(a.rotation, joint.frame_a.rotation);
            let frame_b = mul(b.rotation, joint.frame_b.rotation);
            let axis_a = rotate(frame_a, [1.0, 0.0, 0.0]);
            let axis_b = rotate(frame_b, [1.0, 0.0, 0.0]);
            let off_axis = dot(axis_a, axis_b).clamp(-1.0, 1.0).acos();
            worst[2] = worst[2].max(off_axis);
            assert!(
                off_axis <= bound,
                "hinge off its axis by {off_axis} at {at}"
            );
            assert!(distance(anchor_a, anchor_b) <= slack);
            if let Some([min, max]) = limits {
                let ya = rotate(frame_a, [0.0, 1.0, 0.0]);
                let yb = rotate(frame_b, [0.0, 1.0, 0.0]);
                let turned = dot(cross(ya, yb), axis_a).atan2(dot(ya, yb));
                assert!(
                    turned >= min - bound && turned <= max + bound,
                    "hinge at {turned}, limits {min}..{max}, at {at}"
                );
            }
        },
        JointKind::Ball => {
            let apart = distance(anchor_a, anchor_b);
            worst[3] = worst[3].max(apart);
            assert!(apart <= slack, "ball anchors {apart} apart at {at}");
        },
    }
}

#[test]
fn joints_hold_through_a_drop_and_drawn_impulses() {
    // [impact, settled] × [fixed offset, fixed angle, hinge axis, ball anchor]
    let mut worst = [[0.0f32; 4]; 2];
    let mut kinds = [0usize; 3];
    for seed in [2, 3] {
        for g in 0..6 {
            let mut group = build(seed, g);
            for step in 0..STEPS {
                let (slack, bound) = if step >= SETTLED {
                    (SLACK, ANGLE)
                } else {
                    (IMPACT_SLACK, IMPACT_ANGLE)
                };
                if draw(seed, "kick", &[g, step as u64]).is_multiple_of(40) {
                    let which =
                        draw(seed, "kicked", &[g, step as u64]) as usize % group.bodies.len();
                    let mass = group.masses[which];
                    let impulse = [0, 1, 2]
                        .map(|k| (unit(seed, "impulse", &[g, step as u64, k]) - 0.5) * 4.0 * mass);
                    group
                        .world
                        .apply_impulse(group.bodies[which], impulse)
                        .unwrap();
                }
                let update = group.world.step(DT).unwrap();
                for event in &update.interactions {
                    if event.interaction == Interaction::Contact
                        && event.state == InteractionState::Started
                    {
                        let (a, b) = (event.a.body(), event.b.body());
                        assert!(
                            !group.joints.iter().any(|(_, j, _)| {
                                !j.contacts && ((j.a, j.b) == (a, b) || (j.a, j.b) == (b, a))
                            }),
                            "joined bodies reported a contact"
                        );
                    }
                }
                for (_, joint, spawned) in &group.joints {
                    let at = format!("{seed}/{g}/{step}");
                    check(
                        &group.world,
                        joint,
                        spawned,
                        (slack, bound),
                        &at,
                        &mut worst[usize::from(step >= SETTLED)],
                    );
                }
            }
            for (_, joint, _) in &group.joints {
                kinds[match joint.kind {
                    JointKind::Fixed => 0,
                    JointKind::Hinge { .. } => 1,
                    JointKind::Ball => 2,
                }] += 1;
            }
        }
    }
    assert!(
        kinds.iter().all(|count| *count > 0),
        "a kind was never drawn: {kinds:?}"
    );
    for (phase, worst) in ["impact", "settled"].iter().zip(worst) {
        eprintln!(
            "worst {phase}: fixed {:.5} cells, {:.4} deg; hinge axis {:.4} deg; ball {:.5} cells",
            worst[0],
            worst[1].to_degrees(),
            worst[2].to_degrees(),
            worst[3]
        );
    }
}

#[test]
fn a_despawn_reports_its_joints_once() {
    for g in 0..4 {
        let mut group = build(5, g);
        group.world.step(DT).unwrap();
        let which = draw(5, "despawned", &[g]) as usize % group.bodies.len();
        let body = group.bodies[which];
        let mut expected: Vec<_> = group
            .joints
            .iter()
            .filter(|(_, j, _)| j.a == body || j.b == body)
            .map(|(id, _, _)| *id)
            .collect();
        expected.sort_unstable();
        assert!(!expected.is_empty());
        let listed: Vec<_> = group.world.joints_of(body).map(|(id, _)| id).collect();
        assert_eq!(listed, expected);
        group.world.despawn(body).unwrap();
        let update = group.world.step(DT).unwrap();
        assert_eq!(update.removed_joints, expected);
        assert!(group.world.step(DT).unwrap().removed_joints.is_empty());
        for id in &expected {
            assert!(group.world.joint(*id).is_none());
            assert_eq!(
                group.world.remove_joint(*id),
                Err(BodyError::UnknownJoint(*id))
            );
        }
        // Control: a removed joint reports through its effect, not the list.
        let survivor = group
            .joints
            .iter()
            .find(|(id, _, _)| !expected.contains(id));
        if let Some((id, desc, _)) = survivor {
            assert_eq!(group.world.remove_joint(*id).unwrap(), *desc);
            assert!(group.world.step(DT).unwrap().removed_joints.is_empty());
        }
    }

    // Through the engine: one frame reports them, the next none.
    let mut engine = Engine::new(EngineConfig::default()).unwrap();
    let a = engine.bodies_mut().spawn(group(7, 0).0[0].clone()).unwrap();
    let b = engine.bodies_mut().spawn(group(7, 0).0[1].clone()).unwrap();
    let joint = JointDesc::new(
        a,
        b,
        Transform::IDENTITY,
        Transform::IDENTITY,
        JointKind::Ball,
    );
    engine.queue(BodyCommand::SpawnJoint {
        joint: joint.clone(),
    });
    let frame = engine.step(1).unwrap();
    let CommandEffect::JointSpawned(id) = frame.commands[0].result.clone().unwrap() else {
        panic!("no joint spawned");
    };
    engine.queue(BodyCommand::Despawn { body: a });
    let frame = engine.step(1).unwrap();
    assert_eq!(frame.removed_joints, [id]);
    assert!(engine.step(1).unwrap().removed_joints.is_empty());
    engine.queue(BodyCommand::RemoveJoint { joint: id });
    let frame = engine.step(1).unwrap();
    assert_eq!(frame.commands[0].result, Err(BodyError::UnknownJoint(id)));
}

#[test]
fn refused_joints_change_nothing() {
    let mut group = build(11, 1);
    group.world.step(DT).unwrap();
    let (a, b) = (group.bodies[0], group.bodies[1]);
    let stale = {
        let gone = group.world.spawn(slab()).unwrap();
        group.world.despawn(gone).unwrap();
        gone
    };
    let ok = JointDesc::new(
        a,
        b,
        Transform::IDENTITY,
        Transform::IDENTITY,
        JointKind::Fixed,
    );
    let pi = std::f32::consts::PI;
    let refused = [
        JointDesc { b: a, ..ok.clone() },
        JointDesc {
            b: stale,
            ..ok.clone()
        },
        JointDesc {
            a: BodyId::from_raw(u64::MAX),
            ..ok.clone()
        },
        JointDesc {
            frame_a: Transform::from_translation([f32::NAN, 0.0, 0.0]),
            ..ok.clone()
        },
        JointDesc {
            frame_b: Transform {
                translation: [0.0; 3],
                rotation: [0.0; 4],
            },
            ..ok.clone()
        },
        JointDesc {
            kind: JointKind::Hinge {
                limits: Some([f32::INFINITY, 0.0]),
            },
            ..ok.clone()
        },
        JointDesc {
            kind: JointKind::Hinge {
                limits: Some([0.5, -0.5]),
            },
            ..ok.clone()
        },
        JointDesc {
            kind: JointKind::Hinge {
                limits: Some([-pi - 0.01, 0.0]),
            },
            ..ok.clone()
        },
    ];
    let revision = group.world.revision();
    let states = transforms(&group.world);
    let count = group.world.joints().count();
    for joint in refused {
        let error = group.world.spawn_joint(joint).unwrap_err();
        assert!(matches!(
            error,
            BodyError::InvalidJoint(_) | BodyError::UnknownBody(_)
        ));
        assert_eq!(group.world.revision(), revision);
        assert_eq!(transforms(&group.world), states);
        assert_eq!(group.world.joints().count(), count);
    }
    let unknown = JointId::from_raw(u64::MAX);
    assert_eq!(
        group.world.remove_joint(unknown),
        Err(BodyError::UnknownJoint(unknown))
    );
    assert_eq!(group.world.revision(), revision);
    // Control: the valid joint is accepted and bumps the revision.
    group.world.spawn_joint(ok).unwrap();
    assert_eq!(group.world.revision(), revision + 1);
}

#[test]
fn two_worlds_fed_the_same_commands_agree_bit_for_bit() {
    for g in 0..3 {
        let mut left = build(13, g);
        let mut right = build(13, g);
        for step in 0..STEPS {
            if draw(13, "kick", &[g, step as u64]).is_multiple_of(30) {
                let which = draw(13, "kicked", &[g, step as u64]) as usize % left.bodies.len();
                let impulse = [0, 1, 2].map(|k| unit(13, "impulse", &[g, step as u64, k]) - 0.5);
                left.world
                    .apply_impulse(left.bodies[which], impulse)
                    .unwrap();
                right
                    .world
                    .apply_impulse(right.bodies[which], impulse)
                    .unwrap();
            }
            left.world.step(DT).unwrap();
            right.world.step(DT).unwrap();
            let l = transforms(&left.world);
            let r = transforms(&right.world);
            for (l, r) in l.iter().zip(&r) {
                assert_eq!(
                    l.transform.translation.map(f32::to_bits),
                    r.transform.translation.map(f32::to_bits)
                );
                assert_eq!(
                    l.transform.rotation.map(f32::to_bits),
                    r.transform.rotation.map(f32::to_bits)
                );
            }
        }
    }
}
