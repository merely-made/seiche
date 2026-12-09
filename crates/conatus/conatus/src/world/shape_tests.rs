// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! S3's done-conditions over seeded draws: shared voxel shapes and explicit
//! mass, each beside a control.

use sha2::{Digest, Sha256};

use super::*;
use crate::ColliderDesc;

const DT: f32 = 1.0 / 60.0;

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

/// Drawn content: a drawn size up to `cap` a side, a drawn share solid.
fn content(seed: u64, i: u64, cap: u64) -> Vec<[i32; 3]> {
    let size = [0, 1, 2].map(|k| 1 + draw(seed, "size", &[i, k]) % cap);
    let mut cells = Vec::new();
    for x in 0..size[0] {
        for y in 0..size[1] {
            for z in 0..size[2] {
                if !draw(seed, "cell", &[i, x, y, z]).is_multiple_of(3) {
                    cells.push([x as i32, y as i32, z as i32]);
                }
            }
        }
    }
    if cells.is_empty() {
        cells.push([0, 0, 0]);
    }
    cells
}

fn grid(cells: Vec<[i32; 3]>) -> ColliderShape {
    ColliderShape::VoxelGrid {
        cell_size: [1.0; 3],
        occupied: cells,
    }
}

fn slab() -> BodyDesc {
    BodyDesc::fixed()
        .at(Transform::from_translation([0.0, -0.5, 0.0]))
        .with_collider(ColliderDesc::new(ColliderShape::cuboid([64.0, 0.5, 64.0])))
}

fn placement(seed: u64, i: u64) -> Transform {
    let axis = [0, 1, 2].map(|k| unit(seed, "axis", &[i, k]) - 0.5);
    let length = axis.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-3);
    let half = unit(seed, "angle", &[i]) * 0.6;
    let s = half.sin() / length;
    Transform {
        translation: [
            (i % 4) as f32 * 9.0 - 14.0,
            3.0 + unit(seed, "height", &[i]) * 4.0,
            (i / 4) as f32 * 9.0 - 14.0,
        ],
        rotation: [axis[0] * s, axis[1] * s, axis[2] * s, half.cos()],
    }
}

#[test]
fn a_thousand_bodies_hold_one_shape() {
    let mut world = BodyWorld::new([0.0; 3]);
    let cells = content(1, 0, 64);
    assert!(cells.len() > 1000);
    let shape = world.insert_shape(grid(cells)).unwrap();
    let mut colliders = Vec::new();
    for i in 0..1000u64 {
        let body = world
            .spawn(
                BodyDesc::dynamic()
                    .at(Transform::from_translation([i as f32 * 70.0, 0.0, 0.0]))
                    .with_collider(ColliderDesc::new(ColliderShape::Shared { shape })),
            )
            .unwrap();
        colliders.push(ColliderId::new(body, 0));
    }
    assert!(
        colliders
            .iter()
            .all(|collider| world.backend.shares_shape(*collider, shape))
    );
    // Control: an owned grid of the same cells is its own allocation.
    let other = world.insert_shape(grid(content(1, 0, 64))).unwrap();
    assert!(!world.backend.shares_shape(colliders[0], other));
}

#[test]
fn shared_and_owned_grids_fall_alike_bit_for_bit() {
    for seed in [2, 3] {
        let mut shared = BodyWorld::default();
        let mut owned = BodyWorld::default();
        shared.spawn(slab()).unwrap();
        owned.spawn(slab()).unwrap();
        let contents: Vec<_> = (0..3).map(|i| content(seed, i, 6)).collect();
        let shapes: Vec<_> = contents
            .iter()
            .map(|cells| shared.insert_shape(grid(cells.clone())).unwrap())
            .collect();
        for i in 0..12u64 {
            let which = (draw(seed, "which", &[i]) % 3) as usize;
            let at = placement(seed, i);
            shared
                .spawn(BodyDesc::dynamic().at(at).with_collider(ColliderDesc::new(
                    ColliderShape::Shared {
                        shape: shapes[which],
                    },
                )))
                .unwrap();
            owned
                .spawn(
                    BodyDesc::dynamic()
                        .at(at)
                        .with_collider(ColliderDesc::new(grid(contents[which].clone()))),
                )
                .unwrap();
        }
        for _ in 0..300 {
            shared.step(DT).unwrap();
            owned.step(DT).unwrap();
        }
        let (a, b) = (shared.states(), owned.states());
        assert_eq!(a.len(), b.len());
        let mut moved = 0;
        for (a, b) in a.iter().zip(&b) {
            assert_eq!(
                a.transform.translation.map(f32::to_bits),
                b.transform.translation.map(f32::to_bits)
            );
            assert_eq!(
                a.transform.rotation.map(f32::to_bits),
                b.transform.rotation.map(f32::to_bits)
            );
            moved += usize::from(a.transform.translation[1] < 3.0);
        }
        assert!(moved > 10, "the drop did not happen");
    }
}

#[test]
fn editing_one_shared_collider_leaves_the_others() {
    let mut world = BodyWorld::new([0.0; 3]);
    let cells = content(4, 0, 8);
    let shape = world.insert_shape(grid(cells.clone())).unwrap();
    let ids: Vec<_> = (0..3)
        .map(|i| {
            let body = world
                .spawn(
                    BodyDesc::fixed()
                        .at(Transform::from_translation([i as f32 * 20.0, 0.0, 0.0]))
                        .with_collider(ColliderDesc::new(ColliderShape::Shared { shape })),
                )
                .unwrap();
            ColliderId::new(body, 0)
        })
        .collect();
    let read = |world: &BodyWorld, collider| -> Vec<[i32; 3]> {
        let mut cells: Vec<_> = world.voxel_cells(collider, None).unwrap().collect();
        cells.sort_unstable();
        cells
    };
    let mut sorted = cells.clone();
    sorted.sort_unstable();
    let edits: Vec<_> = (0..8u64)
        .map(|i| VoxelEdit {
            cell: [0, 1, 2].map(|k| (draw(4, "edit", &[i, k]) % 8) as i32),
            filled: draw(4, "fill", &[i]).is_multiple_of(2),
        })
        .collect();
    let summary = world.edit_voxels(ids[1], edits).unwrap();
    assert!(summary.changed > 0);
    assert_ne!(read(&world, ids[1]), sorted);
    assert_eq!(read(&world, ids[0]), sorted);
    assert_eq!(read(&world, ids[2]), sorted);
    assert!(world.backend.shares_shape(ids[0], shape));
    assert!(!world.backend.shares_shape(ids[1], shape));
    // A later body on the shape holds the original cells.
    let later = world
        .spawn(BodyDesc::fixed().with_collider(ColliderDesc::new(ColliderShape::Shared { shape })))
        .unwrap();
    assert_eq!(read(&world, ColliderId::new(later, 0)), sorted);
}

#[test]
fn a_removed_shape_keeps_its_colliders_and_refuses_new_ones() {
    let mut world = BodyWorld::default();
    world.spawn(slab()).unwrap();
    let shape = world.insert_shape(grid(content(5, 0, 4))).unwrap();
    let body = world
        .spawn(
            BodyDesc::dynamic()
                .at(Transform::from_translation([0.0, 3.0, 0.0]))
                .with_collider(ColliderDesc::new(ColliderShape::Shared { shape })),
        )
        .unwrap();
    world.remove_shape(shape).unwrap();
    assert_eq!(world.shape_count(), 0);
    for _ in 0..300 {
        world.step(DT).unwrap();
    }
    // It landed on the slab rather than falling through.
    let y = world.state(body).unwrap().transform.translation[1];
    assert!((-0.5..3.0).contains(&y), "fell to {y}");
    let revision = world.revision();
    let count = world.len();
    assert_eq!(
        world.spawn(
            BodyDesc::dynamic().with_collider(ColliderDesc::new(ColliderShape::Shared { shape }))
        ),
        Err(BodyError::UnknownShape(shape))
    );
    assert_eq!((world.revision(), world.len()), (revision, count));
}

/// A drawn positive-definite tensor: drawn principal moments turned by a
/// drawn rotation, as (xx, yy, zz, xy, xz, yz).
fn tensor(seed: u64, i: u64) -> [f32; 6] {
    let moments = [0, 1, 2].map(|k| 0.2 + unit(seed, "moment", &[i, k]) * 4.0);
    let q = {
        let raw = [0, 1, 2, 3].map(|k| unit(seed, "rotation", &[i, k]) - 0.5);
        let n = raw.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-3);
        raw.map(|v| v / n)
    };
    let [x, y, z, w] = q.map(f64::from);
    let r = [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ];
    let m = |a: usize, b: usize| -> f32 {
        (0..3)
            .map(|k| r[a][k] * f64::from(moments[k]) * r[b][k])
            .sum::<f64>() as f32
    };
    [m(0, 0), m(1, 1), m(2, 2), m(0, 1), m(0, 2), m(1, 2)]
}

#[test]
fn explicit_mass_is_the_body_s_mass() {
    for i in 0..24u64 {
        let mut world = BodyWorld::new([0.0; 3]);
        let mass = MassProperties {
            mass: 0.5 + unit(6, "mass", &[i]) * 40.0,
            centre: [0, 1, 2].map(|k| unit(6, "centre", &[i, k]) - 0.5),
            inertia: tensor(6, i),
        };
        let body = world
            .spawn(
                BodyDesc::dynamic()
                    .with_collider(ColliderDesc::new(grid(content(6, i, 4))))
                    .with_mass(mass),
            )
            .unwrap();
        let (held, centre, inertia) = world.backend.mass_of(body);
        assert!(
            (held - mass.mass).abs() <= 1e-5 * mass.mass,
            "{held} vs {}",
            mass.mass
        );
        assert_eq!(centre, mass.centre);
        let [xx, yy, zz, xy, xz, yz] = mass.inertia;
        let given = [[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]];
        let norm = |m: [[f32; 3]; 3]| m.iter().flatten().map(|v| v * v).sum::<f32>().sqrt();
        let diff: [[f32; 3]; 3] =
            std::array::from_fn(|a| std::array::from_fn(|b| inertia[a][b] - given[a][b]));
        assert!(
            norm(diff) <= 1e-4 * norm(given),
            "inertia {inertia:?} vs {given:?}"
        );

        let impulse = [0, 1, 2].map(|k| (unit(6, "impulse", &[i, k]) - 0.5) * 10.0);
        world.apply_impulse(body, impulse).unwrap();
        let velocity = world.state(body).unwrap().velocity.linear;
        for k in 0..3 {
            let expected = impulse[k] / mass.mass;
            assert!(
                (velocity[k] - expected).abs() <= 1e-5 * expected.abs().max(1e-3),
                "{velocity:?} vs {impulse:?} / {}",
                mass.mass
            );
        }
    }
    // Control: without explicit mass, density times volume.
    let mut world = BodyWorld::new([0.0; 3]);
    let body = world
        .spawn(
            BodyDesc::dynamic().with_collider(ColliderDesc::new(ColliderShape::cuboid([0.5; 3]))),
        )
        .unwrap();
    assert!((world.backend.mass_of(body).0 - 1.0).abs() < 1e-5);
}

#[test]
fn an_off_centre_mass_tips_toward_its_side() {
    for i in 0..16u64 {
        let side = if draw(7, "side", &[i]).is_multiple_of(2) {
            1.0
        } else {
            -1.0
        };
        let offset = side * (0.05 + unit(7, "offset", &[i]) * 0.3);
        let mut world = BodyWorld::default();
        world.spawn(slab()).unwrap();
        // A unit cube standing on its bottom edge along z, balanced if uniform.
        let quarter = std::f32::consts::FRAC_PI_8;
        let rotation = [0.0, 0.0, quarter.sin(), quarter.cos()];
        let h = std::f32::consts::SQRT_2 * 0.5;
        // The offset in body axes that lies along world x: turned back by
        // the body's eighth turn about z.
        let r = std::f32::consts::FRAC_1_SQRT_2;
        let local = [offset * r, -offset * r, 0.0];
        let body = world
            .spawn(
                BodyDesc::dynamic()
                    .at(Transform {
                        translation: [0.0, h + 0.001, 0.0],
                        rotation,
                    })
                    .with_collider(ColliderDesc::new(ColliderShape::cuboid([0.5; 3])))
                    .with_mass(MassProperties {
                        mass: 1.0,
                        centre: local,
                        inertia: [1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 0.0, 0.0, 0.0],
                    }),
            )
            .unwrap();
        let mut turned = 0.0;
        for _ in 0..20 {
            world.step(DT).unwrap();
            turned = world.state(body).unwrap().velocity.angular[2];
            if turned.abs() > 1e-3 {
                break;
            }
        }
        // Toward +x is a turn about -z.
        assert!(turned * side < 0.0, "offset {offset} turned {turned}");
    }
}

#[test]
fn refused_shapes_and_masses_change_nothing() {
    let mut world = BodyWorld::default();
    let shape = world.insert_shape(grid(vec![[0, 0, 0]])).unwrap();
    let body = world
        .spawn(
            BodyDesc::dynamic().with_collider(ColliderDesc::new(ColliderShape::Shared { shape })),
        )
        .unwrap();
    let revision = world.revision();
    let states = world.states();
    let ok = MassProperties {
        mass: 1.0,
        centre: [0.0; 3],
        inertia: [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
    };
    let bad_masses = [
        MassProperties { mass: 0.0, ..ok },
        MassProperties { mass: -1.0, ..ok },
        MassProperties {
            mass: f32::NAN,
            ..ok
        },
        MassProperties {
            centre: [f32::INFINITY, 0.0, 0.0],
            ..ok
        },
        MassProperties {
            inertia: [1.0, 1.0, f32::NAN, 0.0, 0.0, 0.0],
            ..ok
        },
        MassProperties {
            inertia: [1.0, 1.0, -1.0, 0.0, 0.0, 0.0],
            ..ok
        },
        MassProperties {
            inertia: [1.0, 1.0, 1.0, 2.0, 0.0, 0.0],
            ..ok
        },
        MassProperties {
            inertia: [1.0, 1.0, 1.0, 0.9, 0.9, -0.9],
            ..ok
        },
    ];
    for mass in bad_masses {
        let refused = world.spawn(
            BodyDesc::dynamic()
                .with_collider(ColliderDesc::new(ColliderShape::sphere(1.0)))
                .with_mass(mass),
        );
        assert!(
            matches!(refused, Err(BodyError::InvalidBody(_))),
            "{mass:?}"
        );
    }
    assert!(world.insert_shape(ColliderShape::Shared { shape }).is_err());
    assert!(world.insert_shape(ColliderShape::sphere(-1.0)).is_err());
    let unknown = ShapeId::from_raw(99);
    assert_eq!(
        world.remove_shape(unknown),
        Err(BodyError::UnknownShape(unknown))
    );
    assert_eq!(
        world.overlaps(
            Transform::IDENTITY,
            &ColliderShape::Shared { shape: unknown },
            SpatialFilter::default()
        ),
        Err(BodyError::UnknownShape(unknown))
    );
    assert_eq!(world.revision(), revision);
    assert_eq!(world.states(), states);
    assert_eq!(world.shape_count(), 1);
    assert_eq!(world.len(), 1);
    // Control: the valid mass is accepted.
    world
        .spawn(
            BodyDesc::dynamic()
                .with_collider(ColliderDesc::new(ColliderShape::sphere(1.0)))
                .with_mass(ok),
        )
        .unwrap();
    assert!(world.contains(body));
}
