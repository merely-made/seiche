// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! S4's admission and layout done-conditions over seeded draws.

use std::collections::{BTreeMap, BTreeSet};

use super::*;
use crate::BrickMap;

/// splitmix64 over a seed and a domain, so every run draws the same.
fn draw(seed: u64, domain: u64, values: &[u64]) -> u64 {
    let mut state = seed ^ domain.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    for value in values {
        state = mix(state ^ value.wrapping_mul(0xBF58_476D_1CE4_E5B9));
    }
    mix(state)
}

fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// A drawn population of contents: grids up to `page` bricks a side, a
/// drawn share of air bricks, each voxel's material drawn.
struct Population {
    contents: Vec<([u8; 32], [u32; 3])>,
    bricks: BTreeMap<([u8; 32], [u32; 3]), Vec<u8>>,
}

impl Population {
    fn new(seed: u64, count: u64, page: u32) -> Self {
        let mut contents = Vec::new();
        let mut bricks = BTreeMap::new();
        for i in 0..count {
            let mut address = [0u8; 32];
            address[..8].copy_from_slice(&draw(seed, 1, &[i]).to_le_bytes());
            let grid = [0, 1, 2].map(|k| 1 + (draw(seed, 2, &[i, k]) % u64::from(page)) as u32);
            let air = draw(seed, 3, &[i]) % 4;
            for z in 0..grid[2] {
                for y in 0..grid[1] {
                    for x in 0..grid[0] {
                        let c = [x, y, z].map(u64::from);
                        let mut raw = vec![0u8; 512];
                        if draw(seed, 4, &[i, c[0], c[1], c[2]]) % 4 >= air {
                            for (v, byte) in raw.iter_mut().enumerate() {
                                let d = draw(seed, 5, &[i, c[0], c[1], c[2], v as u64]);
                                *byte = if d.is_multiple_of(3) {
                                    0
                                } else {
                                    1 + (d % 200) as u8
                                };
                            }
                        }
                        bricks.insert((address, [x, y, z]), raw);
                    }
                }
            }
            contents.push((address, grid));
        }
        Self { contents, bricks }
    }

    fn source<'a>(&'a self) -> impl FnMut([u8; 32], [u32; 3]) -> Option<&'a [u8]> {
        |address, at| self.bricks.get(&(address, at)).map(Vec::as_slice)
    }

    fn material(&self, address: [u8; 32], voxel: [u32; 3]) -> u8 {
        let brick = voxel.map(|v| v / 8);
        let local = voxel.map(|v| v % 8);
        self.bricks[&(address, brick)][((local[1] * 8 + local[2]) * 8 + local[0]) as usize]
    }
}

fn snapshot(map: &ContentMap) -> impl PartialEq + std::fmt::Debug + use<> {
    (
        map.projection_revision,
        map.pointers.clone(),
        map.atlas.clone(),
        map.resident.clone(),
        map.pages.clone(),
        map.free_slots.clone(),
    )
}

fn limits() -> AtlasLimits {
    AtlasLimits {
        max_texture_dimension_3d: 2048,
        max_atlas_bytes: 8 << 20,
    }
}

/// The invariants every map holds after every retarget.
fn check(map: &ContentMap, population: &Population, seed: u64) {
    let mut slots = BTreeSet::new();
    let mut boxes: Vec<([u32; 3], u32)> = Vec::new();
    for (address, (page, grid, pointers)) in &map.resident {
        for slot in pointers.iter().filter(|s| **s != 0) {
            assert!(slots.insert(*slot), "two contents share slot {slot}");
        }
        let edge = Pages::edge_for(*grid);
        for (other, other_edge) in &boxes {
            let apart =
                (0..3).any(|k| page[k] + edge <= other[k] || other[k] + other_edge <= page[k]);
            assert!(apart, "page boxes overlap");
        }
        boxes.push((*page, edge));
        // Drawn voxels and every brick's corners read as the source.
        let extent = grid.map(|g| g * 8);
        let mut voxels: Vec<[u32; 3]> = (0..64)
            .map(|i| {
                std::array::from_fn(|k| {
                    let d = draw(seed, 6, &[address[0].into(), i, k as u64]);
                    (d % u64::from(extent[k])) as u32
                })
            })
            .collect();
        voxels.push(extent.map(|e| e - 1));
        voxels.push([0; 3]);
        for voxel in voxels {
            assert_eq!(
                map.material_at(*address, voxel.map(|v| v as i32)),
                population.material(*address, voxel)
            );
        }
        // Control: outside the grid is air.
        assert_eq!(map.material_at(*address, extent.map(|e| e as i32)), 0);
        assert_eq!(map.material_at(*address, [-1, 0, 0]), 0);
    }
    let capacity = (map.rows * ROW_SLOTS) as usize;
    assert_eq!(slots.len() + map.free_slots.len(), capacity);
}

#[test]
fn admission_under_churn_keeps_its_invariants() {
    for seed in [1, 2, 3] {
        let population = Population::new(seed, 40, 8);
        let mut map =
            ContentMap::with_limits(BrickProjectionRevision(0), 2, 600, 8, 32, limits()).unwrap();
        let mut twin = map.clone();
        let mut skipped_seen = 0;
        for call in 0..30u64 {
            let count = 1 + draw(seed, 7, &[call]) % 30;
            let wanted: Vec<_> = (0..count)
                .map(|i| population.contents[(draw(seed, 8, &[call, i]) % 40) as usize])
                .collect();
            let before: BTreeMap<_, _> = map.resident.clone();
            let revision = BrickProjectionRevision(call + 1);
            let loaded = map
                .retarget(revision, wanted.clone(), population.source())
                .unwrap();
            twin.retarget(revision, wanted.clone(), population.source())
                .unwrap();
            assert_eq!(
                snapshot(&map),
                snapshot(&twin),
                "same inputs, same assignment"
            );
            check(&map, &population, seed);
            // A content resident across the call never moved.
            for (address, held) in &map.resident {
                if let Some(previous) = before.get(address)
                    && !loaded.contains(address)
                {
                    assert_eq!(held, previous);
                }
            }
            // Each skipped content would not fit with everything after it gone.
            let mut seen = BTreeSet::new();
            let order: Vec<_> = wanted.iter().filter(|(a, _)| seen.insert(*a)).collect();
            for (index, (address, grid)) in order.iter().enumerate() {
                if map.resident.contains_key(address) {
                    continue;
                }
                skipped_seen += 1;
                let mut alone = map.clone();
                let mut kept: Vec<_> = order[..index]
                    .iter()
                    .filter(|(a, _)| map.resident.contains_key(a))
                    .map(|(a, g)| (*a, *g))
                    .collect();
                kept.push((*address, *grid));
                let loaded = alone
                    .retarget(BrickProjectionRevision(10_000), kept, population.source())
                    .unwrap();
                assert!(!loaded.contains(address), "a skipped content fits");
            }
        }
        assert!(skipped_seen > 0, "no draw ever filled the map");
        // Evicting everything merges the pool back to whole pages.
        map.retarget(BrickProjectionRevision(100), [], population.source())
            .unwrap();
        assert!(map.pages.whole());
        assert!(map.pointers.iter().all(|p| *p == 0));
        assert_eq!(map.free_slots.len(), (map.rows * ROW_SLOTS) as usize);
    }
}

#[test]
fn an_unchanged_set_is_a_no_op_and_a_change_needs_a_revision() {
    let population = Population::new(9, 6, 4);
    let mut map =
        ContentMap::with_limits(BrickProjectionRevision(0), 0, 256, 4, 16, limits()).unwrap();
    let wanted = population.contents.clone();
    let loaded = map
        .retarget(
            BrickProjectionRevision(1),
            wanted.clone(),
            population.source(),
        )
        .unwrap();
    assert_eq!(
        loaded,
        wanted.iter().map(|(a, _)| *a).collect::<Vec<_>>(),
        "priority order"
    );
    let before = snapshot(&map);
    assert!(
        map.retarget(
            BrickProjectionRevision(1),
            wanted.clone(),
            population.source()
        )
        .unwrap()
        .is_empty()
    );
    assert_eq!(snapshot(&map), before);
    assert_eq!(
        map.retarget(
            BrickProjectionRevision(1),
            wanted[1..].to_vec(),
            population.source()
        ),
        Err(BrickMapError::ProjectionNotAdvanced {
            current: 1,
            offered: 1
        })
    );
    assert_eq!(snapshot(&map), before);
}

#[test]
fn refusals_leave_the_map_unchanged() {
    let population = Population::new(11, 8, 4);
    let mut map =
        ContentMap::with_limits(BrickProjectionRevision(0), 1, 256, 4, 16, limits()).unwrap();
    map.retarget(
        BrickProjectionRevision(1),
        population.contents[..4].to_vec(),
        population.source(),
    )
    .unwrap();
    let before = snapshot(&map);
    let next = BrickProjectionRevision(2);
    let wide = ([7u8; 32], [5, 1, 1]);
    assert!(matches!(
        map.retarget(next, [population.contents[4], wide], population.source()),
        Err(BrickMapError::ContentTooLarge { .. })
    ));
    let absent = ([8u8; 32], [1, 1, 1]);
    assert!(matches!(
        map.retarget(next, [population.contents[5], absent], population.source()),
        Err(BrickMapError::MissingBrick { .. })
    ));
    let short = [1u8; 7];
    assert!(matches!(
        map.retarget(next, [population.contents[6]], |_, _| Some(
            short.as_slice()
        )),
        Err(BrickMapError::InvalidBrickLength { .. })
    ));
    assert_eq!(snapshot(&map), before);

    let refused = [
        ContentMap::with_limits(BrickProjectionRevision(0), 0, 1, 3, 12, limits()),
        ContentMap::with_limits(BrickProjectionRevision(0), 0, 1, 4, 12, limits()),
        ContentMap::with_limits(BrickProjectionRevision(0), 0, 1, 8, 4, limits()),
        ContentMap::with_limits(BrickProjectionRevision(0), 0, 1, 8, 4096, limits()),
    ];
    for result in refused {
        assert!(matches!(result, Err(BrickMapError::PoolExceeded { .. })));
    }
    assert_eq!(
        ContentMap::with_limits(BrickProjectionRevision(0), 62, 1024, 8, 64, limits()).err(),
        Some(BrickMapError::RowsExceeded {
            rows: 66,
            maximum: 64
        })
    );
}

#[test]
fn terrain_and_content_slot_boxes_are_disjoint_in_one_atlas() {
    for i in 0..24u64 {
        let terrain_bricks = 1 + (draw(13, 9, &[i]) % 3000) as usize;
        let content_bricks = 1 + (draw(13, 10, &[i]) % 3000) as usize;
        let card = limits();
        let rows = card.rows_for(terrain_bricks).unwrap();
        let terrain =
            BrickMap::with_limits(BrickProjectionRevision(0), terrain_bricks, [4; 3], card)
                .unwrap();
        let Ok(content) = ContentMap::with_limits(
            BrickProjectionRevision(0),
            rows,
            content_bricks,
            8,
            64,
            card,
        ) else {
            assert!(rows + content_bricks.div_ceil(256) as u32 > card.max_rows());
            continue;
        };
        let shared = [128, (rows + content.rows) * 8, 128];
        assert!(content.rows + rows <= card.max_rows());
        let mut boxes = BTreeSet::new();
        for slot in 1..=terrain.capacity() as u32 {
            let origin = terrain.atlas_slot_origin(slot).unwrap();
            assert!(origin[1] < rows * 8);
            assert!((0..3).all(|k| origin[k] + 8 <= shared[k]));
            assert!(boxes.insert(origin));
        }
        let first = rows * ROW_SLOTS + 1;
        for slot in first..first + content.rows * ROW_SLOTS {
            let origin = content.slot_origin(slot).unwrap();
            assert!(origin[1] >= rows * 8);
            assert!((0..3).all(|k| origin[k] + 8 <= shared[k]));
            assert!(boxes.insert(origin), "a content slot box is a terrain one");
        }
        // Control: the slot past the map's rows is not its own.
        assert!(
            content
                .slot_origin(first + content.rows * ROW_SLOTS)
                .is_none()
        );
        assert!(content.slot_origin(first - 1).is_none());
        assert_eq!(content.atlas_origin(), [0, rows * 8, 0]);
    }
}
