// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! Content grids at drawn pool bases walk, hit for hit, as the same bricks
//! do in a standalone `BrickMap`, and both match the exact walk (S4).

use super::*;
use crate::ContentMap;

/// A drawn content: its address, grid in bricks, and solid bricks' bytes.
type Content = ([u8; 32], [u32; 3], BTreeMap<[u32; 3], Vec<u8>>);

/// Drawn contents: grids up to 4 bricks a side, each voxel solid by a drawn
/// share in [`material_of`]'s materials.
fn contents(stream: &mut Stream, count: usize) -> Vec<Content> {
    (0..count)
        .map(|i| {
            let mut address = [0u8; 32];
            address[0] = i as u8;
            address[1] = 0xC0;
            let grid = [0, 1, 2].map(|_| 1 + stream.below(4) as u32);
            let share = stream.within(0.02, 0.4);
            let mut bricks = BTreeMap::new();
            for z in 0..grid[2] {
                for y in 0..grid[1] {
                    for x in 0..grid[0] {
                        let mut raw = vec![0u8; 512];
                        for vy in 0..8 {
                            for vz in 0..8 {
                                for vx in 0..8 {
                                    if stream.unit() < share {
                                        let at =
                                            [x * 8 + vx, y * 8 + vy, z * 8 + vz].map(|v| v as i32);
                                        raw[((vy * 8 + vz) * 8 + vx) as usize] = material_of(at);
                                    }
                                }
                            }
                        }
                        bricks.insert([x, y, z], raw);
                    }
                }
            }
            (address, grid, bricks)
        })
        .collect()
}

#[test]
fn content_walks_match_a_standalone_map_and_the_exact_walk() {
    let mut stream = Stream(0x5EED_C0DE);
    let drawn = contents(&mut stream, 12);
    let card = AtlasLimits {
        max_texture_dimension_3d: 2048,
        max_atlas_bytes: 8 << 20,
    };
    let mut map =
        ContentMap::with_limits(BrickProjectionRevision(0), 3, 1024, 4, 16, card).unwrap();
    // A drawn prefix first, so later contents land at bases other than the
    // first pages.
    let split = 1 + stream.below(6) as usize;
    let wanted = |range: std::ops::Range<usize>| {
        drawn[range]
            .iter()
            .map(|(address, grid, _)| (*address, *grid))
            .collect::<Vec<_>>()
    };
    let source = |address: [u8; 32], at: [u32; 3]| {
        drawn
            .iter()
            .find(|(a, ..)| *a == address)
            .and_then(|(_, _, bricks)| bricks.get(&at))
            .map(Vec::as_slice)
    };
    map.retarget(BrickProjectionRevision(1), wanted(0..split), source)
        .unwrap();
    map.retarget(BrickProjectionRevision(2), wanted(split..12), source)
        .unwrap();
    map.retarget(BrickProjectionRevision(3), wanted(0..12), source)
        .unwrap();
    let mut bases = BTreeSet::new();
    let mut rays = 0;
    let mut hits = 0;
    let mut tally = Tally::default();
    for (address, grid, bricks) in &drawn {
        let space = map.space(*address).expect("every content fits");
        bases.insert(space.pointer_base);
        let keys: Vec<BrickKey> = bricks.keys().map(|k| k.map(|v| v as i16)).collect();
        let standalone = BrickMap::from_keys(BrickProjectionRevision(0), keys, |key| {
            bricks.get(&key.map(|v| v as u32)).map(Vec::as_slice)
        })
        .unwrap();
        assert_eq!(standalone.pointer_extent(), *grid);
        let extent = grid.map(|g| g as f64 * 8.0);
        for _ in 0..400 {
            let target = [0, 1, 2].map(|k| stream.within(0.0, extent[k]) as f32);
            let eye = [0, 1, 2].map(|k| stream.within(-40.0, extent[k] + 40.0) as f32);
            let direction = [0, 1, 2].map(|k| target[k] - eye[k]);
            let far = 200.0;
            let content = map.trace(*address, eye, direction, far).unwrap();
            let terrain = standalone.trace(eye, direction, far);
            assert_eq!(content, terrain, "the pool walk differs from the map's");
            let hit = match content {
                BrickTrace::Hit(hit) => Some(hit),
                _ => None,
            };
            hits += usize::from(hit.is_some());
            rays += 1;
            let truth = exact(&space, far, eye, direction, |voxel| {
                map.material_at(*address, voxel)
            });
            tally.add(hit, &truth);
        }
    }
    assert!(bases.len() > 6, "drawn contents shared too few bases");
    assert!(hits * 4 > rays, "too few rays hit: {hits} of {rays}");
    assert_eq!(tally.faults, 0, "{tally:?}");
}
