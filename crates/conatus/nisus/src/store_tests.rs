// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! S1's done-conditions over seeded draws, each beside a hand-built control.

use std::collections::{BTreeMap, BTreeSet};

use sha2::{Digest, Sha256};

use super::*;
use crate::hex;

const EXTENT: [u32; 3] = [8, 8, 8];
const CELLS: usize = 512;

/// A domain-separated SHA-256 draw, as Isometer's hunk tests draw.
fn draw(seed: u64, domain: &str, values: &[i64]) -> u64 {
    let mut hash = Sha256::new();
    hash.update(seed.to_le_bytes());
    hash.update((domain.len() as u64).to_le_bytes());
    hash.update(domain.as_bytes());
    for value in values {
        hash.update(value.to_le_bytes());
    }
    u64::from_le_bytes(hash.finalize()[..8].try_into().unwrap())
}

fn span(seed: u64, domain: &str, values: &[i64], low: i64, high: i64) -> i64 {
    low + (draw(seed, domain, values) % (high - low + 1) as u64) as i64
}

/// A seeded layered baseline: ground below a drawn surface per column,
/// strata by height, drawn voids. Values 0 to 63.
fn baseline_cell(seed: u64, cell: [i64; 3]) -> u8 {
    let [x, y, z] = cell;
    let surface = span(seed, "surface", &[x.div_euclid(4), z.div_euclid(4)], -6, 10);
    if y > surface {
        return 0;
    }
    if draw(seed, "void", &[x, y, z]).is_multiple_of(7) {
        return 0;
    }
    (1 + (y.rem_euclid(9) * 7 + draw(seed, "stratum", &[y]) as i64 % 5) % 63) as u8
}

fn baseline_cells(seed: u64, chunk: [i64; 3]) -> Vec<u8> {
    type Memo = BTreeMap<(u64, [i64; 3]), Vec<u8>>;
    thread_local! {
        static MEMO: std::cell::RefCell<Memo> = const { std::cell::RefCell::new(BTreeMap::new()) };
    }
    if let Some(cells) = MEMO.with(|memo| memo.borrow().get(&(seed, chunk)).cloned()) {
        return cells;
    }
    let cells = derive_baseline(seed, chunk);
    MEMO.with(|memo| memo.borrow_mut().insert((seed, chunk), cells.clone()));
    cells
}

fn derive_baseline(seed: u64, chunk: [i64; 3]) -> Vec<u8> {
    let mut cells = Vec::with_capacity(CELLS);
    for y in 0..8 {
        for z in 0..8 {
            for x in 0..8 {
                cells.push(baseline_cell(
                    seed,
                    [chunk[0] * 8 + x, chunk[1] * 8 + y, chunk[2] * 8 + z],
                ));
            }
        }
    }
    cells
}

fn baseline(seed: u64) -> impl FnMut([i64; 3]) -> Option<Vec<u8>> {
    move |chunk| Some(baseline_cells(seed, chunk))
}

/// The dense oracle: every written cell, cell by cell.
#[derive(Default, Clone)]
struct Oracle(BTreeMap<[i64; 3], u8>);

impl Oracle {
    fn read(&self, seed: u64, cell: [i64; 3]) -> u8 {
        self.0
            .get(&cell)
            .copied()
            .unwrap_or_else(|| baseline_cell(seed, cell))
    }
}

fn read(store: &SiteStore<u8>, seed: u64, cell: [i64; 3]) -> u8 {
    store
        .get(cell)
        .copied()
        .unwrap_or_else(|| baseline_cell(seed, cell))
}

/// Cells in a drawn box spanning negative coordinates; a share put the
/// baseline's own value back.
fn drawn_write(seed: u64, write: i64, oracle: &Oracle) -> Vec<([i64; 3], u8)> {
    let count = span(seed, "count", &[write], 1, 40);
    let low = [0, 1, 2].map(|k| span(seed, "low", &[write, k], -20, 4));
    let size = [0, 1, 2].map(|k| span(seed, "size", &[write, k], 1, 18));
    let restore = draw(seed, "restore", &[write]).is_multiple_of(4);
    (0..count)
        .map(|i| {
            let cell: [i64; 3] = std::array::from_fn(|k| {
                low[k] + span(seed, "cell", &[write, i, k as i64], 0, size[k] - 1)
            });
            let value = if restore || draw(seed, "back", &[write, i]).is_multiple_of(5) {
                baseline_cell(seed, cell)
            } else {
                let _ = oracle;
                span(seed, "value", &[write, i], 0, 63) as u8
            };
            (cell, value)
        })
        .collect()
}

/// Invariants 1 and 2 against recomputed baselines.
fn check_invariants(store: &SiteStore<u8>, seed: u64) {
    let mut holders: BTreeMap<[u8; 32], u32> = BTreeMap::new();
    for (chunk, (content, base)) in &store.deviations {
        assert_ne!(content, base, "a deviation equal to its baseline");
        assert_eq!(*base, brick_address(EXTENT, &baseline_cells(seed, *chunk)));
        *holders.entry(*content).or_default() += 1;
    }
    let counted: BTreeMap<_, _> = store
        .contents
        .iter()
        .map(|(address, (cells, held))| {
            assert_eq!(*address, brick_address(EXTENT, cells));
            (*address, *held)
        })
        .collect();
    assert_eq!(holders, counted);
}

fn bytes(store: &SiteStore<u8>) -> Vec<u8> {
    postcard::to_allocvec(store).unwrap()
}

#[test]
fn the_store_reads_as_the_dense_oracle_and_undoes_to_nothing() {
    for seed in [1312, 1313, 1314] {
        let mut store = SiteStore::new(EXTENT, 1024).unwrap();
        let mut oracle = Oracle::default();
        let mut patches = Vec::new();
        let mut restoring_writes = 0;
        for write in 0..120 {
            let edits = drawn_write(seed, write, &oracle);
            let before = store.revision();
            let touched: BTreeSet<_> = edits
                .iter()
                .map(|(cell, _)| split_voxel_address(*cell, EXTENT).unwrap().chunk)
                .collect();
            let result = store
                .apply_edits(before, 64, edits.clone(), baseline(seed))
                .unwrap();
            let finals: BTreeMap<_, _> = edits.iter().copied().collect();
            let mut changed = BTreeSet::new();
            for (cell, value) in finals {
                if oracle.read(seed, cell) != value {
                    changed.insert(split_voxel_address(cell, EXTENT).unwrap().chunk);
                }
                oracle.0.insert(cell, value);
            }
            // One patch per touched chunk, in chunk order.
            assert_eq!(
                result.iter().map(|(c, _)| *c).collect::<BTreeSet<_>>(),
                touched
            );
            assert!(result.windows(2).all(|w| w[0].0 < w[1].0));
            // Invariant 5: one revision per changing write, logging what changed.
            if changed.is_empty() {
                restoring_writes += 1;
                assert_eq!(store.revision(), before);
                assert!(result.iter().all(|(_, p)| p.changes.is_empty()));
            } else {
                assert_eq!(store.revision(), before + 1);
                assert_eq!(store.log.back().unwrap().0, before + 1);
                assert_eq!(
                    store
                        .log
                        .back()
                        .unwrap()
                        .1
                        .iter()
                        .copied()
                        .collect::<BTreeSet<_>>(),
                    changed
                );
            }
            for (cell, _) in &edits {
                for dx in -1..=1 {
                    let near = [cell[0] + dx, cell[1], cell[2] - dx];
                    assert_eq!(read(&store, seed, near), oracle.read(seed, near));
                }
            }
            check_invariants(&store, seed);
            patches.push(result);
        }
        assert!(restoring_writes > 0, "no write put the baseline back");
        assert!(store.deviation_count() > 0);

        // Undo: every kept patch's previous values, in reverse order.
        for result in patches.iter().rev() {
            let previous: Vec<_> = result
                .iter()
                .flat_map(|(chunk, patch)| {
                    patch.changes.iter().map(move |change| {
                        (
                            std::array::from_fn(|k| chunk[k] * 8 + i64::from(change.cell[k])),
                            change.previous,
                        )
                    })
                })
                .collect();
            let revision = store.revision();
            store
                .apply_edits(revision, usize::MAX, previous, baseline(seed))
                .unwrap();
            check_invariants(&store, seed);
        }
        assert_eq!(store.deviation_count(), 0);
        assert_eq!(store.content_count(), 0);
    }
}

#[test]
fn shared_content_is_stored_once() {
    // Control: two chunks set to the same cells hold one content.
    let mut store = SiteStore::new(EXTENT, 8).unwrap();
    let flat = |_: [i64; 3]| Some(vec![0u8; CELLS]);
    store
        .apply_edits(0, 4, [([0, 0, 0], 5u8), ([8, 0, 0], 5)], flat)
        .unwrap();
    assert_eq!(store.deviation_count(), 2);
    assert_eq!(store.content_count(), 1);
    assert_eq!(store.contents.values().next().unwrap().1, 2);
    store.apply_edits(1, 4, [([0, 0, 0], 0u8)], flat).unwrap();
    assert_eq!((store.deviation_count(), store.content_count()), (1, 1));
}

#[test]
fn refusals_leave_the_store_byte_identical() {
    let seed = 1315;
    let mut store = SiteStore::new(EXTENT, 16).unwrap();
    for write in 0..10 {
        let edits = drawn_write(seed, write, &Oracle::default());
        let revision = store.revision();
        store
            .apply_edits(revision, 64, edits, baseline(seed))
            .unwrap();
    }
    let before = store.clone();
    let before_bytes = bytes(&store);
    let before_log = store.log.clone();
    let revision = store.revision();
    let mut calls = 0;
    for trial in 0..40 {
        let edits = drawn_write(seed, 1000 + trial, &Oracle::default());
        let refused = match trial % 4 {
            0 => store.apply_edits(revision + 1, 64, edits, baseline(seed)),
            1 => store.apply_edits(revision, edits.len() - 1, edits, baseline(seed)),
            2 => store.apply_edits(revision, 64, edits, |chunk| {
                // Only an already-deviated chunk can avoid this.
                calls += 1;
                (chunk[0] == i64::MIN).then(Vec::new)
            }),
            _ => store.apply_edits(revision, 64, edits, |_| Some(vec![0u8; CELLS - 1])),
        };
        let error = refused.unwrap_err();
        match trial % 4 {
            0 => assert!(matches!(error, VoxelChunkError::StaleRevision { .. })),
            1 => assert!(matches!(error, VoxelChunkError::BatchTooLarge { .. })),
            2 => assert!(matches!(error, VoxelChunkError::MissingBaseline { .. })),
            _ => assert!(matches!(
                error,
                VoxelChunkError::BaselineLength { actual: 511, .. }
            )),
        }
        assert_eq!(store, before);
        assert_eq!(bytes(&store), before_bytes);
        assert_eq!(store.log, before_log);
    }
    assert!(calls > 0);
}

#[test]
fn the_baseline_is_asked_once_per_chunk_and_only_without_a_deviation() {
    let mut store = SiteStore::new(EXTENT, 4).unwrap();
    let mut asked = Vec::new();
    store
        .apply_edits(
            0,
            8,
            [([1, 1, 1], 3u8), ([2, 1, 1], 4), ([9, 0, 0], 1)],
            |chunk| {
                asked.push(chunk);
                Some(vec![0; CELLS])
            },
        )
        .unwrap();
    assert_eq!(asked, [[0, 0, 0], [1, 0, 0]]);
    asked.clear();
    store
        .apply_edits(1, 8, [([3, 1, 1], 3u8), ([-1, 0, 0], 2)], |chunk| {
            asked.push(chunk);
            Some(vec![0; CELLS])
        })
        .unwrap();
    assert_eq!(asked, [[-1, 0, 0]]);
}

#[test]
fn consumers_read_changes_at_their_own_cadence() {
    for seed in [1331, 1332] {
        let retain = 12;
        let mut store = SiteStore::new(EXTENT, retain).unwrap();
        let mut oracle = Oracle::default();
        // (last read, cadence)
        let mut consumers = [(0u64, 3i64), (0u64, 17)];
        let mut truth: Vec<BTreeSet<[i64; 3]>> = vec![BTreeSet::new()];
        let mut behind = 0;
        for write in 0..90 {
            let edits = drawn_write(seed, write, &oracle);
            for (cell, value) in &edits {
                oracle.0.insert(*cell, *value);
            }
            let revision = store.revision();
            store
                .apply_edits(revision, 64, edits, baseline(seed))
                .unwrap();
            if store.revision() > revision {
                truth.push(store.log.back().unwrap().1.iter().copied().collect());
            }
            for (last, cadence) in &mut consumers {
                if write % *cadence != *cadence - 1 {
                    continue;
                }
                let expected: BTreeSet<_> = truth[*last as usize + 1..]
                    .iter()
                    .flatten()
                    .copied()
                    .collect();
                match store.changes_since(*last) {
                    Ok(chunks) => assert_eq!(chunks, expected),
                    Err(VoxelChunkError::LogBehind { since, oldest }) => {
                        behind += 1;
                        assert_eq!(since, *last);
                        assert!(store.revision() - *last > retain as u64);
                        assert_eq!(oldest, store.revision() - retain as u64);
                        // The rebuild: deviations over the baseline.
                        let mut rebuilt: BTreeMap<[i64; 3], Vec<u8>> = BTreeMap::new();
                        for (chunk, cells) in store.deviations() {
                            rebuilt.insert(chunk, cells.to_vec());
                        }
                        for (cell, value) in &oracle.0 {
                            let address = split_voxel_address(*cell, EXTENT).unwrap();
                            let cells = rebuilt
                                .get(&address.chunk)
                                .cloned()
                                .unwrap_or_else(|| baseline_cells(seed, address.chunk));
                            let [x, y, z] = address.local.map(|v| v as usize);
                            assert_eq!(cells[(y * 8 + z) * 8 + x], *value);
                        }
                    },
                    Err(other) => panic!("{other}"),
                }
                *last = store.revision();
            }
        }
        assert!(behind > 0, "no consumer fell behind the log");
        let revision = store.revision();
        assert!(matches!(
            store.changes_since(revision + 1),
            Err(VoxelChunkError::LogAhead { .. })
        ));
        assert!(store.changes_since(revision).unwrap().is_empty());
        // Control: no retention answers only the current revision.
        store.set_retain(0);
        assert!(matches!(
            store.changes_since(revision - 1),
            Err(VoxelChunkError::LogBehind { .. })
        ));
    }
}

#[test]
fn a_save_round_trips_and_refuses_tampering() {
    let seed = 1312;
    let mut store = SiteStore::new(EXTENT, 32).unwrap();
    for write in 0..60 {
        let edits = drawn_write(seed, write, &Oracle::default());
        let revision = store.revision();
        store
            .apply_edits(revision, 64, edits, baseline(seed))
            .unwrap();
    }
    let saved = bytes(&store);
    let loaded: SiteStore<u8> = postcard::from_bytes(&saved).unwrap();
    assert_eq!(loaded, store);
    assert_eq!(loaded.retain(), 0);
    assert!(loaded.log.is_empty());
    let json: SiteStore<u8> =
        serde_json::from_str(&serde_json::to_string(&store).unwrap()).unwrap();
    assert_eq!(json, store);

    let wire = || -> SiteStoreWire<u8> { postcard::from_bytes(&saved).unwrap() };
    let load = |wire: &SiteStoreWire<u8>| {
        postcard::from_bytes::<SiteStore<u8>>(&postcard::to_allocvec(wire).unwrap())
    };
    let contents = wire().contents.len();
    for i in 0..24 {
        let mut tampered = wire();
        let which = (draw(seed, "tamper", &[i]) as usize) % contents;
        let cell = (draw(seed, "tamper-cell", &[i]) as usize) % CELLS;
        tampered.contents[which].1[cell] ^= 1 + (i as u8 % 63);
        assert!(load(&tampered).is_err(), "a changed byte loaded");
        assert!(matches!(
            SiteStore::from_wire(tampered),
            Err(VoxelChunkError::AddressMismatch { .. })
        ));
    }
    let mut dangling = wire();
    dangling.contents.remove(0);
    let removed = wire().contents[0].0;
    let holders = wire().deviations.iter().filter(|d| d.1 == removed).count();
    assert!(holders > 0);
    assert!(matches!(
        SiteStore::from_wire(dangling),
        Err(VoxelChunkError::DanglingAddress { .. })
    ));
    let mut unheld = wire();
    unheld.deviations.retain(|d| d.1 != removed);
    assert!(matches!(
        SiteStore::from_wire(unheld),
        Err(VoxelChunkError::UnheldContent { address }) if address == removed
    ));
    let mut short = wire();
    short.contents[0].1.pop();
    assert!(matches!(
        SiteStore::from_wire(short),
        Err(VoxelChunkError::CellCountMismatch { .. })
    ));
}

#[test]
fn brick_addresses_are_fixed_and_cells_order_as_ground_does() {
    let cells: Vec<u8> = (0..CELLS).map(|i| (i * 7 % 64) as u8).collect();
    let address = brick_address(EXTENT, &cells);
    assert_eq!(
        hex(&address),
        // Recorded 2026-12-09; equal to a by-hand SHA-256 of the domain, the
        // extent and postcard's varint length 512 then the bytes.
        "58f60377df2a898c402e77bfad6de867bb9051d5c9735435e9b975e565a1dfe1",
        "the brick address of the fixed brick changed"
    );
    // Control: the extent is part of the address.
    assert_ne!(
        brick_address([8, 8, 4], &cells[..256]),
        brick_address([8, 4, 8], &cells[..256])
    );

    // A u8 store orders cells as Isometer's `Ground`: (y * 8 + z) * 8 + x.
    let seed = 1312;
    let mut store = SiteStore::new(EXTENT, 0).unwrap();
    let edits: Vec<_> = (0..64)
        .map(|i| {
            let cell = [0, 1, 2].map(|k| span(seed, "order", &[i, k], 16, 23));
            (cell, span(seed, "order-value", &[i], 1, 63) as u8)
        })
        .collect();
    store
        .apply_edits(0, 64, edits.clone(), |_| Some(vec![0; CELLS]))
        .unwrap();
    let mut last = BTreeMap::new();
    for (cell, value) in edits {
        last.insert(cell, value);
    }
    let cells = store.deviation([2, 2, 2]).unwrap();
    for ([x, y, z], value) in last {
        let [x, y, z] = [x - 16, y - 16, z - 16].map(|v| v as usize);
        assert_eq!(cells[(y * 8 + z) * 8 + x], value);
    }
}

#[test]
fn occupancy_edits_follow_solid_transitions_in_store_cells() {
    for seed in [1316, 1317] {
        let mut store = SiteStore::new(EXTENT, 0).unwrap();
        let mut oracle = Oracle::default();
        for write in 0..40 {
            let edits = drawn_write(seed, write, &oracle);
            let mut expected = BTreeMap::new();
            for (cell, value) in &edits {
                let first = *expected
                    .entry(*cell)
                    .or_insert((oracle.read(seed, *cell) != 0, false));
                expected.insert(*cell, (first.0, *value != 0));
                oracle.0.insert(*cell, *value);
            }
            let expected: BTreeSet<_> = expected
                .into_iter()
                .filter(|(_, (was, is))| was != is)
                .map(|(cell, (_, is))| (cell.map(|v| v as i32), is))
                .collect();
            let revision = store.revision();
            let patches = store
                .apply_edits(revision, 64, edits, baseline(seed))
                .unwrap();
            let got: BTreeSet<_> = store
                .occupancy_edits(&patches, |value| *value != 0)
                .unwrap()
                .into_iter()
                .map(|edit| (edit.cell, edit.filled))
                .collect();
            assert_eq!(got, expected);
        }
    }
    // Past i32: refused.
    let mut store = SiteStore::new(EXTENT, 0).unwrap();
    let far = i64::from(i32::MAX) + 3;
    let patches = store
        .apply_edits(0, 1, [([far, 0, 0], 9u8)], |_| Some(vec![0; CELLS]))
        .unwrap();
    assert_eq!(
        store.occupancy_edits(&patches, |value| *value != 0),
        Err(VoxelChunkError::StoreCellTooLarge { cell: [far, 0, 0] })
    );
}
