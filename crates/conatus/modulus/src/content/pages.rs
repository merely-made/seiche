// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The pointer pool's buddy allocator: the pool is cut into cubes of the page
//! edge, a cube splits into eight of half the edge, the lowest free cube in
//! Morton order is taken first, and eight free buddies merge.
//!
//! A cube is named by the Morton code of its origin in pointer cells, so the
//! eight children of a cube of edge `e` at code `c` are `c + k * (e / 2)³`
//! and cubes of every size share one order. Top-level pages never touched
//! are not listed: every top-level page at or past `fresh` is free.

use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Pages {
    page_edge: u32,
    /// Top-level pages in the pool.
    pages: u128,
    /// Top-level pages, in Morton order, never yet taken.
    fresh: u128,
    /// Free cubes by edge, as origin Morton codes.
    free: BTreeMap<u32, BTreeSet<u128>>,
}

impl Pages {
    /// A pool `pool_edge` cells a side; both edges are powers of two and
    /// `pool_edge >= page_edge`, checked by the caller.
    pub(crate) fn new(page_edge: u32, pool_edge: u32) -> Self {
        let per_axis = u128::from(pool_edge / page_edge);
        Self {
            page_edge,
            pages: per_axis * per_axis * per_axis,
            fresh: 0,
            free: BTreeMap::new(),
        }
    }

    /// The smallest power-of-two edge covering a grid's largest axis.
    pub(crate) fn edge_for(grid: [u32; 3]) -> u32 {
        grid.into_iter()
            .max()
            .unwrap_or(1)
            .max(1)
            .next_power_of_two()
    }

    /// Take the lowest free cube of `edge` cells a side, splitting the lowest
    /// larger one when none is free; `None` when nothing fits.
    pub(crate) fn take(&mut self, edge: u32) -> Option<[u32; 3]> {
        if edge > self.page_edge {
            return None;
        }
        let mut size = edge;
        let code = loop {
            if let Some(code) = self.lowest(size) {
                break code;
            }
            if size == self.page_edge {
                return None;
            }
            size *= 2;
        };
        self.remove(size, code);
        // Split down: keep the first child, free the other seven.
        while size > edge {
            size /= 2;
            let child = volume(size);
            let set = self.free.entry(size).or_default();
            for k in 1..8 {
                set.insert(code + k * child);
            }
        }
        Some(decode(code))
    }

    /// Return a cube taken with [`Self::take`], merging free buddies.
    pub(crate) fn give(&mut self, origin: [u32; 3], edge: u32) {
        let mut code = encode(origin);
        let mut size = edge;
        while size < self.page_edge {
            let parent = size * 2;
            let base = code & !(volume(parent) - 1);
            let child = volume(size);
            let set = self.free.entry(size).or_default();
            let buddies = (0..8)
                .map(|k| base + k * child)
                .filter(|c| *c != code)
                .all(|c| set.contains(&c));
            if !buddies {
                break;
            }
            for k in 0..8 {
                set.remove(&(base + k * child));
            }
            code = base;
            size = parent;
        }
        self.free.entry(size).or_default().insert(code);
        self.free.retain(|_, set| !set.is_empty());
    }

    /// Whether every cube is whole: nothing taken and nothing split.
    #[cfg(test)]
    pub(crate) fn whole(&self) -> bool {
        self.free.keys().all(|edge| *edge == self.page_edge)
            && self
                .free
                .get(&self.page_edge)
                .map_or(0, |set| set.len() as u128)
                == self.fresh
    }

    fn lowest(&self, edge: u32) -> Option<u128> {
        let listed = self.free.get(&edge).and_then(|set| set.first().copied());
        if edge != self.page_edge {
            return listed;
        }
        let fresh = (self.fresh < self.pages).then(|| self.fresh * volume(self.page_edge));
        match (listed, fresh) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }

    fn remove(&mut self, edge: u32, code: u128) {
        if edge == self.page_edge && code == self.fresh * volume(self.page_edge) {
            self.fresh += 1;
            return;
        }
        if let Some(set) = self.free.get_mut(&edge) {
            set.remove(&code);
            if set.is_empty() {
                self.free.remove(&edge);
            }
        }
    }
}

/// Cells in a cube of `edge`, which is also the Morton stride between
/// neighbouring cubes of that edge.
fn volume(edge: u32) -> u128 {
    u128::from(edge).pow(3)
}

/// Interleave x, y and z bits, x lowest.
pub(crate) fn encode(origin: [u32; 3]) -> u128 {
    let mut code = 0u128;
    for bit in 0..32 {
        for (axis, value) in origin.iter().enumerate() {
            code |= u128::from((value >> bit) & 1) << (3 * bit + axis);
        }
    }
    code
}

pub(crate) fn decode(code: u128) -> [u32; 3] {
    let mut origin = [0u32; 3];
    for bit in 0..32 {
        for (axis, value) in origin.iter_mut().enumerate() {
            *value |= (((code >> (3 * bit + axis)) & 1) as u32) << bit;
        }
    }
    origin
}
