// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! Joints between two bodies (Seiche's hunk seams plan, S2): impulse joints,
//! so pieces may form loops. A joint holds by connectivity alone; conatus
//! breaks none under load. It goes when removed or when either body is
//! despawned, and the world reports the latter.

use serde::{Deserialize, Serialize};

use crate::{BodyId, Transform};

/// Stable, generational identity for one joint, packed as [`BodyId`] is.
/// Removal of the joint or of a body it joins invalidates it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct JointId(u64);

impl JointId {
    pub(crate) const fn from_parts(slot: u32, generation: u32) -> Self {
        Self(((generation as u64) << 32) | slot as u64)
    }

    pub const fn from_raw(raw: u64) -> Self {
        Self(raw)
    }

    pub const fn raw(self) -> u64 {
        self.0
    }

    pub const fn slot(self) -> u32 {
        self.0 as u32
    }

    pub const fn generation(self) -> u32 {
        (self.0 >> 32) as u32
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JointDesc {
    pub a: BodyId,
    pub b: BodyId,
    /// The joint's frame in each body's local space; they coincide in the
    /// world when the joint holds.
    pub frame_a: Transform,
    pub frame_b: Transform,
    pub kind: JointKind,
    /// Whether `a` and `b` collide with each other; [`JointDesc::new`] sets
    /// it false.
    pub contacts: bool,
}

impl JointDesc {
    pub const fn new(
        a: BodyId,
        b: BodyId,
        frame_a: Transform,
        frame_b: Transform,
        kind: JointKind,
    ) -> Self {
        Self {
            a,
            b,
            frame_a,
            frame_b,
            kind,
            contacts: false,
        }
    }

    pub const fn with_contacts(mut self, contacts: bool) -> Self {
        self.contacts = contacts;
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum JointKind {
    Fixed,
    /// About the frames' shared x axis; limits in radians, min <= max, each
    /// within [-π, π].
    Hinge {
        limits: Option<[f32; 2]>,
    },
    /// About the frames' shared origin.
    Ball,
}
