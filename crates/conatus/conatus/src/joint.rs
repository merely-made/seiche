use serde::{Deserialize, Serialize};

use crate::{BodyId, Transform};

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
    pub frame_a: Transform,
    pub frame_b: Transform,
    pub kind: JointKind,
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
    Hinge {
        limits: Option<[f32; 2]>,
    },
    Ball,
}
