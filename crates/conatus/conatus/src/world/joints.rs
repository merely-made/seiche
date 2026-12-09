// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The joint table and the shape table's world half (Seiche's hunk seams
//! plan, S2 and S3).

use super::*;

struct JointSlot {
    generation: u32,
    joint: Option<JointDesc>,
}

/// Joints by generational slot, beside the backend's handles.
#[derive(Default)]
pub(super) struct JointTable {
    slots: Vec<JointSlot>,
    free: Vec<u32>,
    pending_removed: Vec<JointId>,
}

impl JointTable {
    fn get(&self, id: JointId) -> Option<&JointDesc> {
        let slot = self.slots.get(id.slot() as usize)?;
        (slot.generation == id.generation())
            .then_some(slot.joint.as_ref())
            .flatten()
    }

    fn reserve(&mut self) -> JointId {
        if let Some(slot) = self.free.pop() {
            JointId::from_parts(slot, self.slots[slot as usize].generation)
        } else {
            let slot = self.slots.len() as u32;
            self.slots.push(JointSlot {
                generation: 1,
                joint: None,
            });
            JointId::from_parts(slot, 1)
        }
    }

    fn release(&mut self, id: JointId) -> Option<JointDesc> {
        let slot = self.slots.get_mut(id.slot() as usize)?;
        if slot.generation != id.generation() {
            return None;
        }
        let joint = slot.joint.take()?;
        slot.generation = slot.generation.wrapping_add(1).max(1);
        self.free.push(id.slot());
        Some(joint)
    }

    fn iter(&self) -> impl Iterator<Item = (JointId, &JointDesc)> {
        self.slots.iter().enumerate().filter_map(|(slot, entry)| {
            entry
                .joint
                .as_ref()
                .map(|joint| (JointId::from_parts(slot as u32, entry.generation), joint))
        })
    }
}

impl BodyWorld {
    /// Join two bodies. Inserting wakes both.
    ///
    /// # Errors
    ///
    /// Refuses, changing nothing: one body joined to itself, a non-finite
    /// frame, a zero quaternion, or hinge limits non-finite, reversed or
    /// outside [-π, π] (`InvalidJoint`); an unknown or stale body
    /// (`UnknownBody`).
    pub fn spawn_joint(&mut self, joint: JointDesc) -> Result<JointId, BodyError> {
        validate_joint(&joint).map_err(BodyError::InvalidJoint)?;
        self.ensure_body(joint.a)?;
        self.ensure_body(joint.b)?;
        let id = self.joints.reserve();
        self.backend.insert_joint(id, &joint)?;
        self.joints.slots[id.slot() as usize].joint = Some(joint);
        self.bump_revision();
        Ok(id)
    }

    /// Remove a joint, answering what it was. Wakes both bodies.
    ///
    /// # Errors
    ///
    /// Refuses an unknown or stale joint (`UnknownJoint`).
    pub fn remove_joint(&mut self, id: JointId) -> Result<JointDesc, BodyError> {
        self.joints.get(id).ok_or(BodyError::UnknownJoint(id))?;
        self.backend.remove_joint(id);
        let joint = self.joints.release(id).ok_or(BodyError::UnknownJoint(id))?;
        self.bump_revision();
        Ok(joint)
    }

    pub fn joint(&self, id: JointId) -> Option<&JointDesc> {
        self.joints.get(id)
    }

    /// Every joint, in id order.
    pub fn joints(&self) -> impl Iterator<Item = (JointId, &JointDesc)> {
        let mut joints: Vec<_> = self.joints.iter().collect();
        joints.sort_unstable_by_key(|(id, _)| *id);
        joints.into_iter()
    }

    /// The joints naming `body`, in id order.
    pub fn joints_of(&self, body: BodyId) -> impl Iterator<Item = (JointId, &JointDesc)> {
        self.joints()
            .filter(move |(_, joint)| joint.a == body || joint.b == body)
    }

    /// Drain joints that went with a despawned body since the last step or
    /// drain, in id order.
    pub fn drain_removed_joints(&mut self) -> Vec<JointId> {
        let mut removed = std::mem::take(&mut self.joints.pending_removed);
        removed.sort_unstable();
        removed
    }

    /// Take a despawning body's joints out of the table and the backend,
    /// queueing their ids.
    pub(super) fn drop_joints_of(&mut self, body: BodyId) {
        let ids: Vec<_> = self.joints_of(body).map(|(id, _)| id).collect();
        for id in ids {
            self.backend.remove_joint(id);
            self.joints.release(id);
            self.joints.pending_removed.push(id);
        }
    }

    /// Insert a shape once for many colliders to name as
    /// [`ColliderShape::Shared`].
    ///
    /// # Errors
    ///
    /// Refuses a shape that fails a collider's shape validation, and
    /// `Shared` itself (`InvalidBody`).
    pub fn insert_shape(&mut self, shape: ColliderShape) -> Result<ShapeId, BodyError> {
        if matches!(shape, ColliderShape::Shared { .. }) {
            return Err(BodyError::InvalidBody("a shared shape cannot name another"));
        }
        validate_shape(&shape).map_err(BodyError::InvalidBody)?;
        Ok(self.backend.insert_shape(&shape))
    }

    /// Drop a shape from the table. Colliders built from it keep it; a later
    /// spawn naming it is refused.
    ///
    /// # Errors
    ///
    /// Refuses an id the table does not hold (`UnknownShape`).
    pub fn remove_shape(&mut self, shape: ShapeId) -> Result<(), BodyError> {
        self.backend.remove_shape(shape)
    }

    pub fn shape_count(&self) -> usize {
        self.backend.shape_count()
    }
}
