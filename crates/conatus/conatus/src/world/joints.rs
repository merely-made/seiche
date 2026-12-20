use super::*;

struct JointSlot {
    generation: u32,
    joint: Option<JointDesc>,
}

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

    pub fn joints(&self) -> impl Iterator<Item = (JointId, &JointDesc)> {
        let mut joints: Vec<_> = self.joints.iter().collect();
        joints.sort_unstable_by_key(|(id, _)| *id);
        joints.into_iter()
    }

    pub fn joints_of(&self, body: BodyId) -> impl Iterator<Item = (JointId, &JointDesc)> {
        self.joints()
            .filter(move |(_, joint)| joint.a == body || joint.b == body)
    }

    pub fn drain_removed_joints(&mut self) -> Vec<JointId> {
        let mut removed = std::mem::take(&mut self.joints.pending_removed);
        removed.sort_unstable();
        removed
    }

    pub(super) fn drop_joints_of(&mut self, body: BodyId) {
        let ids: Vec<_> = self.joints_of(body).map(|(id, _)| id).collect();
        for id in ids {
            self.backend.remove_joint(id);
            self.joints.release(id);
            self.joints.pending_removed.push(id);
        }
    }

    pub fn insert_shape(&mut self, shape: ColliderShape) -> Result<ShapeId, BodyError> {
        if matches!(shape, ColliderShape::Shared { .. }) {
            return Err(BodyError::InvalidBody("a shared shape cannot name another"));
        }
        validate_shape(&shape).map_err(BodyError::InvalidBody)?;
        Ok(self.backend.insert_shape(&shape))
    }

    pub fn remove_shape(&mut self, shape: ShapeId) -> Result<(), BodyError> {
        self.backend.remove_shape(shape)
    }

    pub fn shape_count(&self) -> usize {
        self.backend.shape_count()
    }
}
