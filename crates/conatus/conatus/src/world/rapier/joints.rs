use rapier3d::prelude::{GenericJointBuilder, JointAxesMask, JointAxis};

use super::*;
use crate::{JointDesc, JointId, JointKind, ShapeId};

impl RapierBodyBackend {
    pub(in crate::world) fn insert_joint(
        &mut self,
        id: JointId,
        joint: &JointDesc,
    ) -> Result<(), BodyError> {
        let a = self.body_handle(joint.a)?;
        let b = self.body_handle(joint.b)?;
        let axes = match joint.kind {
            JointKind::Fixed => JointAxesMask::LOCKED_FIXED_AXES,
            JointKind::Hinge { .. } => JointAxesMask::LOCKED_REVOLUTE_AXES,
            JointKind::Ball => JointAxesMask::LOCKED_SPHERICAL_AXES,
        };
        let mut builder = GenericJointBuilder::new(axes)
            .local_frame1(pose(joint.frame_a))
            .local_frame2(pose(joint.frame_b))
            .contacts_enabled(joint.contacts);
        if let JointKind::Hinge {
            limits: Some(limits),
        } = joint.kind
        {
            builder = builder.limits(JointAxis::AngX, limits);
        }
        let handle = self.physics.insert_impulse_joint(a, b, builder.build());
        self.joints.insert(id, handle);
        Ok(())
    }

    pub(in crate::world) fn remove_joint(&mut self, id: JointId) {
        if let Some(handle) = self.joints.remove(&id) {
            self.physics.remove_impulse_joint(handle);
        }
    }

    pub(in crate::world) fn insert_shape(&mut self, shape: &ColliderShape) -> ShapeId {
        let id = ShapeId::from_raw(self.next_shape);
        self.next_shape += 1;
        self.shapes.insert(id, owned_shape(shape));
        id
    }

    pub(in crate::world) fn remove_shape(&mut self, id: ShapeId) -> Result<(), BodyError> {
        self.shapes
            .remove(&id)
            .map(|_| ())
            .ok_or(BodyError::UnknownShape(id))
    }

    pub(in crate::world) fn ensure_shape(&self, id: ShapeId) -> Result<(), BodyError> {
        self.shapes
            .contains_key(&id)
            .then_some(())
            .ok_or(BodyError::UnknownShape(id))
    }

    pub(in crate::world) fn shape_count(&self) -> usize {
        self.shapes.len()
    }

    pub(in crate::world) fn resolve_shape(
        &self,
        shape: &ColliderShape,
    ) -> Result<SharedShape, BodyError> {
        match shape {
            ColliderShape::Shared { shape } => self
                .shapes
                .get(shape)
                .cloned()
                .ok_or(BodyError::UnknownShape(*shape)),
            other => Ok(owned_shape(other)),
        }
    }
}

#[cfg(test)]
impl RapierBodyBackend {
    pub(in crate::world) fn mass_of(&self, id: BodyId) -> (f32, [f32; 3], [[f32; 3]; 3]) {
        let body = &self.physics.bodies[self.bodies[&id].body];
        let props = body.mass_properties().local_mprops;
        let inertia = props.reconstruct_inertia_matrix();
        (
            props.mass(),
            array(props.local_com),
            [0, 1, 2].map(|row| [0, 1, 2].map(|column| inertia.col(column)[row])),
        )
    }

    pub(in crate::world) fn shares_shape(&self, collider: ColliderId, shape: ShapeId) -> bool {
        let handle = self.bodies[&collider.body()].colliders[collider.part() as usize];
        let held = self.physics.colliders[handle].shared_shape();
        std::sync::Arc::ptr_eq(&held.0, &self.shapes[&shape].0)
    }
}
