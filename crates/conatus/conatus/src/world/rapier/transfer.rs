use super::*;
use rapier3d::prelude::RigidBody;

fn apply(body: &mut RigidBody, change: Transform) {
    let delta = pose(change);
    let next = delta * *body.next_position();
    body.set_position(delta * *body.position(), false);
    if body.is_kinematic() {
        body.set_next_kinematic_position(next)
    }
    body.set_linvel(delta.rotation * body.linvel(), false);
    body.set_angvel(delta.rotation * body.angvel(), false);
    let force = body.user_force();
    let torque = body.user_torque();
    body.reset_forces(false);
    body.reset_torques(false);
    body.add_force(delta.rotation * force, false);
    body.add_torque(delta.rotation * torque, false);
}

impl RapierBodyBackend {
    pub(in crate::world) fn enclosed(&self, body: BodyId, a: [f32; 3], b: [f32; 3]) -> bool {
        let entry = &self.bodies[&body];
        !entry.colliders.is_empty()
            && entry.colliders.iter().all(|id| {
                let bounds = self.physics.colliders[*id].compute_aabb();
                (0..3).all(|i| bounds.mins[i] >= a[i].min(b[i]) && bounds.maxs[i] <= a[i].max(b[i]))
            })
    }

    pub(in crate::world) fn body_ids(&self) -> impl Iterator<Item = BodyId> + '_ {
        self.bodies.keys().copied()
    }
    pub(in crate::world) fn sleep(&mut self, id: BodyId) {
        self.physics.bodies[self.bodies[&id].body].sleep()
    }
    pub(in crate::world) fn matches_gravity(&self, dest: &Self, change: Transform) -> bool {
        let required = pose(change).rotation * self.physics.gravity;
        (required - dest.physics.gravity).length() <= f32::EPSILON * required.length().max(1.) * 8.
    }
    pub(in crate::world) fn change_frame(&mut self, change: Transform) {
        self.physics.gravity = pose(change).rotation * self.physics.gravity;
        for entry in self.bodies.values() {
            apply(&mut self.physics.bodies[entry.body], change);
        }
    }
    pub(in crate::world) fn copy_to(
        &self,
        id: BodyId,
        dest: &mut Self,
        new: BodyId,
        change: Transform,
    ) {
        let entry = &self.bodies[&id];
        let mut rigid = self.physics.bodies[entry.body].clone();
        rigid.user_data = u128::from(new.raw());
        apply(&mut rigid, change);
        let body = dest.physics.insert_body(rigid);
        let colliders = entry
            .colliders
            .iter()
            .enumerate()
            .map(|(part, handle)| {
                let mut collider = self.physics.colliders[*handle].clone();
                collider.user_data = collider_user_data(ColliderId::new(new, part as u32));
                dest.physics.insert_collider(collider, Some(body))
            })
            .collect();
        dest.physics.bodies[body].recompute_mass_properties_from_colliders(&dest.physics.colliders);
        dest.bodies.insert(new, RapierBody { body, colliders });
    }
}
