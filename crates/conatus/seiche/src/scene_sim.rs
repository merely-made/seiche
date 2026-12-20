use crate::NodeKey;
use euclid::default::Point2D;
use rapier2d::prelude::*;

use crate::{
    DEFAULT_ANGULAR_DAMPING, NODE_BODY_DENSITY, SCENE_BODY_CAP, SceneBodyId, SceneBodyType,
    SceneBodyView, SceneJoint, SceneSpec, Simulation, scene_groups,
};

const SCENE_DAMPING: f32 = 0.3;

const PERPETUAL_SCENE_DAMPING: f32 = 0.01;

impl Simulation {
    pub fn add_scene_body(
        &mut self,
        collider: crate::NodeCollider,
        position: Point2D<f32>,
        velocity: (f32, f32),
    ) -> SceneBodyId {
        let body = RigidBodyBuilder::dynamic()
            .translation(Vector::new(position.x, position.y))
            .linvel(Vector::new(velocity.0, velocity.1))
            .linear_damping(SCENE_DAMPING)
            .angular_damping(DEFAULT_ANGULAR_DAMPING)
            .build();
        let handle = self.bodies.insert(body);
        let shape = crate::node_body::shared_shape(&collider);
        let c = ColliderBuilder::new(shape)
            .density(NODE_BODY_DENSITY)
            .restitution(0.6)
            .friction(0.0)
            .collision_groups(scene_groups())
            .build();
        self.colliders
            .insert_with_parent(c, handle, &mut self.bodies);
        let id = SceneBodyId(self.next_scene_id);
        self.next_scene_id += 1;
        self.scene_bodies.insert(id, (handle, collider));
        id
    }

    pub fn remove_scene_body(&mut self, id: SceneBodyId) {
        if let Some((handle, _)) = self.scene_bodies.remove(&id) {
            self.scene_sprites.remove(&id);
            self.sift.sieves.remove(&id);
            self.bodies.remove(
                handle,
                &mut self.islands,
                &mut self.colliders,
                &mut self.impulse_joints,
                &mut self.multibody_joints,
                &mut self.soft_bodies,
                true,
            );
        }
    }

    pub fn clear_scene(&mut self) {
        let handles: Vec<RigidBodyHandle> = self.scene_bodies.values().map(|(h, _)| *h).collect();
        for handle in handles {
            self.bodies.remove(
                handle,
                &mut self.islands,
                &mut self.colliders,
                &mut self.impulse_joints,
                &mut self.multibody_joints,
                &mut self.soft_bodies,
                true,
            );
        }
        self.scene_bodies.clear();
        self.scene_sprites.clear();
        self.sift.sieves.clear();
        self.scene_perpetual = false;
        self.scene_field = None;
        self.emitters.clear();
    }

    pub fn scene_bodies(&self) -> impl Iterator<Item = SceneBodyView> + '_ {
        self.scene_bodies
            .iter()
            .filter_map(|(&id, (handle, collider))| {
                self.bodies.get(*handle).map(|b| {
                    let t = b.translation();
                    SceneBodyView {
                        id,
                        position: Point2D::new(t.x, t.y),
                        rotation: b.rotation().angle(),
                        collider: collider.clone(),
                        sprite: self.scene_sprites.get(&id).cloned(),
                    }
                })
            })
    }

    pub fn scene_body_count(&self) -> usize {
        self.scene_bodies.len()
    }

    pub fn scene_perpetual(&self) -> bool {
        self.scene_perpetual
    }

    pub fn set_gravity(&mut self, gravity: (f32, f32)) {
        self.gravity = Vector::new(gravity.0, gravity.1);
    }

    pub fn load_scene(&mut self, spec: &SceneSpec) {
        self.clear_scene();
        self.set_gravity(spec.gravity);
        let damping = if spec.perpetual {
            PERPETUAL_SCENE_DAMPING
        } else {
            SCENE_DAMPING
        };
        let mut handles: Vec<RigidBodyHandle> =
            Vec::with_capacity(spec.bodies.len().min(SCENE_BODY_CAP));
        for b in spec.bodies.iter().take(SCENE_BODY_CAP) {
            let builder = match b.body_type {
                SceneBodyType::Fixed => RigidBodyBuilder::fixed(),
                SceneBodyType::Dynamic => RigidBodyBuilder::dynamic(),
            };
            let body = builder
                .translation(Vector::new(b.position.0, b.position.1))
                .rotation(b.rotation)
                .linvel(Vector::new(b.velocity.0, b.velocity.1))
                .linear_damping(damping)
                .angular_damping(DEFAULT_ANGULAR_DAMPING)
                .gravity_scale(b.gravity_scale)
                .build();
            let handle = self.bodies.insert(body);
            let shape = crate::node_body::shared_shape(&b.collider);
            let c = ColliderBuilder::new(shape)
                .density(NODE_BODY_DENSITY)
                .restitution(b.restitution)
                .friction(0.3)
                .collision_groups(scene_groups())
                .build();
            self.colliders
                .insert_with_parent(c, handle, &mut self.bodies);
            let id = SceneBodyId(self.next_scene_id);
            self.next_scene_id += 1;
            self.scene_bodies.insert(id, (handle, b.collider.clone()));
            if let Some(sprite) = &b.sprite {
                self.scene_sprites.insert(id, sprite.clone());
            }
            handles.push(handle);
        }
        for j in &spec.joints {
            let (Some(&a), Some(&b)) = (handles.get(j.body_a), handles.get(j.body_b)) else {
                continue;
            };
            self.insert_scene_joint(a, b, &j.joint);
        }
        self.set_nodes_tangible(spec.default_tangible);
        self.scene_perpetual = spec.perpetual;
    }

    fn insert_scene_joint(&mut self, a: RigidBodyHandle, b: RigidBodyHandle, joint: &SceneJoint) {
        let v = |p: (f32, f32)| Vector::new(p.0, p.1);
        match *joint {
            SceneJoint::Fixed { anchor_a, anchor_b } => {
                let jt = FixedJointBuilder::new()
                    .local_anchor1(v(anchor_a))
                    .local_anchor2(v(anchor_b))
                    .build();
                self.impulse_joints.insert(a, b, jt, true);
            },
            SceneJoint::Revolute {
                anchor_a,
                anchor_b,
                motor,
            } => {
                let mut builder = RevoluteJointBuilder::new()
                    .local_anchor1(v(anchor_a))
                    .local_anchor2(v(anchor_b));
                if let Some(m) = motor {
                    builder = builder.motor_velocity(m.target_vel, m.factor);
                }
                self.impulse_joints.insert(a, b, builder.build(), true);
            },
            SceneJoint::Rope {
                anchor_a,
                anchor_b,
                length,
            } => {
                let jt = RopeJointBuilder::new(length)
                    .local_anchor1(v(anchor_a))
                    .local_anchor2(v(anchor_b))
                    .build();
                self.impulse_joints.insert(a, b, jt, true);
            },
            SceneJoint::Spring {
                anchor_a,
                anchor_b,
                rest_length,
                stiffness,
                damping,
            } => {
                let jt = SpringJointBuilder::new(rest_length, stiffness, damping)
                    .local_anchor1(v(anchor_a))
                    .local_anchor2(v(anchor_b))
                    .build();
                self.impulse_joints.insert(a, b, jt, true);
            },
        }
    }

    pub fn set_node_tangibility(&mut self, node: NodeKey, tangible: bool) {
        self.remask_node(node, tangible);
    }

    pub fn set_nodes_tangible(&mut self, tangible: bool) {
        self.nodes_tangible = tangible;
        let nodes: Vec<NodeKey> = self.bodies_by_node.keys().copied().collect();
        for node in nodes {
            self.remask_node(node, tangible);
        }
    }
}
