use std::collections::HashSet;

use crate::NodeKey;
use euclid::default::Point2D;
use rapier2d::prelude::*;

use crate::{DEFAULT_ANGULAR_DAMPING, EdgeTopology, NODE_BODY_RADIUS, Simulation};

impl Simulation {
    pub fn sync_nodes_retiring(
        &mut self,
        nodes: impl IntoIterator<Item = (NodeKey, Point2D<f32>)>,
        retired: impl IntoIterator<Item = NodeKey>,
    ) {
        for key in retired {
            self.remove_node_body(key);
            self.node_materials.remove(&key);
            self.sift.node_kinds.remove(&key);
        }
        self.sync_nodes(nodes);
    }

    fn remove_node_body(&mut self, key: NodeKey) {
        if let Some(handle) = self.bodies_by_node.remove(&key) {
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
    pub fn sync_edges(&mut self, edges: impl IntoIterator<Item = (NodeKey, NodeKey)>) {
        self.sync_edge_topology(edges.into_iter().collect());
    }

    pub fn sync_edge_topology(&mut self, topology: EdgeTopology) {
        self.edges = topology;
    }

    pub fn edge_topology(&self) -> &EdgeTopology {
        &self.edges
    }

    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    pub fn body_count(&self) -> usize {
        self.bodies_by_node.len()
    }

    pub fn body_for(&self, node: NodeKey) -> Option<RigidBodyHandle> {
        self.bodies_by_node.get(&node).copied()
    }

    pub fn position_of(&self, node: NodeKey) -> Option<Point2D<f32>> {
        let handle = *self.bodies_by_node.get(&node)?;
        let t = self.bodies.get(handle)?.translation();
        Some(Point2D::new(t.x, t.y))
    }

    pub fn seed_positions(&mut self, positions: impl IntoIterator<Item = (NodeKey, Point2D<f32>)>) {
        for (node, pos) in positions {
            let Some(&handle) = self.bodies_by_node.get(&node) else {
                continue;
            };
            if let Some(body) = self.bodies.get_mut(handle) {
                body.set_translation(Vector::new(pos.x, pos.y), true);
                body.set_linvel(Vector::ZERO, true);
            }
        }
    }

    pub fn positions(&self) -> impl Iterator<Item = (NodeKey, Point2D<f32>)> + '_ {
        self.bodies_by_node.iter().filter_map(|(&node, &handle)| {
            self.bodies
                .get(handle)
                .map(|b| (node, Point2D::new(b.translation().x, b.translation().y)))
        })
    }

    pub fn sync_nodes(&mut self, nodes: impl IntoIterator<Item = (NodeKey, Point2D<f32>)>) {
        let mut seen = HashSet::with_capacity(self.bodies_by_node.len());
        for (key, position) in nodes {
            seen.insert(key);
            if self.bodies_by_node.contains_key(&key) {
                continue;
            }
            let material = self.node_materials.get(&key).copied().unwrap_or_default();
            let body = RigidBodyBuilder::dynamic()
                .translation(Vector::new(position.x, position.y))
                .linear_damping(self.linear_damping)
                .angular_damping(DEFAULT_ANGULAR_DAMPING)
                .gravity_scale(material.gravity_scale)
                .build();
            let handle = self.bodies.insert(body);
            let kinds = self.sift.node_kinds.get(&key).copied().unwrap_or_default();
            let collider = ColliderBuilder::ball(NODE_BODY_RADIUS)
                .density(material.density)
                .restitution(material.restitution)
                .friction(material.friction)
                .collision_groups(crate::sift::node_mask(kinds, self.nodes_tangible))
                .build();
            self.colliders
                .insert_with_parent(collider, handle, &mut self.bodies);
            self.bodies_by_node.insert(key, handle);
        }

        let stale: Vec<NodeKey> = self
            .bodies_by_node
            .keys()
            .copied()
            .filter(|key| !seen.contains(key))
            .collect();
        for key in stale {
            self.remove_node_body(key);
        }
    }
}

#[cfg(all(test, feature = "engine"))]
mod tests {
    use super::*;
    use crate::NodeExclusion;

    #[test]
    fn retiring_a_body_forgets_its_settings_and_preserves_other_bodies() {
        let (a, b) = (NodeKey::new(0), NodeKey::new(1));
        let nodes = [(a, Point2D::new(10., 20.)), (b, Point2D::new(30., 40.))];
        let mut sim = Simulation::new();
        sim.sync_nodes(nodes);
        let ah = sim.bodies_by_node[&a];
        let bh = sim.bodies_by_node[&b];
        for key in [a, b] {
            sim.pin(key, Point2D::new(90., 80.));
            sim.set_node_kinds(key, crate::Kinds(7));
        }
        let material = crate::NodeMaterial {
            restitution: 0.6,
            ..Default::default()
        };
        sim.set_node_materials([(a, material), (b, material)]);
        sim.sync_nodes_retiring(nodes, []);
        assert_eq!(
            sim.bodies_by_node[&a], ah,
            "ordinary sync keeps body identity"
        );
        sim.sync_nodes_retiring(nodes, [a]);
        assert_ne!(
            sim.bodies_by_node[&a], ah,
            "replacement has a new Rapier generation"
        );
        assert_eq!(sim.bodies_by_node[&b], bh);
        assert!(sim.bodies[sim.body_for(a).unwrap()].is_dynamic());
        assert!(sim.bodies[sim.body_for(b).unwrap()].is_kinematic());
        assert_eq!(sim.node_kinds(a), crate::Kinds::NONE);
        assert_eq!(sim.node_kinds(b), crate::Kinds(7));
        assert_eq!(sim.node_material(a), Some(crate::NodeMaterial::default()));
        assert_eq!(sim.node_material(b), Some(material));
        assert_eq!(sim.position_of(a), Some(nodes[0].1));
        sim.sync_nodes_retiring([nodes[1]], [a]);
        assert!(!sim.node_materials.contains_key(&a));
        assert!(!sim.sift.node_kinds.contains_key(&a));
        sim.sync_nodes(nodes);
        assert_eq!(sim.node_material(a), Some(crate::NodeMaterial::default()));
    }

    #[test]
    fn physics_runs_on_abstract_nodes_without_a_graph() {
        let a = NodeKey::new(0);
        let b = NodeKey::new(1);

        let mut sim = Simulation::new();
        sim.add_force(NodeExclusion::default());
        sim.sync_nodes([(a, Point2D::new(0.0, 0.0)), (b, Point2D::new(1.0, 0.0))]);

        let before = (sim.position_of(a).unwrap() - sim.position_of(b).unwrap()).length();
        for _ in 0..120 {
            sim.tick(1.0 / 60.0);
        }
        let after = (sim.position_of(a).unwrap() - sim.position_of(b).unwrap()).length();

        assert!(
            after > before,
            "exclusion pushed the two nodes apart with no graph ({after} > {before})"
        );
        assert_eq!(
            sim.positions().count(),
            2,
            "positions read back, still no graph"
        );
    }
}
