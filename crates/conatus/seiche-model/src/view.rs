use std::collections::HashMap;

use crate::NodeKey;
use euclid::default::{Box2D, Point2D};

use crate::{NODE_BODY_RADIUS, NodeCollider, SceneBodyId};

pub struct RectSelection {
    pub nodes: Vec<NodeKey>,
    pub edges: Vec<(NodeKey, NodeKey)>,
}

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SceneBodyView {
    pub id: SceneBodyId,
    pub position: Point2D<f32>,
    pub rotation: f32,
    pub collider: NodeCollider,
    pub sprite: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LayoutSnapshot {
    pub positions: Vec<(NodeKey, Point2D<f32>)>,
    pub scene: Vec<SceneBodyView>,
    pub fluid: Vec<Point2D<f32>>,
    pub fluid_radius: f32,
    pub energy: f32,
    pub speed: f32,
    pub generation: u64,
}

#[derive(Clone, Debug)]
pub struct LayoutView {
    positions: HashMap<NodeKey, Point2D<f32>>,
    edges: crate::EdgeTopology,
    radius: f32,
    radii: HashMap<NodeKey, f32>,
    scene: Vec<SceneBodyView>,
    fluid: Vec<Point2D<f32>>,
    fluid_radius: f32,
}

impl Default for LayoutView {
    fn default() -> Self {
        Self::new()
    }
}

impl LayoutView {
    pub fn new() -> Self {
        Self {
            positions: HashMap::new(),
            edges: crate::EdgeTopology::default(),
            radius: NODE_BODY_RADIUS,
            radii: HashMap::new(),
            scene: Vec::new(),
            fluid: Vec::new(),
            fluid_radius: 0.0,
        }
    }

    pub fn from_parts(
        positions: impl IntoIterator<Item = (NodeKey, Point2D<f32>)>,
        edges: impl IntoIterator<Item = (NodeKey, NodeKey)>,
        radius: f32,
    ) -> Self {
        Self {
            positions: positions.into_iter().collect(),
            edges: edges.into_iter().collect(),
            radius,
            radii: HashMap::new(),
            scene: Vec::new(),
            fluid: Vec::new(),
            fluid_radius: 0.0,
        }
    }

    fn radius_of(&self, node: NodeKey) -> f32 {
        self.radii.get(&node).copied().unwrap_or(self.radius)
    }

    pub fn set_radii(&mut self, radii: impl IntoIterator<Item = (NodeKey, f32)>) {
        self.radii.clear();
        self.radii.extend(radii);
    }

    pub fn apply_snapshot(&mut self, snapshot: &LayoutSnapshot) {
        self.positions.clear();
        self.positions.extend(snapshot.positions.iter().copied());
        self.scene.clear();
        self.scene.extend(snapshot.scene.iter().cloned());
        self.fluid.clear();
        self.fluid.extend(snapshot.fluid.iter().copied());
        self.fluid_radius = snapshot.fluid_radius;
    }

    pub fn set_edges(&mut self, edges: impl IntoIterator<Item = (NodeKey, NodeKey)>) {
        self.set_edge_topology(edges.into_iter().collect());
    }

    pub fn set_edge_topology(&mut self, topology: crate::EdgeTopology) {
        self.edges = topology;
    }

    pub fn set_position(&mut self, node: NodeKey, position: Point2D<f32>) {
        self.positions.insert(node, position);
    }

    pub fn len(&self) -> usize {
        self.positions.len()
    }

    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    pub fn position_of(&self, node: NodeKey) -> Option<Point2D<f32>> {
        self.positions.get(&node).copied()
    }

    pub fn positions(&self) -> impl Iterator<Item = (NodeKey, Point2D<f32>)> + '_ {
        self.positions.iter().map(|(&k, &p)| (k, p))
    }

    pub fn scene_bodies(&self) -> impl Iterator<Item = SceneBodyView> + '_ {
        self.scene.iter().cloned()
    }

    pub fn fluid_particles(&self) -> impl Iterator<Item = Point2D<f32>> + '_ {
        self.fluid.iter().copied()
    }

    pub fn fluid_radius(&self) -> f32 {
        self.fluid_radius
    }

    pub fn hit_test(&self, point: Point2D<f32>) -> Option<NodeKey> {
        let mut best: Option<(NodeKey, f32)> = None;
        for (&node, &center) in &self.positions {
            let r = self.radius_of(node);
            let d2 = (point - center).square_length();
            if d2 <= r * r && best.map_or(true, |(_, bd)| d2 < bd) {
                best = Some((node, d2));
            }
        }
        best.map(|(node, _)| node)
    }

    pub fn cull_aabb(&self, region: Box2D<f32>) -> Vec<NodeKey> {
        self.positions()
            .filter(|(node, center)| {
                let r = self.radius_of(*node);
                region.inflate(r, r).contains(*center)
            })
            .map(|(node, _)| node)
            .collect()
    }

    pub fn edge_segments(
        &self,
    ) -> impl Iterator<Item = (NodeKey, NodeKey, Point2D<f32>, Point2D<f32>)> + '_ {
        self.edges.iter().filter_map(move |&(a, b)| {
            let pa = self.position_of(a)?;
            let pb = self.position_of(b)?;
            Some((a, b, pa, pb))
        })
    }

    pub fn edge_hit_test(&self, point: Point2D<f32>, tolerance: f32) -> Option<(NodeKey, NodeKey)> {
        let mut best: Option<((NodeKey, NodeKey), f32)> = None;
        for (a, b, pa, pb) in self.edge_segments() {
            let d = point_segment_distance(point, pa, pb);
            if d <= tolerance && best.map_or(true, |(_, bd)| d < bd) {
                best = Some(((a, b), d));
            }
        }
        best.map(|(edge, _)| edge)
    }

    pub fn rect_select(&self, region: Box2D<f32>) -> RectSelection {
        let nodes = self
            .positions()
            .filter(|(_, p)| region.contains(*p))
            .map(|(node, _)| node)
            .collect();
        let edges = self
            .edge_segments()
            .filter(|&(_, _, pa, pb)| segment_intersects_box(pa, pb, region))
            .map(|(a, b, _, _)| (a, b))
            .collect();
        RectSelection { nodes, edges }
    }
}

#[doc(hidden)]
pub fn point_segment_distance(p: Point2D<f32>, a: Point2D<f32>, b: Point2D<f32>) -> f32 {
    let ab = b - a;
    let len2 = ab.square_length();
    if len2 <= f32::EPSILON {
        return (p - a).length();
    }
    let t = ((p - a).dot(ab) / len2).clamp(0.0, 1.0);
    let proj = a + ab * t;
    (p - proj).length()
}

#[doc(hidden)]
pub fn segment_intersects_box(a: Point2D<f32>, b: Point2D<f32>, r: Box2D<f32>) -> bool {
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let p = [-dx, dx, -dy, dy];
    let q = [a.x - r.min.x, r.max.x - a.x, a.y - r.min.y, r.max.y - a.y];
    let mut u1 = 0.0_f32;
    let mut u2 = 1.0_f32;
    for i in 0..4 {
        if p[i].abs() < f32::EPSILON {
            if q[i] < 0.0 {
                return false;
            }
        } else {
            let t = q[i] / p[i];
            if p[i] < 0.0 {
                if t > u2 {
                    return false;
                }
                if t > u1 {
                    u1 = t;
                }
            } else {
                if t < u1 {
                    return false;
                }
                if t < u2 {
                    u2 = t;
                }
            }
        }
    }
    u1 <= u2
}
