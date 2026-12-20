use std::collections::{HashMap, VecDeque};

#[cfg(feature = "engine")]
use rapier2d::prelude::*;
#[cfg(not(feature = "engine"))]
use crate::vector::Vector;

use crate::terms::spring;
use crate::{Class, Declared, Force, Kernel, Layout, NodeKey, Observable, Term, Topology};
#[cfg(feature = "engine")]
use crate::{ForceContext};

#[cfg(feature = "engine")]
use super::node_positions;

#[derive(Clone, Debug)]
pub struct StressSpring {
    pairs: Vec<(NodeKey, NodeKey, f32)>,
    pub unit_length: f32,
    pub stiffness: f32,
}

impl StressSpring {
    pub fn from_distances(
        distances: impl IntoIterator<Item = (NodeKey, NodeKey, u32)>,
        unit_length: f32,
    ) -> Self {
        Self::from_weighted_distances(
            distances
                .into_iter()
                .map(|(a, b, hops)| (a, b, hops as f32)),
            unit_length,
        )
    }

    pub fn from_weighted_distances(
        distances: impl IntoIterator<Item = (NodeKey, NodeKey, f32)>,
        unit_length: f32,
    ) -> Self {
        Self {
            pairs: distances
                .into_iter()
                .filter(|&(a, b, d)| a != b && d > 0.0 && d.is_finite())
                .collect(),
            unit_length,
            stiffness: 40.0,
        }
    }

    pub fn with_stiffness(mut self, stiffness: f32) -> Self {
        self.stiffness = stiffness.max(0.0);
        self
    }

    pub fn pair_count(&self) -> usize {
        self.pairs.len()
    }
}

impl Force for StressSpring {
    #[cfg(feature = "engine")]
    fn apply(&self, ctx: &mut ForceContext<'_>, _dt: f32) {
        let positions: HashMap<NodeKey, (RigidBodyHandle, Vector)> = node_positions(ctx)
            .into_iter()
            .map(|(key, handle, position)| (key, (handle, position)))
            .collect();
        for &(a, b, hops) in &self.pairs {
            let (Some(&(ha, pa)), Some(&(hb, pb))) = (positions.get(&a), positions.get(&b)) else {
                continue;
            };
            let delta = pb - pa;
            let dist = delta.length();
            if dist < 1e-3 {
                continue;
            }
            let rest = hops * self.unit_length;
            let k = self.stiffness / (hops * hops);
            let pull = delta / dist * (k * (dist - rest));
            if let Some(body) = ctx.bodies.get_mut(ha) {
                body.add_force(pull, true);
            }
            if let Some(body) = ctx.bodies.get_mut(hb) {
                body.add_force(-pull, true);
            }
        }
    }
}

impl Declared for StressSpring {
    fn scale(&self, _term: usize) -> Option<crate::scale::Scale> {
        Some(crate::scale::Scale {
            reference: crate::scale::Reference::Stretch {
                rest: self.unit_length,
            },
            weight: crate::scale::at_stretch(self.stiffness, self.unit_length),
        })
    }

    fn reweighted(&self, _term: usize, weight: f64) -> Option<Box<dyn Force>> {
        let mut force = self.clone();
        force.stiffness = crate::scale::stiffness_at_stretch(weight, self.unit_length);
        Some(Box::new(force))
    }

    fn terms(&self) -> Vec<Term> {
        vec![Term::force(
            "stress",
            Topology::PairList,
            Kernel::Spring,
            Class::E,
            Observable::Stretch,
        )]
    }

    fn energy(&self, _term: usize, layout: &Layout<'_>) -> Option<f64> {
        let index = layout.index();
        let unit = f64::from(self.unit_length);
        Some(
            self.pairs
                .iter()
                .filter_map(|&(a, b, hops)| {
                    let (i, j) = (*index.get(&a)?, *index.get(&b)?);
                    let h = f64::from(hops);
                    Some(spring(
                        f64::from(self.stiffness) / (h * h),
                        layout.distance(i, j),
                        h * unit,
                    ))
                })
                .sum(),
        )
    }
}

pub fn graph_distances(
    nodes: impl IntoIterator<Item = NodeKey>,
    edges: &[(NodeKey, NodeKey)],
) -> Vec<(NodeKey, NodeKey, u32)> {
    let nodes: Vec<NodeKey> = nodes.into_iter().collect();
    let mut adjacency: HashMap<NodeKey, Vec<NodeKey>> = HashMap::new();
    for &(a, b) in edges {
        if a == b {
            continue;
        }
        adjacency.entry(a).or_default().push(b);
        adjacency.entry(b).or_default().push(a);
    }
    let mut out = Vec::new();
    for (index, &start) in nodes.iter().enumerate() {
        let mut seen: HashMap<NodeKey, u32> = HashMap::new();
        seen.insert(start, 0);
        let mut queue = VecDeque::from([start]);
        while let Some(node) = queue.pop_front() {
            let hops = seen[&node];
            for &next in adjacency.get(&node).map(Vec::as_slice).unwrap_or(&[]) {
                if !seen.contains_key(&next) {
                    seen.insert(next, hops + 1);
                    queue.push_back(next);
                }
            }
        }
        for &other in &nodes[index + 1..] {
            if let Some(&hops) = seen.get(&other) {
                out.push((start, other, hops));
            }
        }
    }
    out
}

#[cfg(all(test, feature = "engine"))]
mod tests {
    use super::*;
    use crate::Simulation;
    use euclid::default::Point2D;

    fn path(n: usize) -> (Vec<NodeKey>, Vec<(NodeKey, NodeKey)>) {
        let keys: Vec<NodeKey> = (0..n).map(NodeKey::new).collect();
        let edges = keys.windows(2).map(|w| (w[0], w[1])).collect();
        (keys, edges)
    }

    #[test]
    fn distances_count_hops_along_a_path() {
        let (keys, edges) = path(4);
        let table = graph_distances(keys.iter().copied(), &edges);
        assert_eq!(table.len(), 6, "every connected pair once");
        let hops = |a: usize, b: usize| {
            table
                .iter()
                .find(|(x, y, _)| {
                    (*x == keys[a] && *y == keys[b]) || (*x == keys[b] && *y == keys[a])
                })
                .map(|(_, _, h)| *h)
        };
        assert_eq!(hops(0, 3), Some(3));
        assert_eq!(hops(1, 2), Some(1));
    }

    #[test]
    fn a_path_unrolls_to_its_graph_length() {
        let (keys, edges) = path(4);
        let unit = 60.0;
        let mut sim = Simulation::new();
        sim.sync_nodes(
            keys.iter()
                .enumerate()
                .map(|(i, &k)| (k, Point2D::new(i as f32 * 3.0, (i % 2) as f32 * 2.0))),
        );
        sim.sync_edges(edges.clone());
        sim.set_forces(vec![Box::new(StressSpring::from_distances(
            graph_distances(keys.iter().copied(), &edges),
            unit,
        ))]);
        for _ in 0..900 {
            sim.tick(1.0 / 60.0);
        }
        let ends = (sim.position_of(keys[0]).unwrap() - sim.position_of(keys[3]).unwrap()).length();
        let adjacent =
            (sim.position_of(keys[1]).unwrap() - sim.position_of(keys[2]).unwrap()).length();
        assert!(
            (ends - 3.0 * unit).abs() < 0.15 * 3.0 * unit,
            "end-to-end {ends:.1} should be near {}",
            3.0 * unit
        );
        assert!(
            (adjacent - unit).abs() < 0.2 * unit,
            "an edge {adjacent:.1} should be near {unit}"
        );
    }
}
