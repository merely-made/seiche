#[cfg(feature = "engine")]
use rapier2d::prelude::*;
#[cfg(not(feature = "engine"))]
use crate::vector::Vector;

use crate::terms::{floored_inverse, spring};
use crate::{Class, Declared, Force, Kernel, Layout, NodeKey, Observable, Term, Topology};
#[cfg(feature = "engine")]
use crate::{ForceContext};

#[cfg(feature = "engine")]
use super::node_positions;

#[derive(Clone, Copy, Debug)]
pub struct MagneticSpring {
    pub field: (f32, f32),
    pub stiffness: f32,
    pub rest_length: f32,
    pub torque: f32,
    pub repulsion: f32,
    pub min_distance: f32,
}

impl Default for MagneticSpring {
    fn default() -> Self {
        Self {
            field: (0.0, 1.0),
            stiffness: 8.0,
            rest_length: 120.0,
            torque: 30.0,
            repulsion: 60_000.0,
            min_distance: 10.0,
        }
    }
}

impl Force for MagneticSpring {
    #[cfg(feature = "engine")]
    fn apply(&self, ctx: &mut ForceContext<'_>, _dt: f32) {
        let nodes = node_positions(ctx);
        let index: std::collections::HashMap<NodeKey, usize> = nodes
            .iter()
            .enumerate()
            .map(|(i, (key, _, _))| (*key, i))
            .collect();
        let field = {
            let f = Vector::new(self.field.0, self.field.1);
            let n = f.length();
            if n < 1e-6 {
                Vector::new(0.0, 1.0)
            } else {
                f / n
            }
        };
        let mut forces = vec![Vector::ZERO; nodes.len()];
        for i in 0..nodes.len() {
            for j in (i + 1)..nodes.len() {
                let delta = nodes[i].2 - nodes[j].2;
                let dist = delta.length().max(self.min_distance);
                let push = delta / dist * (self.repulsion / (dist * dist));
                forces[i] += push;
                forces[j] -= push;
            }
        }
        for &(a, b) in ctx.edges {
            let (Some(&i), Some(&j)) = (index.get(&a), index.get(&b)) else {
                continue;
            };
            if i == j {
                continue;
            }
            let delta = nodes[j].2 - nodes[i].2;
            let dist = delta.length();
            if dist < 1e-3 {
                forces[j] += field * self.stiffness;
                continue;
            }
            let direction = delta / dist;
            let pull = direction * (self.stiffness * (dist - self.rest_length));
            forces[i] += pull;
            forces[j] -= pull;
            let misalignment = field - direction;
            let turn = misalignment * (self.torque * dist.min(self.rest_length * 2.0) * 0.5);
            forces[j] += turn;
            forces[i] -= turn;
        }
        for (i, (_, handle, _)) in nodes.iter().enumerate() {
            if let Some(body) = ctx.bodies.get_mut(*handle) {
                body.add_force(forces[i], true);
            }
        }
    }
}

impl Declared for MagneticSpring {
    fn scale(&self, term: usize) -> Option<crate::scale::Scale> {
        match term {
            0 => Some(crate::scale::Scale {
                reference: crate::scale::Reference::Contact,
                weight: crate::scale::at_contact(self.repulsion, -2.0),
            }),
            1 => Some(crate::scale::Scale {
                reference: crate::scale::Reference::Stretch {
                    rest: self.rest_length,
                },
                weight: crate::scale::at_stretch(self.stiffness, self.rest_length),
            }),
            _ => None,
        }
    }

    fn reweighted(&self, term: usize, weight: f64) -> Option<Box<dyn Force>> {
        let mut force = *self;
        match term {
            0 => force.repulsion = crate::scale::strength_at_contact(weight, -2.0),
            1 => force.stiffness = crate::scale::stiffness_at_stretch(weight, self.rest_length),
            _ => return None,
        }
        Some(Box::new(force))
    }

    fn terms(&self) -> Vec<Term> {
        vec![
            Term::force(
                "repulsion",
                Topology::AllPairs { cutoff: None },
                Kernel::Repulsion { exponent: -2.0 },
                Class::E,
                Observable::Overlaps,
            ),
            Term::force(
                "spring",
                Topology::Edges,
                Kernel::Spring,
                Class::E,
                Observable::PairLength,
            ),
            Term::force(
                "needle",
                Topology::Edges,
                Kernel::Needle,
                Class::N,
                Observable::FieldAlignment,
            ),
        ]
    }

    fn isolate(&self, term: usize) -> Option<Box<dyn Force>> {
        let only = match term {
            0 => Self {
                stiffness: 0.0,
                torque: 0.0,
                ..*self
            },
            1 => Self {
                repulsion: 0.0,
                torque: 0.0,
                ..*self
            },
            2 => Self {
                repulsion: 0.0,
                stiffness: 0.0,
                ..*self
            },
            _ => return None,
        };
        Some(Box::new(only))
    }

    fn energy(&self, term: usize, layout: &Layout<'_>) -> Option<f64> {
        match term {
            0 => {
                let (s, m) = (f64::from(self.repulsion), f64::from(self.min_distance));
                let mut energy = 0.0;
                for i in 0..layout.nodes.len() {
                    for j in (i + 1)..layout.nodes.len() {
                        energy += floored_inverse(s, layout.distance(i, j), m);
                    }
                }
                Some(energy)
            },
            1 => {
                let (k, rest) = (f64::from(self.stiffness), f64::from(self.rest_length));
                Some(
                    layout
                        .edge_indices()
                        .into_iter()
                        .map(|(i, j)| spring(k, layout.distance(i, j), rest))
                        .sum(),
                )
            },
            _ => None,
        }
    }
}

#[cfg(all(test, feature = "engine"))]
mod tests {
    use super::*;
    use crate::Simulation;
    use euclid::default::Point2D;

    #[test]
    fn a_directed_chain_lines_up_with_the_field() {
        let keys: Vec<NodeKey> = (0..4).map(NodeKey::new).collect();
        let mut sim = Simulation::new();
        sim.sync_nodes(
            keys.iter()
                .enumerate()
                .map(|(i, &k)| (k, Point2D::new(300.0 - i as f32 * 100.0, 0.0))),
        );
        sim.sync_edges(keys.windows(2).map(|w| (w[0], w[1])).collect::<Vec<_>>());
        sim.set_forces(vec![Box::new(MagneticSpring::default())]);
        for _ in 0..900 {
            sim.tick(1.0 / 60.0);
        }
        let ys: Vec<f32> = keys
            .iter()
            .map(|&k| sim.position_of(k).unwrap().y)
            .collect();
        assert!(
            ys.windows(2).all(|w| w[1] > w[0] + 20.0),
            "the chain should ascend along +y: {ys:?}"
        );
    }
}
