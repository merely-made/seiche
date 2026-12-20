#[cfg(feature = "engine")]
use rapier2d::prelude::*;
#[cfg(not(feature = "engine"))]
use crate::vector::Vector;

use crate::terms::floored_log;
use crate::{Class, Declared, Force, Kernel, Layout, Observable, Term, Topology};
#[cfg(feature = "engine")]
use crate::{ForceContext};

use super::{degrees};
#[cfg(feature = "engine")]
use super::{node_positions};

#[derive(Clone, Copy, Debug)]
pub struct LinLogForce {
    pub attraction: f32,
    pub attraction_exponent: f32,
    pub repulsion: f32,
    pub degree_weighted: bool,
    pub min_distance: f32,
    pub gravity: f32,
}

impl Default for LinLogForce {
    fn default() -> Self {
        Self {
            attraction: 4.0,
            attraction_exponent: 1.0,
            repulsion: 6_000.0,
            degree_weighted: true,
            min_distance: 10.0,
            gravity: 0.2,
        }
    }
}

impl Force for LinLogForce {
    #[cfg(feature = "engine")]
    fn apply(&self, ctx: &mut ForceContext<'_>, _dt: f32) {
        let nodes = node_positions(ctx);
        let degree = degrees(ctx.edges);
        let mut forces = vec![Vector::ZERO; nodes.len()];
        let index: std::collections::HashMap<_, _> = nodes
            .iter()
            .enumerate()
            .map(|(i, (key, _, _))| (*key, i))
            .collect();
        for i in 0..nodes.len() {
            let w_i = if self.degree_weighted {
                (degree.get(&nodes[i].0).copied().unwrap_or(0) + 1) as f32
            } else {
                1.0
            };
            for j in (i + 1)..nodes.len() {
                let w_j = if self.degree_weighted {
                    (degree.get(&nodes[j].0).copied().unwrap_or(0) + 1) as f32
                } else {
                    1.0
                };
                let delta = nodes[i].2 - nodes[j].2;
                let dist = delta.length().max(self.min_distance);
                let push = delta / dist * (self.repulsion * w_i * w_j / dist);
                forces[i] += push;
                forces[j] -= push;
            }
            forces[i] -= nodes[i].2 * (self.gravity * w_i);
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
            if self.attraction_exponent < 1.0 && dist < 1e-3 {
                continue;
            }
            let pull = delta * (self.attraction * dist.powf(self.attraction_exponent - 1.0));
            forces[i] += pull;
            forces[j] -= pull;
        }
        for (i, (_, handle, _)) in nodes.iter().enumerate() {
            if let Some(body) = ctx.bodies.get_mut(*handle) {
                body.add_force(forces[i], true);
            }
        }
    }
}

impl LinLogForce {
    fn weights(&self, layout: &Layout<'_>) -> Vec<f64> {
        let degree = degrees(layout.edges);
        layout
            .nodes
            .iter()
            .map(|(key, _)| {
                if self.degree_weighted {
                    f64::from(degree.get(key).copied().unwrap_or(0) + 1)
                } else {
                    1.0
                }
            })
            .collect()
    }
}

impl Declared for LinLogForce {
    fn scale(&self, term: usize) -> Option<crate::scale::Scale> {
        match term {
            0 => Some(crate::scale::Scale {
                reference: crate::scale::Reference::Contact,
                weight: crate::scale::at_contact(self.repulsion, -1.0),
            }),
            1 => Some(crate::scale::Scale {
                reference: crate::scale::Reference::Contact,
                weight: crate::scale::at_contact(self.attraction, self.attraction_exponent),
            }),
            2 => Some(crate::scale::Scale {
                reference: crate::scale::Reference::Offset,
                weight: crate::scale::at_offset(self.gravity),
            }),
            _ => None,
        }
    }

    fn reweighted(&self, term: usize, weight: f64) -> Option<Box<dyn Force>> {
        let mut force = *self;
        match term {
            0 => force.repulsion = crate::scale::strength_at_contact(weight, -1.0),
            1 => {
                force.attraction =
                    crate::scale::strength_at_contact(weight, self.attraction_exponent)
            },
            2 => force.gravity = crate::scale::strength_at_offset(weight),
            _ => return None,
        }
        Some(Box::new(force))
    }

    fn terms(&self) -> Vec<Term> {
        vec![
            Term::force(
                "repulsion",
                Topology::AllPairs { cutoff: None },
                Kernel::Repulsion { exponent: -1.0 },
                Class::E,
                Observable::Separation,
            ),
            Term::force(
                "attraction",
                Topology::Edges,
                Kernel::Attraction {
                    exponent: self.attraction_exponent,
                },
                Class::E,
                Observable::Separation,
            ),
            Term::force(
                "centring",
                Topology::Unary,
                Kernel::Harmonic,
                Class::E,
                Observable::Spread,
            ),
        ]
    }

    fn isolate(&self, term: usize) -> Option<Box<dyn Force>> {
        let only = match term {
            0 => Self {
                attraction: 0.0,
                gravity: 0.0,
                ..*self
            },
            1 => Self {
                repulsion: 0.0,
                gravity: 0.0,
                ..*self
            },
            2 => Self {
                repulsion: 0.0,
                attraction: 0.0,
                ..*self
            },
            _ => return None,
        };
        Some(Box::new(only))
    }

    fn energy(&self, term: usize, layout: &Layout<'_>) -> Option<f64> {
        let w = self.weights(layout);
        match term {
            0 => {
                let (r, m) = (f64::from(self.repulsion), f64::from(self.min_distance));
                let mut energy = 0.0;
                for i in 0..w.len() {
                    for j in (i + 1)..w.len() {
                        energy -= r * w[i] * w[j] * floored_log(layout.distance(i, j), m);
                    }
                }
                Some(energy)
            },
            1 => {
                let (a, e) = (
                    f64::from(self.attraction),
                    f64::from(self.attraction_exponent),
                );
                Some(
                    layout
                        .edge_indices()
                        .into_iter()
                        .map(|(i, j)| a * layout.distance(i, j).powf(e + 1.0) / (e + 1.0))
                        .sum(),
                )
            },
            2 => {
                let g = f64::from(self.gravity);
                Some(
                    (0..w.len())
                        .map(|i| {
                            let (x, y) = layout.at(i);
                            0.5 * g * w[i] * (x * x + y * y)
                        })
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
    use crate::{Boundary, EdgeSpring, NodeExclusion, NodeKey, Simulation};
    use euclid::default::Point2D;

    fn two_cliques() -> (Vec<NodeKey>, Vec<(NodeKey, NodeKey)>) {
        let keys: Vec<NodeKey> = (0..6).map(NodeKey::new).collect();
        let mut edges = vec![];
        for group in [&keys[0..3], &keys[3..6]] {
            edges.push((group[0], group[1]));
            edges.push((group[1], group[2]));
            edges.push((group[2], group[0]));
        }
        edges.push((keys[2], keys[3]));
        (keys, edges)
    }

    fn centroid(sim: &Simulation, keys: &[NodeKey]) -> Vector {
        let sum = keys
            .iter()
            .filter_map(|k| sim.position_of(*k))
            .fold(Vector::ZERO, |acc, p| acc + Vector::new(p.x, p.y));
        sum / keys.len() as f32
    }

    fn settle(forces: Vec<Box<dyn Force>>) -> f32 {
        let (keys, edges) = two_cliques();
        let mut sim = Simulation::new();
        sim.sync_nodes(keys.iter().enumerate().map(|(i, &k)| {
            (
                k,
                Point2D::new((i % 2) as f32 * 40.0, (i / 2) as f32 * 40.0),
            )
        }));
        sim.sync_edges(edges);
        sim.set_forces(forces);
        for _ in 0..900 {
            sim.tick(1.0 / 60.0);
        }
        let gap = centroid(&sim, &keys[0..3]) - centroid(&sim, &keys[3..6]);
        let spread = keys[0..3]
            .iter()
            .filter_map(|k| sim.position_of(*k))
            .map(|p| (Vector::new(p.x, p.y) - centroid(&sim, &keys[0..3])).length())
            .fold(0.0, f32::max);
        gap.length() / spread.max(1.0)
    }

    #[test]
    fn communities_separate_further_than_under_springs() {
        let energy = settle(vec![Box::new(LinLogForce::default())]);
        let springs = settle(vec![
            Box::new(NodeExclusion::default()),
            Box::new(EdgeSpring::default()),
            Box::new(Boundary::default()),
        ]);
        assert!(
            energy > springs * 1.3,
            "island separation ratio under Energy {energy:.2} should exceed Springs {springs:.2}"
        );
    }

    #[test]
    fn linlog_proper_runs_as_a_tuning() {
        let linlog = settle(vec![Box::new(LinLogForce {
            attraction_exponent: 0.0,
            ..LinLogForce::default()
        })]);
        let forceatlas2 = settle(vec![Box::new(LinLogForce::default())]);
        println!("island separation: LinLog {linlog:.2}, ForceAtlas2 {forceatlas2:.2}");
        assert!(
            linlog.is_finite() && linlog > 0.0,
            "LinLog settles: {linlog}"
        );
    }

    const FIXTURE_PAIRS: [(usize, usize); 10] = [
        (0, 1), (0, 2), (3, 0), (3, 2), (4, 3),
        (5, 6), (5, 7), (6, 8), (9, 5), (10, 9),
    ];

    fn fixture(forces: Vec<Box<dyn Force>>) -> (Simulation, Vec<NodeKey>) {
        let keys: Vec<NodeKey> = (0..11).map(NodeKey::new).collect();
        let mut sim = Simulation::new();
        sim.sync_nodes(keys.iter().enumerate().map(|(i, &k)| {
            let (r, t) = (19.0 * (i as f32).sqrt(), i as f32 * 2.399_963);
            (k, Point2D::new(r * t.cos(), r * t.sin()))
        }));
        sim.sync_edges(FIXTURE_PAIRS.iter().map(|&(a, b)| (keys[a], keys[b])));
        sim.set_forces(forces);
        (sim, keys)
    }

    fn positions(sim: &Simulation, keys: &[NodeKey]) -> Vec<Vector> {
        keys.iter()
            .map(|k| sim.position_of(*k).map_or(Vector::ZERO, |p| Vector::new(p.x, p.y)))
            .collect()
    }

    fn islands(at: &[Vector]) -> ([Vector; 2], f32) {
        let island = |i: usize| usize::from(i >= 5);
        let mut c = [Vector::ZERO; 2];
        for (i, p) in at.iter().enumerate() {
            c[island(i)] += *p / if island(i) == 0 { 5.0 } else { 6.0 };
        }
        let radius = at
            .iter()
            .enumerate()
            .map(|(i, p)| (*p - c[island(i)]).length())
            .sum::<f32>()
            / at.len() as f32;
        (c, radius)
    }

    fn fixture_ratio(forces: Vec<Box<dyn Force>>) -> f32 {
        let (mut sim, keys) = fixture(forces);
        for _ in 0..3600 {
            sim.tick(crate::TICK_DT);
        }
        let (c, radius) = islands(&positions(&sim, &keys));
        (c[0] - c[1]).length() / radius.max(1.0)
    }

    fn springs() -> Vec<Box<dyn Force>> {
        vec![
            Box::new(NodeExclusion::default()),
            Box::new(EdgeSpring::default()),
            Box::new(Boundary::default()),
        ]
    }

    #[test]
    fn the_fixture_islands_separate_further_than_under_springs() {
        let energy = fixture_ratio(vec![
            Box::new(NodeExclusion::default()),
            Box::new(LinLogForce::default()),
        ]);
        let springs = fixture_ratio(springs());
        println!("fixture islands: Energy {energy:.2}, Springs {springs:.2}");
        assert!(
            energy > springs * 1.3,
            "fixture island ratio under Energy {energy:.2} should exceed Springs {springs:.2} x 1.3"
        );
    }

    #[test]
    #[ignore = "diagnostic: prints the scale readings"]
    fn diag_energy_scale_on_the_p2_fixture() {
        let run = |label: &str, forces: Vec<Box<dyn Force>>| {
            let (mut sim, keys) = fixture(forces);
            let mut line = format!("{label}:");
            for tick in 1..=3600u32 {
                sim.tick(crate::TICK_DT);
                if ![60, 360, 1200, 3600].contains(&tick) {
                    continue;
                }
                let at = positions(&sim, &keys);
                let (mut lo, mut hi) = (at[0], at[0]);
                for p in &at {
                    lo = Vector::new(lo.x.min(p.x), lo.y.min(p.y));
                    hi = Vector::new(hi.x.max(p.x), hi.y.max(p.y));
                }
                let (c, radius) = islands(&at);
                let edge = FIXTURE_PAIRS
                    .iter()
                    .map(|&(a, b)| (at[a] - at[b]).length())
                    .sum::<f32>()
                    / 10.0;
                let mut overlaps = 0;
                for i in 0..11 {
                    for j in (i + 1)..11 {
                        overlaps += usize::from((at[i] - at[j]).length() < 36.0);
                    }
                }
                let (w, h) = (hi.x - lo.x, hi.y - lo.y);
                let zoom = (982.0 / (w + 320.0)).min(627.0 / (h + 320.0)).min(1.0);
                let outside = at
                    .iter()
                    .filter(|p| p.x.abs() > 491.0 || p.y.abs() > 313.5)
                    .count();
                line += &format!(
                    "\n  {:>4.0} s: extent {w:.0}x{h:.0}, islands {:.0} apart, island radius \
                     {radius:.0}, ratio {:.1}, mean edge {edge:.0}, overlaps {overlaps}, fit \
                     zoom {zoom:.3}, outside the boot view {outside}/11, energy {:.1}",
                    tick as f32 / 60.0,
                    (c[0] - c[1]).length(),
                    (c[0] - c[1]).length() / radius.max(1.0),
                    sim.kinetic_energy(),
                );
            }
            println!("{line}");
        };
        run("springs", springs());
        let d = LinLogForce::default();
        let first = LinLogForce {
            repulsion: 60_000.0,
            gravity: 0.02,
            ..d
        };
        let default = format!(
            "energy default (r {}, g {}, a {})",
            d.repulsion, d.gravity, d.attraction
        );
        for (label, law) in [
            (default.as_str(), d),
            ("energy first tuning (r 60000, g 0.02)", first),
            ("first, r 6000", LinLogForce { repulsion: 6_000.0, ..first }),
            ("first, r 600", LinLogForce { repulsion: 600.0, ..first }),
            ("first, g 0.2", LinLogForce { gravity: 0.2, ..first }),
            ("first, g 2", LinLogForce { gravity: 2.0, ..first }),
            ("first, r 10000, g 1.2", LinLogForce { repulsion: 10_000.0, gravity: 1.2, ..first }),
            ("first, r 6000, g 0.6", LinLogForce { repulsion: 6_000.0, gravity: 0.6, ..first }),
        ] {
            run(label, vec![Box::new(NodeExclusion::default()), Box::new(law)]);
            println!(
                "  two cliques: {:.2} (Springs {:.2})",
                settle(vec![Box::new(law)]),
                settle(springs()),
            );
        }
        let mut degree = [1.0f32; 11];
        for &(a, b) in &FIXTURE_PAIRS {
            degree[a] += 1.0;
            degree[b] += 1.0;
        }
        let masses = || (0..11).map(NodeKey::new).zip(degree).collect::<Vec<_>>();
        let full = || Box::new(crate::Gravity::new(masses(), crate::CounterDamping::Full));
        run(
            "orbit's first build (exclusion + gravity, full counter-damping)",
            vec![Box::new(NodeExclusion::default()), full()],
        );
        run("full counter-damping without exclusion (today's Gravity)", vec![full()]);
    }
}
