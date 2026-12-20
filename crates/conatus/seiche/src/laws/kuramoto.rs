use std::collections::HashMap;
use std::sync::Mutex;

#[cfg(feature = "engine")]
use rapier2d::prelude::*;
#[cfg(not(feature = "engine"))]
use crate::vector::Vector;

use crate::{Class, Currency, Declared, Force, Kernel, Layout, Metric, NodeKey, Observable, State, Term, Topology};
#[cfg(feature = "engine")]
use crate::{ForceContext};

use super::{degrees};
#[cfg(feature = "engine")]
use super::{node_positions};

#[derive(Debug)]
pub struct Kuramoto {
    phases: Mutex<HashMap<NodeKey, f32>>,
    radius_of: HashMap<NodeKey, f32>,
    pub natural_frequency: f32,
    pub coupling: f32,
    pub default_radius: f32,
    pub centre: (f32, f32),
    pub stiffness: f32,
}

impl Kuramoto {
    pub fn new(radii: impl IntoIterator<Item = (NodeKey, f32)>) -> Self {
        Self {
            phases: Mutex::new(HashMap::new()),
            radius_of: radii.into_iter().collect(),
            natural_frequency: 0.4,
            coupling: 2.5,
            default_radius: 200.0,
            centre: (0.0, 0.0),
            stiffness: 20.0,
        }
    }

    pub fn phases(&self) -> Vec<(NodeKey, f32)> {
        self.phases
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .iter()
            .map(|(k, p)| (*k, *p))
            .collect()
    }

    fn seed_phase(key: NodeKey) -> f32 {
        (key.index() as f32 * 2.399_963) % std::f32::consts::TAU
    }
}

impl Force for Kuramoto {
    #[cfg(feature = "engine")]
    fn apply(&self, ctx: &mut ForceContext<'_>, dt: f32) {
        let nodes = node_positions(ctx);
        let degree = degrees(ctx.edges);
        let mut phases = self
            .phases
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for (key, _, _) in &nodes {
            phases.entry(*key).or_insert_with(|| Self::seed_phase(*key));
        }
        let mut delta: HashMap<NodeKey, f32> = HashMap::new();
        for &(a, b) in ctx.edges {
            if a == b {
                continue;
            }
            let (Some(&pa), Some(&pb)) = (phases.get(&a), phases.get(&b)) else {
                continue;
            };
            *delta.entry(a).or_insert(0.0) += (pb - pa).sin();
            *delta.entry(b).or_insert(0.0) += (pa - pb).sin();
        }
        for (key, phase) in phases.iter_mut() {
            let deg = degree.get(key).copied().unwrap_or(0).max(1) as f32;
            let coupling = delta.get(key).copied().unwrap_or(0.0) * self.coupling / deg;
            *phase = (*phase + (self.natural_frequency + coupling) * dt)
                .rem_euclid(std::f32::consts::TAU);
        }
        for (key, handle, position) in &nodes {
            let phase = phases[key];
            let radius = self
                .radius_of
                .get(key)
                .copied()
                .unwrap_or(self.default_radius);
            let target = Vector::new(
                self.centre.0 + radius * phase.cos(),
                self.centre.1 + radius * phase.sin(),
            );
            let pull = (target - *position) * self.stiffness;
            if let Some(body) = ctx.bodies.get_mut(*handle) {
                body.add_force(pull, true);
            }
        }
    }
}

impl Declared for Kuramoto {
    fn scale(&self, term: usize) -> Option<crate::scale::Scale> {
        (term == 1).then(|| crate::scale::Scale {
            reference: crate::scale::Reference::Offset,
            weight: crate::scale::at_offset(self.stiffness),
        })
    }

    fn reweighted(&self, term: usize, weight: f64) -> Option<Box<dyn Force>> {
        (term == 1).then(|| {
            let phases = self
                .phases
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .clone();
            Box::new(Self {
                phases: Mutex::new(phases),
                radius_of: self.radius_of.clone(),
                natural_frequency: self.natural_frequency,
                coupling: self.coupling,
                default_radius: self.default_radius,
                centre: self.centre,
                stiffness: crate::scale::strength_at_offset(weight),
            }) as Box<dyn Force>
        })
    }

    fn terms(&self) -> Vec<Term> {
        vec![
            Term::force(
                "phase coupling",
                Topology::Edges,
                Kernel::PhaseCoupling,
                Class::H,
                Observable::PhaseClusters,
            )
            .in_metric(Metric::Degree)
            .moving(State::Phase, Currency::Force),
            Term::force(
                "ring draw",
                Topology::Unary,
                Kernel::Harmonic,
                Class::H,
                Observable::PhaseClusters,
            ),
        ]
    }

    fn isolate(&self, term: usize) -> Option<Box<dyn Force>> {
        let (coupling, stiffness) = match term {
            0 => (self.coupling, 0.0),
            1 => (0.0, self.stiffness),
            _ => return None,
        };
        let phases = self
            .phases
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        Some(Box::new(Self {
            phases: Mutex::new(phases),
            radius_of: self.radius_of.clone(),
            natural_frequency: self.natural_frequency,
            coupling,
            default_radius: self.default_radius,
            centre: self.centre,
            stiffness,
        }))
    }

    fn metric(&self, term: usize, layout: &Layout<'_>) -> Option<Vec<f64>> {
        (term == 0).then(|| {
            let degree = degrees(layout.edges);
            layout
                .nodes
                .iter()
                .map(|(key, _)| f64::from(degree.get(key).copied().unwrap_or(0).max(1)))
                .collect()
        })
    }
}

#[cfg(all(test, feature = "engine"))]
mod tests {
    use super::*;
    use crate::Simulation;
    use euclid::default::Point2D;

    fn circular_spread(phases: &[f32]) -> f32 {
        let (s, c) = phases
            .iter()
            .fold((0.0, 0.0), |(s, c), p| (s + p.sin(), c + p.cos()));
        1.0 - ((s * s + c * c).sqrt() / phases.len() as f32)
    }

    #[test]
    fn communities_become_phase_clusters() {
        let keys: Vec<NodeKey> = (0..6).map(NodeKey::new).collect();
        let mut edges = vec![];
        for group in [&keys[0..3], &keys[3..6]] {
            edges.push((group[0], group[1]));
            edges.push((group[1], group[2]));
            edges.push((group[2], group[0]));
        }
        edges.push((keys[2], keys[3]));
        let mut sim = Simulation::new();
        sim.sync_nodes(keys.iter().map(|&k| (k, Point2D::new(0.0, 0.0))));
        sim.sync_edges(edges);
        let law = Kuramoto::new(std::iter::empty());
        let phases_handle = std::sync::Arc::new(law);
        struct Shared(std::sync::Arc<Kuramoto>);
        impl Force for Shared {
            #[cfg(feature = "engine")]
            fn apply(&self, ctx: &mut ForceContext<'_>, dt: f32) {
                self.0.apply(ctx, dt);
            }
        }
        impl Declared for Shared {
            fn terms(&self) -> Vec<Term> {
                self.0.terms()
            }
        }
        sim.set_forces(vec![Box::new(Shared(phases_handle.clone()))]);
        for _ in 0..900 {
            sim.tick(1.0 / 60.0);
        }
        let phases: HashMap<NodeKey, f32> = phases_handle.phases().into_iter().collect();
        let a: Vec<f32> = keys[0..3].iter().map(|k| phases[k]).collect();
        let b: Vec<f32> = keys[3..6].iter().map(|k| phases[k]).collect();
        let all: Vec<f32> = keys.iter().map(|k| phases[k]).collect();
        let intra = circular_spread(&a).max(circular_spread(&b));
        assert!(
            intra < 0.15,
            "within a community phases should be tight: {intra:.3}"
        );
        for &k in &keys {
            let p = sim.position_of(k).unwrap();
            let r = (p.x * p.x + p.y * p.y).sqrt();
            assert!((r - 200.0).abs() < 70.0, "on the ring, not at {r:.0}");
        }
        let _ = all;
    }

    #[test]
    fn the_phase_step_descends_and_balances_in_the_degree_metric() {
        let keys: Vec<NodeKey> = (0..6).map(NodeKey::new).collect();
        let mut edges = vec![];
        for group in [&keys[0..3], &keys[3..6]] {
            edges.push((group[0], group[1]));
            edges.push((group[1], group[2]));
            edges.push((group[2], group[0]));
        }
        edges.push((keys[2], keys[3]));
        let mut sim = Simulation::new();
        sim.sync_nodes(keys.iter().map(|&k| (k, Point2D::new(0.0, 0.0))));
        sim.sync_edges(edges.clone());
        let law = std::sync::Arc::new(Kuramoto::new(std::iter::empty()));
        struct Shared(std::sync::Arc<Kuramoto>);
        impl Force for Shared {
            #[cfg(feature = "engine")]
            fn apply(&self, ctx: &mut ForceContext<'_>, dt: f32) {
                self.0.apply(ctx, dt);
            }
        }
        impl Declared for Shared {
            fn terms(&self) -> Vec<Term> {
                self.0.terms()
            }
        }
        assert_eq!(law.terms()[0].metric, Some(Metric::Degree));
        sim.set_forces(vec![Box::new(Shared(law.clone()))]);
        sim.tick(1.0 / 60.0);
        let degree = degrees(&edges);
        let phases = |law: &Kuramoto| -> HashMap<NodeKey, f64> {
            law.phases()
                .into_iter()
                .map(|(k, p)| (k, f64::from(p)))
                .collect()
        };
        let energy = |p: &HashMap<NodeKey, f64>| -> f64 {
            -f64::from(law.coupling) * edges.iter().map(|(a, b)| (p[a] - p[b]).cos()).sum::<f64>()
        };
        let (mut max_rise, mut residual, mut scale) = (0.0f64, 0.0f64, 0.0f64);
        let mut before = phases(&law);
        let start = energy(&before);
        let dt = 1.0 / 60.0;
        for _ in 0..600 {
            sim.tick(dt);
            let after = phases(&law);
            max_rise = max_rise.max(energy(&after) - energy(&before));
            let mut sum = 0.0;
            for k in &keys {
                let turn = (after[k] - before[k] + std::f64::consts::PI)
                    .rem_euclid(std::f64::consts::TAU)
                    - std::f64::consts::PI;
                let coupled = turn - f64::from(law.natural_frequency) * f64::from(dt);
                let w = f64::from(degree[k].max(1));
                sum += w * coupled;
                scale += (w * coupled).abs();
            }
            residual += sum.abs();
            before = after;
        }
        let end = energy(&before);
        assert!(end < start, "the phase energy falls: {start} -> {end}");
        assert!(
            max_rise <= 1e-3 * (start - end),
            "rise {max_rise} against {start} -> {end}"
        );
        let balance = residual / scale.max(f64::MIN_POSITIVE);
        assert!(balance < 1e-3, "degree-weighted balance {balance}");
    }
}
