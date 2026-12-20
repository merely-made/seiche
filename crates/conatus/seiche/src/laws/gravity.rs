use std::collections::HashMap;
use std::sync::Mutex;

#[cfg(feature = "engine")]
use rapier2d::prelude::*;
#[cfg(not(feature = "engine"))]
use crate::vector::Vector;

use crate::{Class, Currency, Declared, Force, Kernel, Layout, Metric, NodeKey, Observable, State, Term, Topology};
#[cfg(feature = "engine")]
use crate::{ForceContext};

#[cfg(feature = "engine")]
use super::node_positions;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CounterDamping {
    Off,
    Full,
    Tangential,
}

#[derive(Debug)]
pub struct Gravity {
    masses: HashMap<NodeKey, f32>,
    pub strength: f32,
    pub softening: f32,
    pub orbital_kick: f32,
    pub counter_damping: CounterDamping,
    pub radial_floor: f32,
    kicked: Mutex<bool>,
}

impl Gravity {
    pub const RADIAL_FLOOR: f32 = 0.82;

    pub fn new(
        masses: impl IntoIterator<Item = (NodeKey, f32)>,
        counter_damping: CounterDamping,
    ) -> Self {
        Self {
            masses: masses.into_iter().collect(),
            strength: 9_000.0,
            softening: 24.0,
            orbital_kick: 1.0,
            counter_damping,
            radial_floor: Self::RADIAL_FLOOR,
            kicked: Mutex::new(false),
        }
    }

    fn mass(&self, key: &NodeKey) -> f32 {
        self.masses.get(key).copied().unwrap_or(1.0).max(0.1)
    }
}

impl Force for Gravity {
    #[cfg(feature = "engine")]
    fn apply(&self, ctx: &mut ForceContext<'_>, _dt: f32) {
        let nodes = node_positions(ctx);
        if nodes.is_empty() {
            return;
        }
        let masses: Vec<f32> = nodes.iter().map(|(key, _, _)| self.mass(key)).collect();
        let total: f32 = masses.iter().sum();
        let centre = nodes
            .iter()
            .zip(&masses)
            .fold(Vector::ZERO, |acc, ((_, _, p), m)| acc + *p * *m)
            / total;

        let mut kicked = self
            .kicked
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if !*kicked && self.orbital_kick > 0.0 {
            let mut by_radius: Vec<(usize, f32)> = nodes
                .iter()
                .enumerate()
                .map(|(i, (_, _, p))| (i, (*p - centre).length()))
                .collect();
            by_radius.sort_by(|a, b| a.1.total_cmp(&b.1));
            let mut enclosed = 0.0;
            for (i, r) in by_radius {
                let (_, handle, position) = &nodes[i];
                if r >= 1e-3 && enclosed > 0.0 {
                    let speed = (self.strength * enclosed / r).sqrt() * self.orbital_kick;
                    let radius = *position - centre;
                    let tangent = Vector::new(-radius.y, radius.x) / r * speed;
                    if let Some(body) = ctx.bodies.get_mut(*handle) {
                        body.set_linvel(tangent, true);
                    }
                }
                enclosed += masses[i];
            }
            *kicked = true;
        }
        drop(kicked);

        let soft2 = self.softening * self.softening;
        let mut accelerations = vec![Vector::ZERO; nodes.len()];
        for i in 0..nodes.len() {
            for j in (i + 1)..nodes.len() {
                let delta = nodes[j].2 - nodes[i].2;
                let dist2 = delta.length_squared() + soft2;
                let direction = delta / dist2.sqrt();
                accelerations[i] += direction * (self.strength * masses[j] / dist2);
                accelerations[j] -= direction * (self.strength * masses[i] / dist2);
            }
        }
        let drift = match self.counter_damping {
            CounterDamping::Tangential => {
                nodes
                    .iter()
                    .zip(&masses)
                    .fold(Vector::ZERO, |acc, ((_, handle, _), m)| {
                        acc + ctx.bodies.get(*handle).map_or(Vector::ZERO, |b| b.linvel()) * *m
                    })
                    / total
            },
            CounterDamping::Off | CounterDamping::Full => Vector::ZERO,
        };
        for (i, (_, handle, position)) in nodes.iter().enumerate() {
            if let Some(body) = ctx.bodies.get_mut(*handle) {
                let inertial = body.mass().max(1e-3);
                let damping = body.linear_damping();
                let velocity = body.linvel();
                let drive = match self.counter_damping {
                    CounterDamping::Off => Vector::ZERO,
                    CounterDamping::Full => velocity * damping,
                    CounterDamping::Tangential => {
                        let radius = *position - centre;
                        let r = radius.length();
                        let orbital = if r < 1e-3 {
                            Vector::ZERO
                        } else {
                            let tangent = Vector::new(-radius.y, radius.x) / r;
                            tangent * (velocity - drift).dot(tangent)
                        };
                        let short = (self.radial_floor - damping).max(0.0);
                        orbital * damping - (velocity - orbital) * short
                    },
                };
                let force = (accelerations[i] + drive) * inertial;
                body.add_force(force, true);
            }
        }
    }
}

impl Declared for Gravity {
    fn terms(&self) -> Vec<Term> {
        vec![
            Term::force(
                "gravitation",
                Topology::AllPairs { cutoff: None },
                Kernel::Plummer,
                Class::H,
                Observable::Energy,
            )
            .in_metric(Metric::Mass),
            Term::force(
                "counter-damping",
                Topology::Unary,
                Kernel::Drive,
                Class::N,
                Observable::Energy,
            ),
            Term::force(
                "orbital kick",
                Topology::Unary,
                Kernel::VelocityWrite,
                Class::K,
                Observable::Energy,
            )
            .moving(State::Velocity, Currency::Kinematic)
            .once(),
        ]
    }

    fn scale(&self, term: usize) -> Option<crate::scale::Scale> {
        (term == 0).then(|| crate::scale::Scale {
            reference: crate::scale::Reference::Contact,
            weight: f64::from(self.strength) * crate::scale::plummer_at_contact(self.softening),
        })
    }

    fn reweighted(&self, term: usize, weight: f64) -> Option<Box<dyn Force>> {
        (term == 0).then(|| {
            let kicked = *self
                .kicked
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            Box::new(Self {
                masses: self.masses.clone(),
                strength: (weight / crate::scale::plummer_at_contact(self.softening)) as f32,
                softening: self.softening,
                orbital_kick: self.orbital_kick,
                counter_damping: self.counter_damping,
                radial_floor: self.radial_floor,
                kicked: Mutex::new(kicked),
            }) as Box<dyn Force>
        })
    }

    fn isolate(&self, term: usize) -> Option<Box<dyn Force>> {
        let off = CounterDamping::Off;
        let (strength, counter_damping, orbital_kick) = match term {
            0 => (self.strength, off, 0.0),
            1 => (0.0, self.counter_damping, 0.0),
            2 => (0.0, off, self.orbital_kick),
            _ => return None,
        };
        let kicked = *self
            .kicked
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        Some(Box::new(Self {
            masses: self.masses.clone(),
            strength,
            softening: self.softening,
            orbital_kick,
            counter_damping,
            radial_floor: self.radial_floor,
            kicked: Mutex::new(kicked),
        }))
    }

    fn metric(&self, term: usize, layout: &Layout<'_>) -> Option<Vec<f64>> {
        (term == 0).then(|| {
            layout
                .nodes
                .iter()
                .map(|(key, _)| f64::from(self.mass(key)))
                .collect()
        })
    }
}

#[cfg(all(test, feature = "engine"))]
mod diag;

#[cfg(all(test, feature = "engine"))]
mod tests {
    use super::*;
    use crate::Simulation;
    use euclid::default::Point2D;

    #[test]
    fn tangential_counter_damping_keeps_the_orbits_bound() {
        use super::diag::{Counter, Fixture, Recipe, run_quietly};
        let fixture = Fixture::p2();
        let ruled = Recipe {
            counter: Counter::Law,
            centring: Some(0.02),
            ..Recipe::catalog().reach(2.0)
        };
        let control = Recipe {
            counter: Counter::Full,
            ..ruled
        };
        let read = |recipe: &Recipe| {
            run_quietly("", &fixture, 19.0, 2.5, recipe.parts(&fixture), 120, false)
        };
        let orbit = read(&ruled);
        assert!(
            orbit.max_ratio < 3.0 && orbit.min_energy > 1.0,
            "bound and moving: x{:.2}, energy at least {:.0}",
            orbit.max_ratio,
            orbit.min_energy
        );
        assert!(
            orbit.mean_tangential > 0.8 && orbit.mean_coherence > 0.8 && orbit.revolutions > 1.0,
            "an orbit: tangential {:.2}, coherence {:.2}, revolutions {:.2}",
            orbit.mean_tangential,
            orbit.mean_coherence,
            orbit.revolutions
        );
        let breathing = read(&control);
        assert!(
            breathing.mean_tangential < 0.8,
            "the control keeps the blow-out: tangential {:.2}",
            breathing.mean_tangential
        );
    }

    #[test]
    fn the_radial_floor_keeps_the_orbits_at_no_damping() {
        use super::diag::{Counter, Fixture, Recipe, run_quietly};
        let fixture = Fixture::p2();
        let ruled = Recipe {
            counter: Counter::Law,
            centring: Some(0.02),
            ..Recipe::catalog().reach(2.0)
        };
        assert_eq!(ruled.radial_floor, Gravity::RADIAL_FLOOR);
        let read = |recipe: &Recipe| {
            run_quietly("", &fixture, 19.0, 0.0, recipe.parts(&fixture), 120, false)
        };
        let orbit = read(&ruled);
        assert!(
            orbit.max_ratio < 3.0 && orbit.min_energy > 1.0,
            "bound and moving: x{:.2}, energy at least {:.0}",
            orbit.max_ratio,
            orbit.min_energy
        );
        assert!(
            orbit.mean_tangential > 0.8 && orbit.mean_coherence > 0.8 && orbit.revolutions > 1.0,
            "an orbit: tangential {:.2}, coherence {:.2}, revolutions {:.2}",
            orbit.mean_tangential,
            orbit.mean_coherence,
            orbit.revolutions
        );
        let unfloored = read(&Recipe {
            radial_floor: 0.0,
            ..ruled
        });
        assert!(
            unfloored.mean_tangential < 0.8,
            "the control breathes: tangential {:.2}",
            unfloored.mean_tangential
        );
    }

    #[test]
    fn a_solar_system_never_rests() {
        let keys: Vec<NodeKey> = (0..7).map(NodeKey::new).collect();
        let mut sim = Simulation::new();
        sim.set_linear_damping(0.0);
        sim.sync_nodes(keys.iter().enumerate().map(|(i, &k)| {
            let angle = i as f32 * 0.9;
            let r = if i == 0 { 0.0 } else { 120.0 + 20.0 * i as f32 };
            (k, Point2D::new(r * angle.cos(), r * angle.sin()))
        }));
        sim.sync_edges(
            keys[1..]
                .iter()
                .map(|&leaf| (keys[0], leaf))
                .collect::<Vec<_>>(),
        );
        let masses = keys
            .iter()
            .enumerate()
            .map(|(i, &k)| (k, if i == 0 { 12.0 } else { 1.0 }));
        sim.set_forces(vec![Box::new(Gravity::new(masses, CounterDamping::Full))]);
        let mut energies = Vec::new();
        for tick in 0..600 {
            sim.tick(1.0 / 60.0);
            if tick % 100 == 99 {
                energies.push(sim.kinetic_energy());
            }
        }
        assert!(
            energies.iter().all(|&e| e > 1.0),
            "kinetic energy should stay above the floor throughout: {energies:?}"
        );
        let hub = sim.position_of(keys[0]).unwrap();
        for &leaf in &keys[1..] {
            let r = (sim.position_of(leaf).unwrap() - hub).length();
            assert!(r < 800.0, "a leaf escaped to {r:.0}");
        }
    }
}
