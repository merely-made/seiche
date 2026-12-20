use std::sync::Mutex;

#[cfg(feature = "engine")]
use rapier2d::prelude::*;
#[cfg(not(feature = "engine"))]
use crate::vector::Vector;

#[cfg(feature = "engine")]
use crate::laws::node_positions;
use crate::terms::harmonic;
use crate::{Class, Declared, Force, Kernel, Layout, Observable, Term, Topology};
#[cfg(feature = "engine")]
use crate::{ForceContext};

#[derive(Debug)]
pub struct GravityLocus {
    pub target: (f32, f32),
    pub strength: f32,
    pub oscillation: Option<(f32, f32)>,
    clock: Mutex<f32>,
}

impl GravityLocus {
    pub fn at(target: (f32, f32)) -> Self {
        Self {
            target,
            strength: 0.3,
            oscillation: None,
            clock: Mutex::new(0.0),
        }
    }

    pub fn tidal(target: (f32, f32), amplitude: f32, period_secs: f32) -> Self {
        Self {
            oscillation: Some((amplitude, period_secs.max(1e-3))),
            ..Self::at(target)
        }
    }

    pub fn locus(&self) -> (f32, f32) {
        let t = *self
            .clock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        match self.oscillation {
            Some((amplitude, period)) => (
                self.target.0 + amplitude * (std::f32::consts::TAU * t / period).sin(),
                self.target.1,
            ),
            None => self.target,
        }
    }
}

impl Force for GravityLocus {
    #[cfg(feature = "engine")]
    fn apply(&self, ctx: &mut ForceContext<'_>, dt: f32) {
        {
            let mut clock = self
                .clock
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            *clock += dt;
        }
        let (lx, ly) = self.locus();
        let locus = Vector::new(lx, ly);
        for (_, handle, position) in node_positions(ctx) {
            if let Some(body) = ctx.bodies.get_mut(handle) {
                body.add_force((locus - position) * self.strength, true);
            }
        }
    }
}

impl Declared for GravityLocus {
    fn scale(&self, _term: usize) -> Option<crate::scale::Scale> {
        Some(crate::scale::Scale {
            reference: crate::scale::Reference::Offset,
            weight: crate::scale::at_offset(self.strength),
        })
    }

    fn reweighted(&self, _term: usize, weight: f64) -> Option<Box<dyn Force>> {
        let clock = *self.clock.lock().unwrap_or_else(|p| p.into_inner());
        Some(Box::new(Self {
            target: self.target,
            strength: crate::scale::strength_at_offset(weight),
            oscillation: self.oscillation,
            clock: Mutex::new(clock),
        }))
    }

    fn terms(&self) -> Vec<Term> {
        vec![match self.oscillation {
            None => Term::force(
                "centre",
                Topology::Unary,
                Kernel::Harmonic,
                Class::E,
                Observable::Residual,
            ),
            Some(_) => Term::force(
                "tide",
                Topology::Unary,
                Kernel::Harmonic,
                Class::H,
                Observable::Energy,
            ),
        }]
    }

    fn energy(&self, _term: usize, layout: &Layout<'_>) -> Option<f64> {
        if self.oscillation.is_some() {
            return None;
        }
        let (lx, ly) = self.target;
        Some(harmonic(f64::from(self.strength), layout, |_| {
            Some((f64::from(lx), f64::from(ly)))
        }))
    }
}

#[cfg(all(test, feature = "engine"))]
mod tests {
    use super::*;
    use crate::{NodeKey, Simulation};
    use euclid::default::Point2D;

    #[test]
    fn a_still_locus_draws_the_graph_in() {
        let key = NodeKey::new(0);
        let mut sim = Simulation::new();
        sim.set_linear_damping(2.0);
        sim.sync_nodes([(key, Point2D::new(400.0, 300.0))]);
        sim.sync_edges(Vec::<(NodeKey, NodeKey)>::new());
        let mut law = GravityLocus::at((0.0, 0.0));
        law.strength = 1.0;
        sim.set_forces(vec![Box::new(law)]);
        for _ in 0..900 {
            sim.tick(1.0 / 60.0);
        }
        let p = sim.position_of(key).unwrap();
        assert!(p.to_vector().length() < 60.0, "drawn in to {p:?}");
    }

    #[test]
    fn a_tidal_locus_never_settles() {
        let key = NodeKey::new(0);
        let mut sim = Simulation::new();
        sim.set_linear_damping(2.0);
        sim.sync_nodes([(key, Point2D::new(0.0, 0.0))]);
        sim.sync_edges(Vec::<(NodeKey, NodeKey)>::new());
        let period = 12.0;
        let mut law = GravityLocus::tidal((0.0, 0.0), 200.0, period);
        law.strength = 2.0;
        sim.set_forces(vec![Box::new(law)]);
        let ticks = (period * 60.0) as usize;
        let mut xs = vec![];
        for tick in 0..ticks * 2 {
            sim.tick(1.0 / 60.0);
            if tick == ticks / 4 + ticks || tick == ticks * 3 / 4 + ticks {
                xs.push(sim.position_of(key).unwrap().x);
            }
        }
        assert!(
            xs[0] > 40.0 && xs[1] < -40.0,
            "the body should ride the tide: {xs:?}"
        );
    }
}
