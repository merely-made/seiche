#[cfg(feature = "engine")]
use rapier2d::prelude::*;
#[cfg(not(feature = "engine"))]
use crate::vector::Vector;

use crate::{Class, Currency, Declared, Force, Kernel, Observable, State, Term, Topology};
#[cfg(feature = "engine")]
use crate::{ForceContext};

#[derive(Clone, Copy, Debug, Default)]
pub struct Hold;

impl Force for Hold {
    #[cfg(feature = "engine")]
    fn apply(&self, ctx: &mut ForceContext<'_>, _dt: f32) {
        for &handle in ctx.bodies_by_node.values() {
            if let Some(body) = ctx.bodies.get_mut(handle) {
                body.set_linvel(Vector::ZERO, false);
                body.set_angvel(0.0, false);
            }
        }
    }
}

impl Declared for Hold {
    fn terms(&self) -> Vec<Term> {
        vec![
            Term::force(
                "hold",
                Topology::Unary,
                Kernel::VelocityWrite,
                Class::K,
                Observable::Residual,
            )
            .moving(State::Velocity, Currency::Kinematic),
        ]
    }
}

#[cfg(all(test, feature = "engine"))]
mod tests {
    use super::*;
    use crate::{NodeKey, Simulation};
    use euclid::default::Point2D;

    #[test]
    fn a_held_body_stops_where_it_is() {
        let key = NodeKey::new(0);
        let mut sim = Simulation::new();
        sim.sync_nodes([(key, Point2D::new(40.0, 0.0))]);
        sim.sync_edges(Vec::<(NodeKey, NodeKey)>::new());
        sim.set_forces(Vec::new());
        sim.pin(key, Point2D::new(40.0, 0.0));
        sim.unpin(key);
        sim.set_forces(vec![Box::new(Hold)]);
        for _ in 0..30 {
            sim.tick(1.0 / 60.0);
        }
        let p = sim.position_of(key).unwrap();
        assert!((p.x - 40.0).abs() < 1.0 && p.y.abs() < 1.0, "held at {p:?}");
        assert!(sim.kinetic_energy() < 1e-6);
    }

    #[test]
    fn overlapping_held_bodies_do_not_explode() {
        let a = NodeKey::new(0);
        let b = NodeKey::new(1);
        let mut sim = Simulation::new();
        sim.sync_nodes([(a, Point2D::new(0.0, 0.0)), (b, Point2D::new(2.0, 1.0))]);
        sim.sync_edges(Vec::<(NodeKey, NodeKey)>::new());
        sim.set_forces(vec![Box::new(Hold)]);
        for _ in 0..60 {
            sim.tick(1.0 / 60.0);
        }
        let gap = (sim.position_of(a).unwrap() - sim.position_of(b).unwrap()).length();
        assert!(gap < 120.0, "held bodies stay near: {gap:.0}");
        assert!(sim.kinetic_energy() < 1e-6);
    }
}
