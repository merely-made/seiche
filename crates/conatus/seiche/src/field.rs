use rapier2d::prelude::*;

use crate::Force;
use crate::{SceneField, Simulation};

impl Simulation {
    pub fn set_scene_field(&mut self, field: Option<SceneField>) {
        self.scene_field = field;
    }

    pub fn wants_continuous_tick(&self) -> bool {
        self.scene_perpetual
            || self.fluid.is_some()
            || self.scene_field.is_some()
            || !self.emitters.is_empty()
            || self.forces.iter().any(|force| force.wants_tick())
            || (!self.field_clock.paused
                && self.coupling_forces.iter().any(|force| force.wants_tick()))
    }

    pub(crate) fn apply_scene_field(&mut self) {
        let Some(SceneField::Vortex {
            center,
            strength,
            inward,
        }) = self.scene_field
        else {
            return;
        };
        let c = Vector::new(center.0, center.1);
        let handles: Vec<RigidBodyHandle> = self.scene_bodies.values().map(|(h, _)| *h).collect();
        for handle in handles {
            if let Some(body) = self.bodies.get_mut(handle) {
                if !body.is_dynamic() {
                    continue;
                }
                let r = body.translation() - c;
                let d = r.length().max(8.0);
                let rhat = r / d;
                let tangential = Vector::new(-rhat.y, rhat.x);
                let force = tangential * strength - rhat * inward;
                body.add_force(force, true);
            }
        }
    }
}

pub trait SceneFieldTerms {
    fn terms(&self) -> Vec<crate::Term>;
}

impl SceneFieldTerms for SceneField {
    fn terms(&self) -> Vec<crate::Term> {
        use crate::{Class, Kernel, Observable, Term, Topology};
        match self {
            SceneField::Vortex { .. } => vec![
                Term::force(
                    "swirl",
                    Topology::Unary,
                    Kernel::Vortex,
                    Class::N,
                    Observable::Energy,
                ),
                Term::force(
                    "inward pull",
                    Topology::Unary,
                    Kernel::Vortex,
                    Class::E,
                    Observable::Residual,
                ),
            ],
        }
    }
}
