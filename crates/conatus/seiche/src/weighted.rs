#[cfg(feature = "engine")]
use rapier2d::prelude::*;
#[cfg(not(feature = "engine"))]
use crate::vector::Vector;

use crate::{Currency, Declared, Force, Layout, Term, compose};
#[cfg(feature = "engine")]
use crate::{ForceContext};

pub struct Weighted {
    inner: Box<dyn Force>,
    factor: f32,
}

impl Weighted {
    pub fn new(inner: Box<dyn Force>, factor: f32) -> Result<Self, &'static str> {
        if compose::law_currency(&inner.terms()) != Currency::Force {
            return Err(compose::UNWEIGHTED);
        }
        Ok(Self {
            inner,
            factor: factor.max(0.0),
        })
    }

    pub fn factor(&self) -> f32 {
        self.factor
    }
}

impl Force for Weighted {
    #[cfg(feature = "engine")]
    fn apply(&self, ctx: &mut ForceContext<'_>, dt: f32) {
        if self.factor == 0.0 {
            return;
        }
        let before: Vec<(RigidBodyHandle, Vector)> = ctx
            .bodies_by_node
            .values()
            .map(|&h| {
                (
                    h,
                    ctx.bodies.get(h).map_or(Vector::ZERO, |b| b.user_force()),
                )
            })
            .collect();
        self.inner.apply(ctx, dt);
        for (handle, earlier) in before {
            if let Some(body) = ctx.bodies.get_mut(handle) {
                let own = body.user_force() - earlier;
                body.reset_forces(false);
                body.add_force(earlier + own * self.factor, true);
            }
        }
    }

    fn wants_tick(&self) -> bool {
        self.factor != 0.0 && self.inner.wants_tick()
    }
}

impl Declared for Weighted {
    fn terms(&self) -> Vec<Term> {
        self.inner.terms()
    }

    fn isolate(&self, term: usize) -> Option<Box<dyn Force>> {
        let only = self.inner.isolate(term)?;
        Some(Box::new(Self {
            inner: only,
            factor: self.factor,
        }))
    }

    fn energy(&self, term: usize, layout: &Layout<'_>) -> Option<f64> {
        Some(self.inner.energy(term, layout)? * f64::from(self.factor))
    }

    fn metric(&self, term: usize, layout: &Layout<'_>) -> Option<Vec<f64>> {
        self.inner.metric(term, layout)
    }

    fn resident(&self, term: usize) -> bool {
        self.inner.resident(term)
    }
}
