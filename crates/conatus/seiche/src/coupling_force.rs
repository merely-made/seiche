use crate::NodeKey;
use numen::{
    CouplingResponse, FieldDefinition, FieldRegistry, ScalarField, VectorField, eval_scalar,
    eval_vector, grad_scalar,
};
#[cfg(feature = "engine")]
use rapier2d::prelude::*;

#[cfg(feature = "engine")]
use crate::{
    Class, Currency, Declared, Force, ForceContext, Kernel, Layout, Observable, State, Term,
    Topology,
};

pub struct CouplingForce {
    pub(crate) binding: std::sync::Arc<crate::CouplingBinding>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CouplingEffect {
    AddForce([f32; 2]),
    ScaleVelocity(f32),
    SetVelocity([f32; 2]),
    Displace([f32; 2]),
    Inert(CouplingInertReason),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CouplingInertReason {
    NotInResolvedTargets,
    FieldTypeMismatch,
    OutsidePositiveRegion,
    NonDynamicBody,
    UnsupportedResponse,
    OutsideExtent,
    UnsupportedExtent,
    InvalidReferencePoint,
    InvalidSampleTime,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CouplingEvaluation {
    pub sample_time: f32,
    pub effect: CouplingEffect,
}

impl CouplingForce {
    pub fn new(
        response: CouplingResponse,
        strength: f32,
        targets: impl IntoIterator<Item = NodeKey>,
        field: FieldDefinition,
    ) -> Self {
        let targets: Vec<_> = targets.into_iter().collect();
        let target_identities = vec![None; targets.len()];
        Self {
            binding: std::sync::Arc::new(crate::CouplingBinding {
                response,
                strength,
                targets,
                selector: None,
                animated: crate::field_clock::animated(&field, &FieldRegistry::new()),
                field,
                extent: numen::FieldExtent::Global,
                registry: FieldRegistry::new(),
                source: None,
                target_identities,
            }),
        }
    }

    pub fn from_descriptor(descriptor: &seiche_model::CouplingDescriptor) -> Self {
        let mut target_identities = descriptor.target_identities.clone();
        target_identities.resize(descriptor.targets.len(), None);
        Self {
            binding: std::sync::Arc::new(crate::CouplingBinding {
                response: descriptor.response.clone(),
                strength: descriptor.strength,
                animated: crate::field_clock::animated(&descriptor.field, &descriptor.registry),
                field: descriptor.field.clone(),
                extent: descriptor.extent.clone(),
                registry: descriptor.registry.clone(),
                targets: descriptor.targets.clone(),
                selector: descriptor.selector.clone(),
                source: descriptor.source,
                target_identities,
            }),
        }
    }

    pub fn describe(&self) -> seiche_model::CouplingDescriptor {
        let binding = &*self.binding;
        seiche_model::CouplingDescriptor {
            response: binding.response.clone(),
            strength: binding.strength,
            targets: binding.targets.clone(),
            field: binding.field.clone(),
            registry: binding.registry.clone(),
            extent: binding.extent.clone(),
            selector: binding.selector.clone(),
            source: binding.source,
            target_identities: binding.target_identities.clone(),
        }
    }

    pub fn with_registry(mut self, registry: FieldRegistry) -> Self {
        let binding = std::sync::Arc::make_mut(&mut self.binding);
        binding.animated = crate::field_clock::animated(&binding.field, &registry);
        binding.registry = registry;
        self
    }

    pub fn with_selector(mut self, selector: numen::NodeSelector) -> Self {
        std::sync::Arc::make_mut(&mut self.binding).selector = Some(selector);
        self
    }

    pub fn with_extent(mut self, extent: numen::FieldExtent) -> Self {
        std::sync::Arc::make_mut(&mut self.binding).extent = extent;
        self
    }

    pub fn with_provenance(
        mut self,
        source: crate::CouplingSource,
        mut identify: impl FnMut(usize, NodeKey) -> Option<crate::CouplingTargetIdentity>,
    ) -> Self {
        let binding = std::sync::Arc::make_mut(&mut self.binding);
        binding.source = Some(source);
        binding.target_identities = binding
            .targets
            .iter()
            .enumerate()
            .map(|(slot, &node)| identify(slot, node))
            .collect();
        self
    }

    pub fn binding(&self) -> &crate::CouplingBinding {
        &self.binding
    }

    pub fn target_count(&self) -> usize {
        self.binding.targets.len()
    }

    pub fn evaluate_at(
        &self,
        node: NodeKey,
        position: [f32; 2],
        is_dynamic: bool,
        dt: f32,
    ) -> CouplingEvaluation {
        self.evaluate_at_time(node, position, is_dynamic, dt, 0.0)
    }

    pub fn evaluate_at_time(
        &self,
        node: NodeKey,
        position: [f32; 2],
        is_dynamic: bool,
        dt: f32,
        sample_time: f32,
    ) -> CouplingEvaluation {
        let effect = if self.binding.targets.contains(&node) {
            self.evaluate_target(position, is_dynamic, dt, sample_time)
        } else {
            CouplingEffect::Inert(CouplingInertReason::NotInResolvedTargets)
        };
        CouplingEvaluation {
            sample_time,
            effect,
        }
    }

    pub(crate) fn evaluate_target(
        &self,
        [x, y]: [f32; 2],
        is_dynamic: bool,
        dt: f32,
        sample_time: f32,
    ) -> CouplingEffect {
        use CouplingEffect::{AddForce, Displace, Inert, ScaleVelocity, SetVelocity};
        use CouplingInertReason::{
            FieldTypeMismatch, NonDynamicBody, OutsidePositiveRegion, UnsupportedResponse,
        };
        if !sample_time.is_finite() {
            return Inert(CouplingInertReason::InvalidSampleTime);
        }
        match crate::coupling_membership::eligibility(&self.binding, [x, y]) {
            crate::CouplingEligibility::Inside => {},
            crate::CouplingEligibility::Outside => {
                return Inert(CouplingInertReason::OutsideExtent);
            },
            crate::CouplingEligibility::UnsupportedExtent => {
                return Inert(CouplingInertReason::UnsupportedExtent);
            },
            _ => return Inert(CouplingInertReason::InvalidReferencePoint),
        }
        match &self.binding.response {
            CouplingResponse::AttractToMin | CouplingResponse::RepelFromMax => {
                let Some(scalar) = self.scalar() else {
                    return Inert(FieldTypeMismatch);
                };
                let sign = if matches!(self.binding.response, CouplingResponse::AttractToMin) {
                    -1.0
                } else {
                    1.0
                };
                let (gx, gy) = grad_scalar(scalar, &self.binding.registry, x, y, sample_time);
                AddForce([
                    sign * gx * self.binding.strength,
                    sign * gy * self.binding.strength,
                ])
            },
            CouplingResponse::ContainmentWall => {
                let Some(scalar) = self.scalar() else {
                    return Inert(FieldTypeMismatch);
                };
                let depth = eval_scalar(scalar, &self.binding.registry, x, y, sample_time);
                if depth > 0.0 {
                    let (gx, gy) = grad_scalar(scalar, &self.binding.registry, x, y, sample_time);
                    let scale = self.binding.strength * depth;
                    AddForce([gx * scale, gy * scale])
                } else {
                    Inert(OutsidePositiveRegion)
                }
            },
            CouplingResponse::DampenInside { factor } => {
                let Some(scalar) = self.scalar() else {
                    return Inert(FieldTypeMismatch);
                };
                if eval_scalar(scalar, &self.binding.registry, x, y, sample_time) > 0.0 {
                    ScaleVelocity(*factor)
                } else {
                    Inert(OutsidePositiveRegion)
                }
            },
            CouplingResponse::AlignVelocity => {
                let Some(field) = self.vector() else {
                    return Inert(FieldTypeMismatch);
                };
                let (vx, vy) = eval_vector(field, &self.binding.registry, x, y, sample_time);
                SetVelocity([vx * self.binding.strength, vy * self.binding.strength])
            },
            CouplingResponse::FlowAdvect => {
                let Some(field) = self.vector() else {
                    return Inert(FieldTypeMismatch);
                };
                if !is_dynamic {
                    return Inert(NonDynamicBody);
                }
                let (vx, vy) = eval_vector(field, &self.binding.registry, x, y, sample_time);
                let scale = self.binding.strength * dt;
                Displace([vx * scale, vy * scale])
            },
            CouplingResponse::Open { .. } => Inert(UnsupportedResponse),
        }
    }

    fn scalar(&self) -> Option<&ScalarField> {
        match &self.binding.field {
            FieldDefinition::Scalar(s) => Some(s),
            FieldDefinition::Vector(_) => None,
        }
    }

    fn vector(&self) -> Option<&VectorField> {
        match &self.binding.field {
            FieldDefinition::Vector(v) => Some(v),
            FieldDefinition::Scalar(_) => None,
        }
    }
}

#[cfg(feature = "engine")]
impl CouplingForce {
    pub(crate) fn write_effect(body: &mut RigidBody, effect: CouplingEffect) {
        match effect {
            CouplingEffect::AddForce([fx, fy]) => body.add_force(Vector::new(fx, fy), true),
            CouplingEffect::ScaleVelocity(factor) => {
                let velocity = body.linvel();
                body.set_linvel(velocity * factor, true);
            },
            CouplingEffect::SetVelocity([vx, vy]) => body.set_linvel(Vector::new(vx, vy), true),
            CouplingEffect::Displace([dx, dy]) => {
                let next = body.translation() + Vector::new(dx, dy);
                body.set_translation(next, true);
            },
            CouplingEffect::Inert(_) => {},
        }
    }
}

#[cfg(feature = "engine")]
impl CouplingForce {
    pub(crate) fn sample_points(
        &self,
        ctx: &ForceContext<'_>,
    ) -> Vec<(Option<RigidBodyHandle>, Option<[f32; 2]>)> {
        self.binding
            .targets
            .iter()
            .map(|node| {
                ctx.bodies_by_node
                    .get(node)
                    .and_then(|&handle| {
                        ctx.bodies.get(handle).map(|body| {
                            let p = body.translation();
                            (Some(handle), Some([p.x, p.y]))
                        })
                    })
                    .unwrap_or((None, None))
            })
            .collect()
    }

    pub(crate) fn apply_samples(
        &self,
        ctx: &mut ForceContext<'_>,
        dt: f32,
        samples: &[(Option<RigidBodyHandle>, Option<[f32; 2]>)],
    ) {
        for &(handle, point) in samples {
            if let (Some(handle), Some(point)) = (handle, point)
                && let Some(body) = ctx.bodies.get_mut(handle)
            {
                let effect = self.evaluate_target(
                    point,
                    body.is_dynamic(),
                    dt,
                    ctx.field_clock.sample_time(),
                );
                Self::write_effect(body, effect);
            }
        }
    }
}
#[cfg(feature = "engine")]
impl Force for CouplingForce {
    fn wants_tick(&self) -> bool {
        let typed = match &self.binding.response {
            CouplingResponse::AlignVelocity | CouplingResponse::FlowAdvect => {
                self.vector().is_some()
            },
            CouplingResponse::Open { .. } => false,
            _ => self.scalar().is_some(),
        };
        self.binding.animated
            && typed
            && !self.binding.targets.is_empty()
            && !matches!(self.binding.extent, numen::FieldExtent::AttachedToNode(_))
    }

    fn apply(&self, ctx: &mut ForceContext<'_>, dt: f32) {
        let samples = self.sample_points(ctx);
        self.apply_samples(ctx, dt, &samples);
    }
}

#[cfg(feature = "engine")]
impl Declared for CouplingForce {
    fn terms(&self) -> Vec<Term> {
        let field = |class| {
            Term::force(
                "coupling",
                Topology::Unary,
                Kernel::Field,
                class,
                Observable::Residual,
            )
        };
        match &self.binding.response {
            CouplingResponse::AttractToMin
            | CouplingResponse::RepelFromMax
            | CouplingResponse::ContainmentWall => vec![field(
                if self.binding.animated
                    || !matches!(self.binding.extent, numen::FieldExtent::Global)
                {
                    Class::N
                } else {
                    Class::E
                },
            )],
            CouplingResponse::DampenInside { .. } | CouplingResponse::AlignVelocity => {
                vec![field(Class::K).moving(State::Velocity, Currency::Kinematic)]
            },
            CouplingResponse::FlowAdvect => {
                vec![field(Class::K).moving(State::Position, Currency::Kinematic)]
            },
            CouplingResponse::Open { .. } => Vec::new(),
        }
    }

    fn energy(&self, _term: usize, layout: &Layout<'_>) -> Option<f64> {
        let scalar = self.scalar()?;
        let s = f64::from(self.binding.strength);
        let at = |i: usize| {
            let p = layout.nodes[i].1;
            f64::from(eval_scalar(scalar, &self.binding.registry, p.x, p.y, 0.0))
        };
        let targets: Vec<usize> = {
            let index = layout.index();
            self.binding
                .targets
                .iter()
                .filter_map(|k| index.get(k).copied())
                .collect()
        };
        let per_node: Box<dyn Fn(f64) -> f64> = match self.binding.response {
            CouplingResponse::AttractToMin => Box::new(move |phi| s * phi),
            CouplingResponse::RepelFromMax => Box::new(move |phi| -s * phi),
            CouplingResponse::ContainmentWall => {
                Box::new(move |phi: f64| if phi > 0.0 { -0.5 * s * phi * phi } else { 0.0 })
            },
            _ => return None,
        };
        Some(targets.into_iter().map(|i| per_node(at(i))).sum())
    }
}

#[cfg(all(test, feature = "engine"))]
#[path = "coupling_effect_tests.rs"]
mod effect_tests;

#[cfg(all(test, feature = "engine"))]
#[path = "coupling_force_tests.rs"]
mod tests;
