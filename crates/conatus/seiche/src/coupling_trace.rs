use std::{num::NonZeroUsize, sync::Arc};

use numen::{CouplingResponse, FieldDefinition, FieldExtent, FieldRegistry};
#[cfg(feature = "engine")]
use rapier2d::prelude::*;

use crate::{CouplingEvaluation, NodeKey};
#[cfg(feature = "engine")]
use crate::{CouplingEffect, CouplingForce, ForceContext, Simulation};

#[derive(Clone, Debug)]
pub struct CouplingTraceSession(Arc<()>);

impl CouplingTraceSession {
    pub(crate) fn new() -> Self {
        Self(Arc::new(()))
    }
}
impl PartialEq for CouplingTraceSession {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}
impl Eq for CouplingTraceSession {}

pub use seiche_model::{CouplingSource, CouplingTargetIdentity};

#[derive(Clone, Debug, PartialEq)]
pub struct CouplingBinding {
    pub response: CouplingResponse,
    pub strength: f32,
    pub field: FieldDefinition,
    pub extent: FieldExtent,
    pub animated: bool,
    pub registry: FieldRegistry,
    pub targets: Vec<NodeKey>,
    pub selector: Option<numen::NodeSelector>,
    pub source: Option<CouplingSource>,
    pub target_identities: Vec<Option<CouplingTargetIdentity>>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CouplingBodyState {
    pub position: [f32; 2],
    pub velocity: [f32; 2],
    pub force: [f32; 2],
    pub dynamic: bool,
    pub sleeping: bool,
}

#[cfg(feature = "engine")]
impl CouplingBodyState {
    fn read(body: &RigidBody) -> Self {
        let p = body.translation();
        let v = body.linvel();
        let f = body.user_force();
        Self {
            position: [p.x, p.y],
            velocity: [v.x, v.y],
            force: [f.x, f.y],
            dynamic: body.is_dynamic(),
            sleeping: body.is_sleeping(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum CouplingAppliedEffect {
    MissingBody,
    Inert,
    Write {
        before: CouplingBodyState,
        after: CouplingBodyState,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct CouplingTraceRecord {
    pub binding: Arc<CouplingBinding>,
    pub coupling_index: usize,
    pub target_index: usize,
    pub node: NodeKey,
    pub sample_position: Option<[f32; 2]>,
    pub evaluation: Option<CouplingEvaluation>,
    pub applied: CouplingAppliedEffect,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CouplingTrace {
    pub session: CouplingTraceSession,
    pub step: u64,
    pub clock: crate::FieldClock,
    pub dt: f32,
    pub binding_generation: u64,
    pub records: Vec<CouplingTraceRecord>,
    pub omitted: usize,
    pub limit: NonZeroUsize,
}

impl CouplingTrace {
    pub(crate) fn has_room(&mut self) -> bool {
        if self.records.len() < self.limit.get() {
            true
        } else {
            self.omitted = self.omitted.saturating_add(1);
            false
        }
    }
}

#[cfg(feature = "engine")]
impl Simulation {
    pub fn set_coupling_trace_limit(&mut self, limit: Option<NonZeroUsize>) {
        self.coupling_trace_limit = limit;
        self.coupling_trace = None;
    }

    pub fn coupling_trace(&self) -> Option<&CouplingTrace> {
        self.coupling_trace.as_ref()
    }
}

#[cfg(feature = "engine")]
impl CouplingForce {
    pub(crate) fn apply_traced(
        &self,
        ctx: &mut ForceContext<'_>,
        dt: f32,
        coupling_index: usize,
        trace: &mut CouplingTrace,
        samples: &[(Option<RigidBodyHandle>, Option<[f32; 2]>)],
    ) {
        for (target_index, sample) in samples.iter().copied().enumerate() {
            let capture = trace.has_room();
            let node = self.binding.targets[target_index];
            let mut record = capture.then(|| CouplingTraceRecord {
                binding: Arc::clone(&self.binding),
                coupling_index,
                target_index,
                node,
                sample_position: sample.1,
                evaluation: None,
                applied: CouplingAppliedEffect::MissingBody,
            });
            if let (Some(handle), Some(point)) = sample
                && let Some(body) = ctx.bodies.get_mut(handle)
            {
                let effect = self.evaluate_target(
                    point,
                    body.is_dynamic(),
                    dt,
                    ctx.field_clock.sample_time(),
                );
                let before = capture.then(|| CouplingBodyState::read(body));
                Self::write_effect(body, effect);
                if let Some(record) = &mut record {
                    record.evaluation = Some(CouplingEvaluation {
                        sample_time: ctx.field_clock.sample_time(),
                        effect,
                    });
                    record.applied = if matches!(effect, CouplingEffect::Inert(_)) {
                        CouplingAppliedEffect::Inert
                    } else {
                        CouplingAppliedEffect::Write {
                            before: before.expect("captured state"),
                            after: CouplingBodyState::read(body),
                        }
                    };
                }
            }
            if let Some(record) = record {
                trace.records.push(record);
            }
        }
    }
}

#[cfg(all(test, feature = "engine"))]
#[path = "coupling_trace_tests.rs"]
mod tests;
