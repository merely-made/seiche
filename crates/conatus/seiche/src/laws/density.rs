use std::collections::HashMap;
use std::sync::Mutex;

#[cfg(feature = "engine")]
use rapier2d::prelude::*;
#[cfg(not(feature = "engine"))]
use crate::vector::Vector;

use crate::{Class, Currency, Declared, Force, Kernel, Layout, Metric, NODE_BODY_RADIUS, NodeKey, Observable, State, Term, Topology};
#[cfg(feature = "engine")]
use crate::{ForceContext};

#[cfg(feature = "engine")]
use super::node_positions;

mod grid;
pub use grid::DensityGrid;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DensityDomain {
    pub min: Vector,
    pub side: f32,
}

pub trait DensityMedium: Send + std::fmt::Debug {
    fn begin(
        &mut self,
        domain: DensityDomain,
        particles: &[(Vector, f32)],
        blur: f32,
        background: f32,
    );
    fn advance(&mut self, length: f32);
    fn flow(&self, positions: &[Vector], out: &mut Vec<Vector>);
    fn cell(&self) -> f32;
    fn field_cv(&self) -> f32;
    fn renew(&mut self, particles: &[(Vector, f32)], weight: f32, background: f32);
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DensityFlowState {
    pub domain: DensityDomain,
    pub diffusivity: f32,
    pub spacing: f32,
    pub elapsed: f32,
    pub pass: u32,
    pub converged: bool,
    pub last_substeps: u32,
    pub max_substeps_seen: u32,
    pub capped_ticks: u32,
    pub last_speed: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DensityPass {
    pub pass: u32,
    pub shift: f32,
    pub field_cv: f32,
    pub flow_shift: f32,
    pub residual: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DensityStop {
    Shift(f32),
    FieldCv(f32),
    Cap,
}

#[derive(Debug)]
struct DensityState {
    medium: Box<dyn DensityMedium>,
    flow: Option<DensityFlowState>,
    pass_start: Vec<Vector>,
    flow_moved: Vec<Vector>,
    history: Vec<DensityPass>,
    calm: u32,
}

#[derive(Debug)]
pub struct Density {
    masses: HashMap<NodeKey, f32>,
    state: Mutex<DensityState>,
    pub area_per_mass: f32,
    pub centre: (f32, f32),
    pub initial_blur: f32,
    pub seconds: f32,
    pub cfl: f32,
    pub max_substeps: u32,
    pub background: f32,
    pub stop: DensityStop,
    pub patience: u32,
    pub max_passes: u32,
    pub min_passes: u32,
    pub renew: Option<f32>,
    pub converts: bool,
}

impl Density {
    pub fn new(masses: impl IntoIterator<Item = (NodeKey, f32)>, resolution: usize) -> Self {
        Self::with_medium(masses, Box::new(DensityGrid::new(resolution)))
    }

    pub fn with_medium(
        masses: impl IntoIterator<Item = (NodeKey, f32)>,
        medium: Box<dyn DensityMedium>,
    ) -> Self {
        Self {
            masses: masses.into_iter().collect(),
            state: Mutex::new(DensityState {
                medium,
                flow: None,
                pass_start: Vec::new(),
                flow_moved: Vec::new(),
                history: Vec::new(),
                calm: 0,
            }),
            area_per_mass: 2_500.0,
            centre: (0.0, 0.0),
            initial_blur: 0.25,
            seconds: 1.0,
            cfl: 0.5,
            max_substeps: 64,
            background: 0.05,
            stop: DensityStop::Cap,
            patience: 1,
            max_passes: 1,
            min_passes: 0,
            renew: None,
            converts: false,
        }
    }

    pub fn mass(&self, key: &NodeKey) -> f32 {
        self.masses.get(key).copied().unwrap_or(1.0).max(0.01)
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, DensityState> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn flow_state(&self) -> Option<DensityFlowState> {
        self.lock().flow
    }

    pub fn pass_history(&self) -> Vec<DensityPass> {
        self.lock().history.clone()
    }

    fn begin(&self, state: &mut DensityState, particles: &[(Vector, f32)], pass: u32) {
        let total: f32 = particles.iter().map(|(_, m)| m).sum();
        let side = (total * self.area_per_mass).sqrt();
        let spacing = (self.area_per_mass * total / particles.len() as f32).sqrt();
        let domain = DensityDomain {
            min: Vector::new(self.centre.0 - side / 2.0, self.centre.1 - side / 2.0),
            side,
        };
        let target = 1.0 / self.area_per_mass;
        state.medium.begin(
            domain,
            particles,
            self.initial_blur * spacing,
            self.background * target,
        );
        let carried = state.flow;
        state.flow = Some(DensityFlowState {
            domain,
            diffusivity: 4.6 * side * side / (std::f32::consts::PI.powi(2) * self.seconds.max(0.1)),
            spacing,
            elapsed: 0.0,
            pass,
            converged: false,
            last_substeps: 0,
            max_substeps_seen: carried.map_or(0, |f| f.max_substeps_seen),
            capped_ticks: carried.map_or(0, |f| f.capped_ticks),
            last_speed: 0.0,
        });
        state.pass_start = particles.iter().map(|(p, _)| *p).collect();
        state.flow_moved = vec![Vector::ZERO; particles.len()];
    }

    fn close_pass(&self, state: &mut DensityState, pass: u32, moved: PassMotion) -> bool {
        let field_cv = state.medium.field_cv();
        let before = state.history.last().copied();
        let shift = moved.shift;
        state.history.push(DensityPass {
            pass,
            shift,
            field_cv,
            flow_shift: moved.flow_shift,
            residual: moved.residual,
        });
        let calm = match self.stop {
            DensityStop::Shift(limit) => shift < limit,
            DensityStop::FieldCv(limit) => before.is_some_and(|b| {
                b.pass + 1 == pass && (field_cv - b.field_cv).abs() < limit * b.field_cv
            }),
            DensityStop::Cap => false,
        };
        state.calm = if calm { state.calm + 1 } else { 0 };
        (pass < self.min_passes || state.calm < self.patience.max(1))
            && pass < self.max_passes.max(1)
    }
}

#[derive(Clone, Copy, Debug)]
struct PassMotion {
    shift: f32,
    flow_shift: f32,
    residual: f32,
}

impl PassMotion {
    fn of(positions: &[Vector], state: &DensityState, dynamic: &[bool], spacing: f32) -> Self {
        let (mut shift, mut flow_shift, mut residual, mut n) = (0.0, 0.0, 0.0, 0usize);
        for (i, (p, moves)) in positions.iter().zip(dynamic).enumerate() {
            let (Some(q), true) = (state.pass_start.get(i), *moves) else {
                continue;
            };
            let flow = state.flow_moved.get(i).copied().unwrap_or(Vector::ZERO);
            shift += (*p - *q).length();
            flow_shift += flow.length();
            residual += (*p - *q - flow).length();
            n += 1;
        }
        let scale = 1.0 / (n.max(1) as f32 * spacing.max(1e-3));
        Self {
            shift: shift * scale,
            flow_shift: flow_shift * scale,
            residual: residual * scale,
        }
    }
}

impl Force for Density {
    #[cfg(feature = "engine")]
    fn apply(&self, ctx: &mut ForceContext<'_>, dt: f32) {
        if self.converts {
            super::convert_forces(ctx);
        }
        let nodes = node_positions(ctx);
        if nodes.is_empty() {
            return;
        }
        let dynamic: Vec<bool> = nodes
            .iter()
            .map(|(_, h, _)| ctx.bodies.get(*h).is_some_and(|b| b.is_dynamic()))
            .collect();
        let dragging = dynamic.iter().any(|moves| !moves);
        let mut positions: Vec<Vector> = nodes.iter().map(|(_, _, p)| *p).collect();
        let particles =
            || -> Vec<(Vector, f32)> { nodes.iter().map(|(k, _, p)| (*p, self.mass(k))).collect() };
        let mut state = self.lock();
        match state.flow {
            None => self.begin(&mut state, &particles(), 1),
            Some(flow) if flow.converged => {
                if !dragging {
                    return;
                }
                state.calm = 0;
                self.begin(&mut state, &particles(), 1);
            },
            Some(flow) if flow.elapsed >= self.seconds - 1e-4 => {
                let moved = PassMotion::of(&positions, &state, &dynamic, flow.spacing);
                let current: Vec<(Vector, f32)> = positions
                    .iter()
                    .zip(&nodes)
                    .map(|(p, (k, _, _))| (*p, self.mass(k)))
                    .collect();
                if self.renew.is_some() {
                    let mut next = flow;
                    next.elapsed = 0.0;
                    next.pass = flow.pass + 1;
                    state.flow = Some(next);
                    state.pass_start = positions.clone();
                    state.flow_moved = vec![Vector::ZERO; positions.len()];
                } else {
                    self.begin(&mut state, &current, flow.pass + 1);
                }
                let more = self.close_pass(&mut state, flow.pass, moved);
                if dragging {
                    state.calm = 0;
                    if let Some(next) = state.flow.as_mut() {
                        next.pass = 1;
                    }
                } else if !more {
                    if let Some(spent) = state.flow.as_mut() {
                        spent.converged = true;
                    }
                    return;
                }
            },
            Some(_) => {},
        }
        let mut flow = state.flow.expect("a flow under way");
        let lo = flow.domain.min + Vector::splat(NODE_BODY_RADIUS);
        let hi = flow.domain.min + Vector::splat(flow.domain.side - NODE_BODY_RADIUS);
        let reach = self.cfl * state.medium.cell();
        let d = flow.diffusivity;
        let tick_start = positions.clone();
        let mut velocity = Vec::with_capacity(positions.len());
        let (mut remaining, mut substeps, mut fastest) = (dt, 0u32, 0.0f32);
        while remaining > 1e-7 {
            state.medium.flow(&positions, &mut velocity);
            let speed = velocity
                .iter()
                .zip(&dynamic)
                .filter(|(_, moves)| **moves)
                .map(|(v, _)| v.length() * d)
                .fold(0.0, f32::max);
            fastest = fastest.max(speed);
            substeps += 1;
            let last = substeps >= self.max_substeps.max(1);
            let tau = if last || speed * remaining <= reach {
                remaining
            } else {
                reach / speed
            };
            if last && speed * tau > reach {
                flow.capped_ticks += 1;
            }
            state.medium.advance((d * tau).sqrt());
            for ((p, v), moves) in positions.iter_mut().zip(&velocity).zip(&dynamic) {
                if *moves {
                    *p = (*p + *v * (d * tau)).clamp(lo, hi.max(lo));
                }
            }
            remaining -= tau;
        }
        if state.flow_moved.len() == positions.len() {
            for ((acc, (p, q)), moves) in state
                .flow_moved
                .iter_mut()
                .zip(positions.iter().zip(&tick_start))
                .zip(&dynamic)
            {
                if *moves {
                    *acc += *p - *q;
                }
            }
        }
        if let Some(length) = self.renew {
            let tau = (length * flow.spacing).powi(2) / flow.diffusivity.max(f32::MIN_POSITIVE);
            let current: Vec<(Vector, f32)> = positions
                .iter()
                .zip(&nodes)
                .map(|(p, (k, _, _))| (*p, self.mass(k)))
                .collect();
            let background = self.background / self.area_per_mass;
            state.medium.renew(&current, dt / tau.max(dt), background);
        }
        flow.elapsed += dt;
        flow.last_substeps = substeps;
        flow.max_substeps_seen = flow.max_substeps_seen.max(substeps);
        flow.last_speed = fastest;
        state.flow = Some(flow);
        drop(state);
        for (((_, handle, _), p), moves) in nodes.iter().zip(positions).zip(dynamic) {
            if moves && let Some(body) = ctx.bodies.get_mut(*handle) {
                body.set_translation(p, true);
            }
        }
    }

    fn wants_tick(&self) -> bool {
        self.lock().flow.is_none_or(|flow| !flow.converged)
    }
}

impl Declared for Density {
    fn terms(&self) -> Vec<Term> {
        vec![
            Term::force(
                "density",
                Topology::Medium,
                Kernel::Diffusion,
                Class::K,
                Observable::MassAreaRank,
            )
            .in_metric(Metric::Wasserstein)
            .moving(State::Field, Currency::Kinematic),
        ]
    }

    fn metric(&self, _term: usize, layout: &Layout<'_>) -> Option<Vec<f64>> {
        Some(
            layout
                .nodes
                .iter()
                .map(|(key, _)| f64::from(self.mass(key)))
                .collect(),
        )
    }
}

#[cfg(all(test, feature = "engine"))]
mod tests;
