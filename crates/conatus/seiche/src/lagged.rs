use std::collections::VecDeque;

use rapier2d::prelude::RigidBodyHandle;

use crate::{RepulsionForces, RepulsionRequest, RepulsionSolver, RepulsionSolverError};

pub trait LaggedRepulsion: Send {
    fn submit(
        &mut self,
        xs: &[f32],
        ys: &[f32],
        request: RepulsionRequest,
    ) -> Result<(), RepulsionSolverError>;

    fn poll(&mut self) -> Option<Result<RepulsionForces, RepulsionSolverError>>;

    fn in_flight(&self) -> usize;
}

pub const DEFAULT_MAX_STALE_STEPS: u32 = 1;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LaggedStats {
    pub device_steps: u64,
    pub cpu_steps: u64,
    pub submissions: u64,
    pub failures: u64,
    pub mismatched: u64,
    pub waiting: u64,
    pub stale: u64,
    pub last_age: u64,
}

struct Answer {
    handles: Vec<RigidBodyHandle>,
    step: u64,
    forces: RepulsionForces,
}

pub struct LaggedLane {
    solver: Box<dyn LaggedRepulsion>,
    max_stale_steps: u32,
    submitted: VecDeque<(Vec<RigidBodyHandle>, u64)>,
    latest: Option<Answer>,
    stats: LaggedStats,
}

impl LaggedLane {
    pub fn new(solver: Box<dyn LaggedRepulsion>, max_stale_steps: u32) -> Self {
        Self {
            solver,
            max_stale_steps: max_stale_steps.max(1),
            submitted: VecDeque::new(),
            latest: None,
            stats: LaggedStats::default(),
        }
    }

    pub fn max_stale_steps(&self) -> u32 {
        self.max_stale_steps
    }

    pub fn stats(&self) -> LaggedStats {
        self.stats
    }

    pub fn step(
        &mut self,
        now: u64,
        handles: &[RigidBodyHandle],
        xs: &[f32],
        ys: &[f32],
        request: RepulsionRequest,
    ) -> Option<&RepulsionForces> {
        while let Some(answer) = self.solver.poll() {
            let submitted = self.submitted.pop_front();
            match (answer, submitted) {
                (Ok(forces), Some((handles, step))) => {
                    self.latest = Some(Answer {
                        handles,
                        step,
                        forces,
                    });
                },
                (Ok(_), None) => {},
                (Err(error), _) => {
                    self.stats.failures += 1;
                    tracing::warn!(?error, "lagged repulsion failed; the CPU law covers");
                },
            }
        }
        while self.submitted.len() > self.solver.in_flight() {
            self.submitted.pop_front();
        }
        if self.solver.in_flight() < self.max_stale_steps as usize {
            match self.solver.submit(xs, ys, request) {
                Ok(()) => {
                    self.stats.submissions += 1;
                    self.submitted.push_back((handles.to_vec(), now));
                },
                Err(error) => {
                    self.stats.failures += 1;
                    tracing::warn!(?error, "lagged repulsion refused a submission");
                },
            }
        }
        let usable = match &self.latest {
            Some(answer) if answer.handles.as_slice() != handles => {
                self.stats.mismatched += 1;
                self.latest = None;
                false
            },
            Some(answer) => {
                self.stats.last_age = now.saturating_sub(answer.step);
                let fresh = self.stats.last_age <= u64::from(self.max_stale_steps);
                if !fresh {
                    self.stats.stale += 1;
                }
                fresh
            },
            None => {
                self.stats.waiting += 1;
                false
            },
        };
        if usable {
            self.stats.device_steps += 1;
            self.latest.as_ref().map(|answer| &answer.forces)
        } else {
            self.stats.cpu_steps += 1;
            None
        }
    }
}

pub enum RepulsionRoute {
    Sync(RepulsionSolver),
    Lagged(LaggedLane),
}

pub struct Repulsion {
    pub route: RepulsionRoute,
    pub threshold: usize,
}

impl Repulsion {
    pub fn stats(&self) -> Option<LaggedStats> {
        match &self.route {
            RepulsionRoute::Lagged(lane) => Some(lane.stats()),
            RepulsionRoute::Sync(_) => None,
        }
    }
}
