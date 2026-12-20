use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

pub use conatus::resident::{DEFAULT_CELL_THRESHOLD, ResidentClient};
use conatus::resident::{Exclusion, ExclusionParams, PendingExclusion};

use crate::{
    DEFAULT_GPU_REPULSION_THRESHOLD, DEFAULT_MAX_STALE_STEPS, LaggedRepulsion, RepulsionForces,
    RepulsionRequest, RepulsionSolverError, Simulation,
};

#[derive(Clone, Debug)]
pub struct PhysicsDevice {
    client: ResidentClient,
    features: Option<DeviceFeatures>,
    cell_threshold: usize,
    threshold: usize,
    max_stale_steps: u32,
    counts: Arc<DeviceCounts>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceFeatures {
    pub adapter: wgpu::Features,
    pub device: wgpu::Features,
}

impl DeviceFeatures {
    pub fn lacks_adapter_timestamps(&self) -> bool {
        let timestamps = wgpu::Features::TIMESTAMP_QUERY;
        self.adapter.contains(timestamps) && !self.device.contains(timestamps)
    }
}

#[derive(Debug, Default)]
struct DeviceCounts {
    submissions: AtomicU64,
    answers: AtomicU64,
    cell_submissions: AtomicU64,
}

impl PhysicsDevice {
    pub fn new(client: ResidentClient) -> Self {
        Self {
            client,
            features: None,
            cell_threshold: DEFAULT_CELL_THRESHOLD,
            threshold: DEFAULT_GPU_REPULSION_THRESHOLD,
            max_stale_steps: DEFAULT_MAX_STALE_STEPS,
            counts: Arc::default(),
        }
    }

    pub fn from_wgpu(
        instance: wgpu::Instance,
        adapter: wgpu::Adapter,
        device: wgpu::Device,
        queue: wgpu::Queue,
    ) -> Self {
        let features = DeviceFeatures {
            adapter: adapter.features(),
            device: device.features(),
        };
        Self {
            features: Some(features),
            ..Self::new(ResidentClient::from_wgpu(instance, adapter, device, queue))
        }
    }

    pub fn features(&self) -> Option<DeviceFeatures> {
        self.features
    }

    pub fn with_cell_threshold(mut self, threshold: usize) -> Self {
        self.cell_threshold = threshold;
        self
    }

    pub fn with_threshold(mut self, threshold: usize) -> Self {
        self.threshold = threshold;
        self
    }

    pub fn with_max_stale_steps(mut self, steps: u32) -> Self {
        self.max_stale_steps = steps.max(1);
        self
    }

    pub fn threshold(&self) -> usize {
        self.threshold
    }

    pub fn max_stale_steps(&self) -> u32 {
        self.max_stale_steps
    }

    pub fn client(&self) -> &ResidentClient {
        &self.client
    }

    pub fn repulsion(&self) -> DeviceRepulsion {
        let mut lane = Exclusion::new(&self.client);
        lane.set_cell_threshold(self.cell_threshold);
        DeviceRepulsion {
            lane,
            pending: VecDeque::new(),
            counts: self.counts.clone(),
        }
    }

    pub fn install(&self, sim: &mut Simulation) {
        sim.set_lagged_repulsion(
            Some(Box::new(self.repulsion())),
            self.threshold,
            self.max_stale_steps,
        );
    }

    pub fn submissions(&self) -> u64 {
        self.counts.submissions.load(Ordering::Relaxed)
    }

    pub fn answers(&self) -> u64 {
        self.counts.answers.load(Ordering::Relaxed)
    }

    pub fn cell_submissions(&self) -> u64 {
        self.counts.cell_submissions.load(Ordering::Relaxed)
    }
}

pub struct DeviceRepulsion {
    lane: Exclusion,
    pending: VecDeque<PendingExclusion>,
    counts: Arc<DeviceCounts>,
}

impl LaggedRepulsion for DeviceRepulsion {
    fn submit(
        &mut self,
        xs: &[f32],
        ys: &[f32],
        request: RepulsionRequest,
    ) -> Result<(), RepulsionSolverError> {
        let positions: Vec<[f32; 4]> = xs.iter().zip(ys).map(|(&x, &y)| [x, y, 0.0, 0.0]).collect();
        let pending = self.lane.submit(
            &positions,
            ExclusionParams {
                strength: request.strength,
                cutoff: request.cutoff,
                min_distance: request.min_distance,
            },
        );
        self.counts.submissions.fetch_add(1, Ordering::Relaxed);
        if pending.used_cells() {
            self.counts.cell_submissions.fetch_add(1, Ordering::Relaxed);
        }
        self.pending.push_back(pending);
        Ok(())
    }

    fn poll(&mut self) -> Option<Result<RepulsionForces, RepulsionSolverError>> {
        let pending = self.pending.front_mut()?;
        let n = pending.len();
        let result = pending.try_take()?;
        self.pending.pop_front();
        self.counts.answers.fetch_add(1, Ordering::Relaxed);
        Some(
            result
                .map_err(|error| RepulsionSolverError::Backend(error.to_string()))
                .and_then(|forces| {
                    RepulsionForces::new(
                        n,
                        forces.iter().map(|f| f[0]).collect(),
                        forces.iter().map(|f| f[1]).collect(),
                    )
                }),
        )
    }

    fn in_flight(&self) -> usize {
        self.pending.len()
    }
}
