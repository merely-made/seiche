use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};

use cubecl::client::Client;
use cubecl::prelude::*;
use cubecl::server::ServerError;

use super::binning::{self, Grid};
use super::{ResidentClient, kernels};

pub const DEFAULT_CELL_THRESHOLD: usize = 4_096;

const MAX_CELLS_PER_BODY: usize = 4;

const CELL_SLACK: f32 = 1.0 + 1e-4;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExclusionParams {
    pub strength: f32,
    pub cutoff: f32,
    pub min_distance: f32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExclusionError {
    Readback(String),
    Length { expected: usize, actual: usize },
}

impl std::fmt::Display for ExclusionError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Readback(error) => write!(formatter, "exclusion readback failed: {error}"),
            Self::Length { expected, actual } => write!(
                formatter,
                "exclusion readback held {actual} bytes for {expected} expected"
            ),
        }
    }
}

impl std::error::Error for ExclusionError {}

type Readback =
    Pin<Box<dyn Future<Output = Result<Vec<cubecl::bytes::Bytes>, ServerError>> + Send>>;

pub struct Exclusion {
    resident: ResidentClient,
    client: Client,
    dispatches: u64,
    cell_dispatches: u64,
    cell_threshold: usize,
}

impl std::fmt::Debug for Exclusion {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Exclusion")
            .field("dispatches", &self.dispatches)
            .field("cell_dispatches", &self.cell_dispatches)
            .field("cell_threshold", &self.cell_threshold)
            .finish_non_exhaustive()
    }
}

impl Exclusion {
    pub fn new(client: &ResidentClient) -> Self {
        Self {
            resident: client.clone(),
            client: client.compute_client().clone(),
            dispatches: 0,
            cell_dispatches: 0,
            cell_threshold: DEFAULT_CELL_THRESHOLD,
        }
    }

    pub fn dispatches(&self) -> u64 {
        self.dispatches
    }

    pub fn cell_dispatches(&self) -> u64 {
        self.cell_dispatches
    }

    pub fn cell_threshold(&self) -> usize {
        self.cell_threshold
    }

    pub fn set_cell_threshold(&mut self, threshold: usize) {
        self.cell_threshold = threshold;
    }

    fn grid(&self, positions: &[[f32; 4]], cutoff: f32) -> Option<Grid> {
        let n = positions.len();
        if n < self.cell_threshold || !(cutoff.is_finite() && cutoff > 0.0) {
            return None;
        }
        let (mut lo, mut hi) = ([f32::INFINITY; 2], [f32::NEG_INFINITY; 2]);
        for p in positions {
            if !(p[0].is_finite() && p[1].is_finite()) {
                return None;
            }
            lo = [lo[0].min(p[0]), lo[1].min(p[1])];
            hi = [hi[0].max(p[0]), hi[1].max(p[1])];
        }
        let inv_cell = 1.0 / (cutoff * CELL_SLACK);
        let width = ((hi[0] - lo[0]) * inv_cell).floor() as usize + 1;
        let height = ((hi[1] - lo[1]) * inv_cell).floor() as usize + 1;
        let cells = width.checked_mul(height)?;
        if cells > MAX_CELLS_PER_BODY * n.max(256) {
            return None;
        }
        Some(Grid {
            origin: lo,
            inv_cell,
            width: width as u32,
            height: height as u32,
        })
    }

    pub fn submit(&mut self, positions: &[[f32; 4]], params: ExclusionParams) -> PendingExclusion {
        let n = positions.len();
        self.resident.poll_device();
        if n == 0 {
            return PendingExclusion {
                n,
                device: None,
                cells: false,
                state: State::Ready(Vec::new()),
            };
        }
        let bytes = n * 16;
        let input = self
            .client
            .create_from_slice(bytemuck::cast_slice(positions));
        let output = self.client.empty(bytes);
        let cubes = (n as u32).div_ceil(kernels::CUBE_DIM);
        let grid = self.grid(positions, params.cutoff);
        match grid {
            Some(grid) => {
                let (starts, sorted) = binning::bin(&self.client, &input, n, grid);
                unsafe {
                    kernels::exclude_cells::launch_unchecked(
                        &self.client,
                        CubeCount::Static(cubes, 1, 1),
                        CubeDim::new_1d(kernels::CUBE_DIM),
                        BufferArg::from_raw_parts(input, n * 4),
                        BufferArg::from_raw_parts(sorted, n * 4),
                        BufferArg::from_raw_parts(starts, grid.cells() + 1),
                        BufferArg::from_raw_parts(output.clone(), n * 4),
                        n as u32,
                        grid.origin[0],
                        grid.origin[1],
                        grid.inv_cell,
                        grid.width,
                        grid.height,
                        params.strength,
                        params.cutoff * params.cutoff,
                        params.min_distance,
                    );
                }
                self.cell_dispatches += 1;
            },
            None => unsafe {
                kernels::exclude::launch_unchecked(
                    &self.client,
                    CubeCount::Static(cubes, 1, 1),
                    CubeDim::new_1d(kernels::CUBE_DIM),
                    BufferArg::from_raw_parts(input, n * 4),
                    BufferArg::from_raw_parts(output.clone(), n * 4),
                    n as u32,
                    params.strength,
                    params.cutoff * params.cutoff,
                    params.min_distance,
                    (kernels::CUBE_DIM * kernels::STRIDE) as usize,
                );
            },
        }
        self.dispatches += 1;
        let client = self.client.clone();
        let mut pending = PendingExclusion {
            n,
            device: Some(self.resident.clone()),
            cells: grid.is_some(),
            state: State::Reading(Box::pin(
                async move { client.read_async(vec![output]).await },
            )),
        };
        if let Some(result) = pending.try_take() {
            pending.state = match result {
                Ok(forces) => State::Ready(forces),
                Err(error) => State::Failed(error),
            };
        }
        pending
    }
}

impl Drop for PendingExclusion {
    fn drop(&mut self) {
        if let (State::Reading(_), Some(device)) = (&self.state, &self.device)
            && let State::Reading(read) = std::mem::replace(&mut self.state, State::Taken)
        {
            device.adopt(Box::pin(async move {
                let _ = read.await;
            }));
        }
    }
}

enum State {
    Reading(Readback),
    Ready(Vec<[f32; 4]>),
    Failed(ExclusionError),
    Taken,
}

pub struct PendingExclusion {
    n: usize,
    device: Option<ResidentClient>,
    cells: bool,
    state: State,
}

impl PendingExclusion {
    pub fn len(&self) -> usize {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    pub fn used_cells(&self) -> bool {
        self.cells
    }

    pub fn try_take(&mut self) -> Option<Result<Vec<[f32; 4]>, ExclusionError>> {
        if let State::Reading(read) = &mut self.state {
            if let Some(device) = &self.device {
                device.poll_device();
            }
            let mut context = Context::from_waker(Waker::noop());
            match read.as_mut().poll(&mut context) {
                Poll::Pending => return None,
                Poll::Ready(Err(error)) => {
                    self.state = State::Taken;
                    return Some(Err(ExclusionError::Readback(error.to_string())));
                },
                Poll::Ready(Ok(mut bytes)) => {
                    let bytes = bytes.remove(0);
                    let expected = self.n * 16;
                    if bytes.len() < expected {
                        self.state = State::Taken;
                        return Some(Err(ExclusionError::Length {
                            expected,
                            actual: bytes.len(),
                        }));
                    }
                    self.state = State::Ready(bytemuck::cast_slice(&bytes[..expected]).to_vec());
                },
            }
        }
        match std::mem::replace(&mut self.state, State::Taken) {
            State::Ready(forces) => Some(Ok(forces)),
            State::Failed(error) => Some(Err(error)),
            other => {
                self.state = other;
                None
            },
        }
    }

    #[cfg(not(target_family = "wasm"))]
    pub fn wait(mut self) -> Result<Vec<[f32; 4]>, ExclusionError> {
        loop {
            if let Some(result) = self.try_take() {
                return result;
            }
            std::thread::yield_now();
        }
    }
}
