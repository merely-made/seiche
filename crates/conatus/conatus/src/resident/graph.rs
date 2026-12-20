use cubecl::bytes::Bytes;
use cubecl::client::Client;
use cubecl::prelude::*;
use cubecl::server::Handle;

use super::exclusion::ExclusionParams;
use super::{
    ChunkStamp, PlaneElementType, ReadEpoch, ResidentClient, SpatialLease, kernels as law,
};

mod kernels;
mod reads;
mod springs;
mod step;

pub use reads::Pending;

pub const SLOT_ALIVE: u32 = 1;
pub const SLOT_PINNED: u32 = 2;

const MIN_CAPACITY: usize = 64;
const CELL_SLACK: f32 = 1.03;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SlotId {
    pub index: u32,
    pub generation: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GraphParams {
    pub dt: f32,
    pub damping: f32,
    pub spring_k: f32,
    pub rest_length: f32,
    pub centering: f32,
    pub exclusion: ExclusionParams,
}

impl Default for GraphParams {
    fn default() -> Self {
        Self {
            dt: 1.0 / 60.0,
            damping: 0.85,
            spring_k: 0.08,
            rest_length: 30.0,
            centering: 0.05,
            exclusion: ExclusionParams {
                strength: 220_000.0,
                cutoff: 1_000.0,
                min_distance: 8.0,
            },
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum GraphError {
    StaleSlot(SlotId),
    SpringPair { pair: usize, slot: SlotId },
    NotFinite,
    Device(String),
    Length { expected: usize, actual: usize },
}

impl std::fmt::Display for GraphError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::StaleSlot(slot) => write!(
                formatter,
                "slot {} generation {} is not live",
                slot.index, slot.generation
            ),
            Self::SpringPair { pair, slot } => write!(
                formatter,
                "spring pair {pair} names dead slot {} generation {}",
                slot.index, slot.generation
            ),
            Self::NotFinite => write!(formatter, "a position, target or weight was not finite"),
            Self::Device(error) => write!(formatter, "graph device read failed: {error}"),
            Self::Length { expected, actual } => {
                write!(
                    formatter,
                    "graph readback held {actual} bytes for {expected}"
                )
            },
        }
    }
}

impl std::error::Error for GraphError {}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GraphStats {
    pub uploaded_bytes: u64,
    pub read_bytes: u64,
}

#[derive(Debug)]
pub struct GraphLease<'a> {
    pub lease: SpatialLease<'a>,
    pub allocation_epoch: u64,
    pub slots: u32,
}

type Resolved = (wgpu::Buffer, u64, u64);

struct Buffers {
    positions: Handle,
    velocities: Handle,
    forces: Handle,
    flags: Handle,
    generations: Handle,
    pin_targets: Handle,
    offsets: Handle,
    edge_ids: Handle,
    edge_weights: Handle,
    counts: Handle,
    cursors: Handle,
    sorted: Handle,
    settle: Handle,
    pick_scratch: Handle,
    pick_distances: Handle,
    pick_out: Handle,
    positions_range: Resolved,
    flags_range: Resolved,
}

#[derive(Clone, Copy)]
enum Buf {
    Positions,
    Velocities,
    Flags,
    Generations,
    PinTargets,
    Offsets,
}

pub struct ResidentGraph {
    resident: ResidentClient,
    client: Client,
    params: GraphParams,
    capacity: usize,
    table: usize,
    used: u32,
    live: u32,
    free: Vec<u32>,
    generations: Vec<u32>,
    flags: Vec<u32>,
    pins: Vec<[f32; 4]>,
    bufs: Buffers,
    epoch: u64,
    revision: u64,
    springs: springs::Springs,
    stats: GraphStats,
}

fn zeros(bytes: usize) -> Vec<u8> {
    vec![0u8; bytes]
}

fn resolve(client: &Client, handle: &Handle) -> Resolved {
    let managed = client
        .get_resource::<cubecl::wgpu::WgpuServer<cubecl::wgpu::AutoCompiler>>(handle.clone())
        .expect("resident allocation");
    let resource = managed.resource();
    (resource.buffer.clone(), resource.offset, resource.size)
}

fn groups(count: u32) -> CubeCount {
    CubeCount::Static(count.div_ceil(law::CUBE_DIM).max(1), 1, 1)
}

fn table_for(capacity: usize) -> usize {
    (2 * capacity).next_power_of_two().max(256)
}

impl Buffers {
    fn new(client: &Client, capacity: usize) -> Self {
        let table = table_for(capacity);
        let state = |bytes: usize| client.create_from_slice(&zeros(bytes));
        let positions = state(capacity * 16);
        let flags = state(capacity * 4);
        Self {
            positions_range: resolve(client, &positions),
            flags_range: resolve(client, &flags),
            positions,
            velocities: state(capacity * 16),
            forces: state(capacity * 16),
            flags,
            generations: state(capacity * 4),
            pin_targets: state(capacity * 16),
            offsets: state((capacity + 1) * 4),
            edge_ids: state(12),
            edge_weights: state(4),
            counts: client.empty((table + 1) * 4),
            cursors: client.empty(table * 4),
            sorted: client.empty(capacity * 16),
            settle: state(4),
            pick_scratch: state(8),
            pick_distances: client.empty(capacity * 4),
            pick_out: state(8),
        }
    }
}

impl std::fmt::Debug for ResidentGraph {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ResidentGraph")
            .field("capacity", &self.capacity)
            .field("slots", &self.used)
            .field("live", &self.live)
            .field("epoch", &self.epoch)
            .field("revision", &self.revision)
            .finish_non_exhaustive()
    }
}

impl ResidentGraph {
    pub fn new(client: &ResidentClient, capacity: usize, params: GraphParams) -> Self {
        let capacity = capacity.max(MIN_CAPACITY);
        let compute = client.compute_client().clone();
        Self {
            resident: client.clone(),
            bufs: Buffers::new(&compute, capacity),
            client: compute,
            params,
            capacity,
            table: table_for(capacity),
            used: 0,
            live: 0,
            free: Vec::new(),
            generations: vec![0; capacity],
            flags: vec![0; capacity],
            pins: vec![[0.0; 4]; capacity],
            epoch: 0,
            revision: 0,
            springs: springs::Springs::new(capacity),
            stats: GraphStats::default(),
        }
    }

    pub fn params(&self) -> GraphParams {
        self.params
    }

    pub fn set_params(&mut self, params: GraphParams) {
        self.params = params;
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn len(&self) -> usize {
        self.live as usize
    }

    pub fn is_empty(&self) -> bool {
        self.live == 0
    }

    pub fn slots(&self) -> u32 {
        self.used
    }

    pub fn allocation_epoch(&self) -> u64 {
        self.epoch
    }

    pub fn revision(&self) -> u64 {
        self.revision
    }

    pub fn stats(&self) -> GraphStats {
        self.stats
    }

    pub fn is_live(&self, slot: SlotId) -> bool {
        let i = slot.index as usize;
        i < self.used as usize
            && self.generations[i] == slot.generation
            && self.flags[i] & SLOT_ALIVE != 0
    }

    fn check(&self, slot: SlotId) -> Result<(), GraphError> {
        if self.is_live(slot) {
            Ok(())
        } else {
            Err(GraphError::StaleSlot(slot))
        }
    }

    pub fn slot_at(&self, index: u32) -> Option<SlotId> {
        let i = index as usize;
        (i < self.used as usize && self.flags[i] & SLOT_ALIVE != 0).then(|| SlotId {
            index,
            generation: self.generations[i],
        })
    }

    fn put(&mut self, buf: Buf, first: usize, data: &[u8]) {
        let (handle, unit, total) = match buf {
            Buf::Positions => (&self.bufs.positions, 16, self.capacity * 16),
            Buf::Velocities => (&self.bufs.velocities, 16, self.capacity * 16),
            Buf::Flags => (&self.bufs.flags, 4, self.capacity * 4),
            Buf::Generations => (&self.bufs.generations, 4, self.capacity * 4),
            Buf::PinTargets => (&self.bufs.pin_targets, 16, self.capacity * 16),
            Buf::Offsets => (&self.bufs.offsets, 4, (self.capacity + 1) * 4),
        };
        let start = first * unit;
        let slice = handle
            .clone()
            .offset_start(start as u64)
            .offset_end((total - start - data.len()) as u64);
        self.stats.uploaded_bytes += data.len() as u64;
        self.client
            .write(&slice, Bytes::from_bytes_vec(data.to_vec()));
    }

    pub fn insert(&mut self, position: [f32; 4]) -> Result<SlotId, GraphError> {
        Ok(self.insert_many(&[position])?.remove(0))
    }

    pub fn insert_many(&mut self, positions: &[[f32; 4]]) -> Result<Vec<SlotId>, GraphError> {
        if positions.iter().flatten().any(|v| !v.is_finite()) {
            return Err(GraphError::NotFinite);
        }
        let fresh = positions.len().saturating_sub(self.free.len());
        let wanted = self.used as usize + fresh;
        if wanted > self.capacity {
            self.grow((self.capacity * 2).max(wanted.next_power_of_two()));
        }
        let mut slots = Vec::with_capacity(positions.len());
        for _ in positions {
            let index = self.free.pop().unwrap_or_else(|| {
                self.used += 1;
                self.used - 1
            });
            self.flags[index as usize] = SLOT_ALIVE;
            slots.push(SlotId {
                index,
                generation: self.generations[index as usize],
            });
        }
        self.live += slots.len() as u32;
        let mut from = 0;
        while from < slots.len() {
            let mut to = from + 1;
            while to < slots.len() && slots[to].index == slots[to - 1].index + 1 {
                to += 1;
            }
            let first = slots[from].index as usize;
            let run = to - from;
            self.put(
                Buf::Positions,
                first,
                bytemuck::cast_slice(&positions[from..to]),
            );
            self.put(Buf::Velocities, first, &zeros(run * 16));
            let flags = self.flags[first..first + run].to_vec();
            self.put(Buf::Flags, first, bytemuck::cast_slice(&flags));
            let generations = self.generations[first..first + run].to_vec();
            self.put(Buf::Generations, first, bytemuck::cast_slice(&generations));
            from = to;
        }
        self.revision += 1;
        Ok(slots)
    }

    pub fn remove(&mut self, slot: SlotId) -> Result<(), GraphError> {
        self.check(slot)?;
        let i = slot.index as usize;
        self.flags[i] = 0;
        self.generations[i] = self.generations[i].wrapping_add(1);
        self.free.push(slot.index);
        self.live -= 1;
        let flags = self.flags[i];
        self.put(Buf::Flags, i, bytemuck::bytes_of(&flags));
        let generation = self.generations[i];
        self.put(Buf::Generations, i, bytemuck::bytes_of(&generation));
        self.revision += 1;
        Ok(())
    }

    pub fn pin(&mut self, slot: SlotId, target: [f32; 3]) -> Result<(), GraphError> {
        self.check(slot)?;
        if !target.iter().all(|v| v.is_finite()) {
            return Err(GraphError::NotFinite);
        }
        let i = slot.index as usize;
        let held = [target[0], target[1], target[2], 1.0];
        self.pins[i] = held;
        self.put(Buf::PinTargets, i, bytemuck::bytes_of(&held));
        if self.flags[i] & SLOT_PINNED == 0 {
            self.flags[i] |= SLOT_PINNED;
            let flags = self.flags[i];
            self.put(Buf::Flags, i, bytemuck::bytes_of(&flags));
        }
        self.revision += 1;
        Ok(())
    }

    pub fn unpin(&mut self, slot: SlotId) -> Result<(), GraphError> {
        self.check(slot)?;
        let i = slot.index as usize;
        if self.flags[i] & SLOT_PINNED != 0 {
            self.flags[i] &= !SLOT_PINNED;
            let flags = self.flags[i];
            self.put(Buf::Flags, i, bytemuck::bytes_of(&flags));
            self.revision += 1;
        }
        Ok(())
    }

    fn grow(&mut self, capacity: usize) {
        let old = std::mem::replace(&mut self.bufs, Buffers::new(&self.client, capacity));
        let used = self.used;
        let copy = |from: &Handle, to: &Handle| unsafe {
            kernels::copy_f32::launch_unchecked(
                &self.client,
                groups(used * 4),
                CubeDim::new_1d(law::CUBE_DIM),
                BufferArg::from_raw_parts(from.clone(), used as usize * 4),
                BufferArg::from_raw_parts(to.clone(), used as usize * 4),
                used * 4,
            );
        };
        if used > 0 {
            copy(&old.positions, &self.bufs.positions);
            copy(&old.velocities, &self.bufs.velocities);
        }
        self.capacity = capacity;
        self.table = table_for(capacity);
        self.generations.resize(capacity, 0);
        self.flags.resize(capacity, 0);
        self.epoch += 1;
        self.bufs.positions_range = resolve(&self.client, &self.bufs.positions);
        self.bufs.flags_range = resolve(&self.client, &self.bufs.flags);
        let flags = self.flags.clone();
        let generations = self.generations.clone();
        self.put(Buf::Flags, 0, bytemuck::cast_slice(&flags));
        self.put(Buf::Generations, 0, bytemuck::cast_slice(&generations));
        self.pins.resize(capacity, [0.0; 4]);
        let pins = self.pins.clone();
        self.put(Buf::PinTargets, 0, bytemuck::cast_slice(&pins));
        self.springs.resize(capacity);
        self.upload_springs();
    }

    pub fn flush(&self) -> Result<(), GraphError> {
        self.client
            .flush()
            .map_err(|error| GraphError::Device(error.to_string()))
    }

    pub fn positions_lease(&self) -> GraphLease<'_> {
        self.lease(&self.bufs.positions_range, 4, PlaneElementType::F32)
    }

    pub fn flags_lease(&self) -> GraphLease<'_> {
        self.lease(&self.bufs.flags_range, 1, PlaneElementType::U32)
    }

    fn lease<'a>(
        &'a self,
        range: &'a Resolved,
        width: usize,
        element: PlaneElementType,
    ) -> GraphLease<'a> {
        GraphLease {
            lease: SpatialLease {
                buffer: &range.0,
                offset: range.1,
                size: range.2,
                shape: [self.used as usize, width, 1],
                element_type: element,
                stamp: ChunkStamp {
                    revision: self.revision,
                    valid_read_epoch: ReadEpoch::new(self.revision),
                },
            },
            allocation_epoch: self.epoch,
            slots: self.used,
        }
    }
}
