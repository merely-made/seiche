use std::{
    collections::BTreeMap,
    fmt,
    future::Future,
    num::NonZeroU64,
    pin::Pin,
    sync::{Arc, Mutex},
    task::{Context, Waker},
};

#[cfg(feature = "burn")]
use burn::tensor::{DType, Shape, Tensor};
#[cfg(feature = "burn")]
use burn_wgpu::{CubeTensor, Wgpu};
use bytemuck::Pod;
use cubecl::wgpu::{RuntimeOptions, WgpuDevice, WgpuSetup, init_device};
use cubecl::{client::Client, server::Handle};

#[cfg(feature = "burn")]
pub type ResidentTensor = Tensor<3>;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ReadEpoch(u64);

impl ReadEpoch {
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    pub const fn get(self) -> u64 {
        self.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkBounds {
    pub origin: [i64; 3],
    pub extent: [u32; 3],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirtyRegion {
    pub origin: [u32; 3],
    pub extent: [u32; 3],
}

#[derive(Clone, Copy, Debug)]
pub struct PlanePatch<'a, T> {
    pub element_offset: usize,
    pub values: &'a [T],
}

impl<'a, T> PlanePatch<'a, T> {
    pub const fn new(element_offset: usize, values: &'a [T]) -> Self {
        Self {
            element_offset,
            values,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlaneClass {
    Exact,
    FixedPoint,
    Derived,
    Temporary,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlaneElementType {
    U8,
    U16,
    U32,
    I8,
    I16,
    I32,
    F32,
}

impl PlaneElementType {
    pub const fn byte_width(self) -> usize {
        match self {
            Self::U8 | Self::I8 => 1,
            Self::U16 | Self::I16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
        }
    }
}

mod sealed {
    pub trait Sealed {}

    impl Sealed for u8 {}
    impl Sealed for u16 {}
    impl Sealed for u32 {}
    impl Sealed for i8 {}
    impl Sealed for i16 {}
    impl Sealed for i32 {}
    impl Sealed for f32 {}
}

pub trait ResidentElement: Pod + sealed::Sealed {
    const ELEMENT_TYPE: PlaneElementType;
}

macro_rules! resident_elements {
    ($($ty:ty => $element:ident),+ $(,)?) => {
        $(impl ResidentElement for $ty {
            const ELEMENT_TYPE: PlaneElementType = PlaneElementType::$element;
        })+
    };
}

resident_elements! {
    u8 => U8,
    u16 => U16,
    u32 => U32,
    i8 => I8,
    i16 => I16,
    i32 => I32,
    f32 => F32,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PlaneId(String);

impl PlaneId {
    pub fn new(name: impl Into<String>) -> Result<Self, ResidentChunkError> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(ResidentChunkError::EmptyPlaneId);
        }
        Ok(Self(name))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for PlaneId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlaneLayout {
    pub shape: [usize; 3],
    pub strides: [usize; 3],
    pub element_type: PlaneElementType,
}

impl PlaneLayout {
    fn contiguous<T: ResidentElement>(shape: [usize; 3]) -> Result<Self, ResidentChunkError> {
        if shape.contains(&0) {
            return Err(ResidentChunkError::EmptyShape { shape });
        }
        let yz = shape[1]
            .checked_mul(shape[2])
            .ok_or(ResidentChunkError::ShapeOverflow { shape })?;
        shape[0]
            .checked_mul(yz)
            .and_then(|elements| elements.checked_mul(T::ELEMENT_TYPE.byte_width()))
            .ok_or(ResidentChunkError::ShapeOverflow { shape })?;
        Ok(Self {
            shape,
            strides: [yz, shape[2], 1],
            element_type: T::ELEMENT_TYPE,
        })
    }

    pub fn element_count(self) -> usize {
        self.shape[0] * self.shape[1] * self.shape[2]
    }

    pub fn byte_len(self) -> usize {
        self.element_count() * self.element_type.byte_width()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkStamp {
    pub revision: u64,
    pub valid_read_epoch: ReadEpoch,
}

#[derive(Clone, Debug)]
pub struct BufferIdentity {
    buffer: wgpu::Buffer,
    offset: u64,
    size: u64,
}

impl BufferIdentity {
    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.buffer
    }

    pub const fn offset(&self) -> u64 {
        self.offset
    }

    pub const fn size(&self) -> u64 {
        self.size
    }

    pub fn same_buffer(&self, other: &Self) -> bool {
        self.buffer == other.buffer
    }
}

impl PartialEq for BufferIdentity {
    fn eq(&self, other: &Self) -> bool {
        self.buffer == other.buffer && self.offset == other.offset && self.size == other.size
    }
}

impl Eq for BufferIdentity {}

#[derive(Debug)]
pub struct RawKernelView {
    allocation: BufferIdentity,
    layout: PlaneLayout,
    class: PlaneClass,
    stamp: ChunkStamp,
    _lease: Handle,
}

impl RawKernelView {
    pub fn allocation(&self) -> &BufferIdentity {
        &self.allocation
    }

    pub const fn layout(&self) -> PlaneLayout {
        self.layout
    }

    pub const fn class(&self) -> PlaneClass {
        self.class
    }

    pub const fn stamp(&self) -> ChunkStamp {
        self.stamp
    }

    pub fn lease(&self) -> SpatialLease<'_> {
        SpatialLease {
            buffer: self.allocation.buffer(),
            offset: self.allocation.offset(),
            size: self.allocation.size(),
            shape: self.layout.shape,
            element_type: self.layout.element_type,
            stamp: self.stamp,
        }
    }

    pub fn binding(&self) -> wgpu::BufferBinding<'_> {
        wgpu::BufferBinding {
            buffer: self.allocation.buffer(),
            offset: self.allocation.offset(),
            size: NonZeroU64::new(self.allocation.size().next_multiple_of(4)),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SpatialLease<'a> {
    pub buffer: &'a wgpu::Buffer,
    pub offset: u64,
    pub size: u64,
    pub shape: [usize; 3],
    pub element_type: PlaneElementType,
    pub stamp: ChunkStamp,
}

impl SpatialLease<'_> {
    pub fn byte_len(&self) -> u64 {
        (self.shape[0] * self.shape[1] * self.shape[2] * self.element_type.byte_width()) as u64
    }

    pub fn fits(&self) -> bool {
        self.byte_len() <= self.size
    }
}

#[cfg(feature = "burn")]
#[derive(Clone, Debug)]
pub struct BurnTensorView {
    tensor: ResidentTensor,
    allocation: BufferIdentity,
    layout: PlaneLayout,
    class: PlaneClass,
    stamp: ChunkStamp,
}

#[cfg(feature = "burn")]
impl BurnTensorView {
    pub fn tensor(&self) -> &ResidentTensor {
        &self.tensor
    }

    pub fn into_tensor(self) -> ResidentTensor {
        self.tensor
    }

    pub fn allocation(&self) -> &BufferIdentity {
        &self.allocation
    }

    pub const fn layout(&self) -> PlaneLayout {
        self.layout
    }

    pub const fn class(&self) -> PlaneClass {
        self.class
    }

    pub const fn stamp(&self) -> ChunkStamp {
        self.stamp
    }
}

#[derive(Clone)]
pub struct ResidentClient {
    compute: Client,
    device: WgpuDevice,
    wgpu_device: Option<wgpu::Device>,
    queue: Option<wgpu::Queue>,
    orphans: Arc<Mutex<Vec<Orphan>>>,
}

pub type Orphan = Pin<Box<dyn Future<Output = ()> + Send>>;

impl fmt::Debug for ResidentClient {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ResidentClient")
            .field("device", &self.device)
            .finish_non_exhaustive()
    }
}

#[derive(Debug)]
struct ResidentPlane {
    handle: Handle,
    layout: PlaneLayout,
    class: PlaneClass,
}

#[derive(Debug)]
pub struct ResidentChunk<I> {
    client: ResidentClient,
    identity: I,
    bounds: ChunkBounds,
    stamp: ChunkStamp,
    dirty_regions: Vec<DirtyRegion>,
    planes: BTreeMap<PlaneId, ResidentPlane>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResidentChunkError {
    EmptyPlaneId,
    EmptyShape {
        shape: [usize; 3],
    },
    ShapeOverflow {
        shape: [usize; 3],
    },
    DuplicatePlane(PlaneId),
    UnknownPlane(PlaneId),
    ElementCount {
        plane: PlaneId,
        expected: usize,
        actual: usize,
    },
    BurnElementType {
        plane: PlaneId,
        actual: PlaneElementType,
    },
    StaleStamp {
        expected: ChunkStamp,
        actual: ChunkStamp,
    },
    NonAdvancingStamp {
        previous: ChunkStamp,
        committed: ChunkStamp,
    },
    DirtyRegionOutOfBounds {
        region: DirtyRegion,
        chunk_extent: [u32; 3],
    },
    WrongIdentity,
    WrongQueue,
    EmptyBundle,
    EmptyPatchBatch {
        plane: PlaneId,
    },
    OverlappingPatches {
        plane: PlaneId,
        first_index: usize,
        second_index: usize,
    },
    PatchElementType {
        plane: PlaneId,
        expected: PlaneElementType,
        actual: PlaneElementType,
    },
    PatchRangeOverflow {
        plane: PlaneId,
    },
    PatchRange {
        plane: PlaneId,
        byte_offset: usize,
        byte_len: usize,
        plane_byte_len: usize,
    },
    UnalignedPatch {
        plane: PlaneId,
        byte_offset: usize,
        byte_len: usize,
        required_alignment: usize,
    },
    Resource(String),
}

#[path = "chunk/bundle.rs"]
mod bundle;
pub use bundle::{PlaneWrite, Publication};

#[path = "chunk/publication.rs"]
mod publication;

#[path = "chunk/client.rs"]
mod client;

#[path = "chunk/errors.rs"]
mod errors;
