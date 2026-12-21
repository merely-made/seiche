#[cfg(feature = "bodies")]
mod body;
#[cfg(feature = "bodies")]
mod clock;
#[cfg(feature = "bodies")]
mod command;
#[cfg(feature = "bodies")]
mod engine;
#[cfg(feature = "bodies")]
mod joint;
#[cfg(feature = "resident")]
pub mod resident;
#[cfg(feature = "bodies")]
mod schedule;
#[cfg(feature = "bodies")]
mod world;

#[cfg(feature = "bodies")]
pub use body::{
    BodyDesc, BodyId, BodyKind, BodyState, CharacterAutostep, CharacterCollision, CharacterConfig,
    CharacterMove, ColliderDesc, ColliderId, ColliderShape, CollisionLayers, MassProperties,
    Material, ShapeId, SpatialFilter, Transform, Velocity, VoxelChange,
};
#[cfg(feature = "bodies")]
pub use clock::{ClockAdvance, ClockError, FixedClock};
#[cfg(feature = "bodies")]
pub use command::{BodyCommand, CommandEffect, CommandId, CommandResult};
#[cfg(feature = "bodies")]
pub use engine::{Engine, EngineConfig, EngineConfigError, EngineError, FrameUpdate};
#[cfg(feature = "bodies")]
pub use joint::{JointDesc, JointId, JointKind};
#[cfg(feature = "bodies")]
pub use nisus::{
    VoxelAddress, VoxelCellChange, VoxelCellEdit, VoxelChunk, VoxelChunkError, VoxelEdit,
    VoxelPatch, VoxelRegion, split_voxel_address,
};
#[cfg(feature = "bodies")]
pub use schedule::{Phase, Resources, SystemContext, SystemError};
#[cfg(feature = "bodies")]
pub use world::{
    BodyError, BodyWorld, Consequences, Coverage, Detailed, Fall, Interaction, InteractionEvent,
    InteractionState, LocalFrame, LocatedHit, NativePoint, Neighborhood, RayHit, ShapeContact,
    SourceStamp, Span, StepUpdate, VoxelBox, VoxelCells, VoxelEditSummary,
};
