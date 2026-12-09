// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! A shared spatial runtime.
//!
//! Conatus owns the product-facing vocabulary for bodies, collision, spatial
//! queries, fixed stepping, and spatial changes. Product runtime profiles
//! decide when to advance it and which other organs participate. The current
//! tactile backend is Rapier 3D, kept private so products do not acquire
//! Rapier handles or math types. A later Nexus or resident-GPU backend can
//! replace that machinery behind the same body vocabulary.
//!
//! This crate owns the spatial state it advances. Renderers consume
//! [`BodyState`] changes; they do not own transforms. Product records decide
//! which spatial outcomes become durable facts.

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
    BodyError, BodyWorld, Interaction, InteractionEvent, InteractionState, RayHit, ShapeContact,
    StepUpdate, VoxelBox, VoxelCells, VoxelEditSummary,
};
