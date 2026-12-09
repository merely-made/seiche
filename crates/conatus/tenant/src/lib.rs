// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The stack's plain render data: the host's device, the caller's camera
//! and the light block, with the block's GPU form ([`LIGHT_BLOCK_WGSL`],
//! [`LightBlock::packed`]) so every pass shades one set of lights.
//!
//! Behind the `kiss3d` feature (on by default) sits the lit body wrapper:
//! bodies drawn on the host's device into the host's target and encoder
//! and depth-joined with a tracer. It leaves once no consumer draws through
//! it (Seiche's hunk seams plan, S5b).

#[cfg(feature = "kiss3d")]
mod body;
mod camera;
mod device;
#[cfg(feature = "kiss3d")]
mod frame;
#[cfg(feature = "kiss3d")]
mod kiss;
mod light;

#[cfg(feature = "kiss3d")]
pub use body::{BodyError, BodyId, Palette, PaletteMesh, Pose};
pub use camera::Camera;
pub use device::{DeviceNeeds, HostDevice};
#[cfg(feature = "kiss3d")]
pub use frame::{Exports, FrameError, FrameReport, Tenant, Tonemap};
pub use light::{Ambient, LIGHT_BLOCK_WGSL, LightBlock, LightError, PointLight, Sun};
