// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The stack's plain render data: the host's device, the caller's camera
//! and the light block, with the block's GPU form ([`LIGHT_BLOCK_WGSL`],
//! [`LightBlock::packed`]) so every pass shades one set of lights.

mod camera;
mod device;
mod light;

pub use camera::Camera;
pub use device::{DeviceNeeds, HostDevice};
pub use light::{Ambient, LIGHT_BLOCK_WGSL, LightBlock, LightError, PointLight, Sun};
