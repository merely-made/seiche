// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The shared device: what a pass asks of it, and the handles passes borrow.

/// What a pass asks of a device a host boots for several passes; the host
/// takes the union of its passes' needs.
#[derive(Clone, Debug, Default)]
pub struct DeviceNeeds {
    /// Features the pass cannot work without.
    pub required_features: wgpu::Features,
    /// Features the pass uses when the adapter has them.
    pub optional_features: wgpu::Features,
    /// Limits the pass needs; `None` is wgpu's defaults.
    pub limits: Option<wgpu::Limits>,
}

impl DeviceNeeds {
    /// The kiss3d wrapper's needs: nothing beyond wgpu's defaults. Its
    /// clustered lights and skinning degrade at run time without compute
    /// and storage buffers.
    #[cfg(feature = "kiss3d")]
    pub fn tenant() -> Self {
        Self::default()
    }
}

/// The host's device handles. Clones of wgpu handles share the device.
#[derive(Clone, Debug)]
pub struct HostDevice {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
}
