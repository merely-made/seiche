mod anneal;
mod boids;
mod density;
mod gravity;
mod hold;
mod kuramoto;
mod linlog;
mod magnetic;
mod particle_life;
mod stress;

pub use anneal::Anneal;
pub use boids::Boids;
pub use density::{
    Density, DensityDomain, DensityFlowState, DensityGrid, DensityMedium, DensityPass, DensityStop,
};
pub use gravity::{CounterDamping, Gravity};
pub use hold::Hold;
pub use kuramoto::Kuramoto;
pub use linlog::LinLogForce;
pub use magnetic::MagneticSpring;
pub use particle_life::ParticleLife;
pub use stress::{StressSpring, graph_distances};

#[cfg(feature = "engine")]
use rapier2d::prelude::*;
#[cfg(not(feature = "engine"))]
use crate::vector::Vector;

use crate::{NodeKey};
#[cfg(feature = "engine")]
use crate::{ForceContext};

#[cfg(feature = "engine")]
pub(crate) fn node_positions(ctx: &ForceContext<'_>) -> Vec<(NodeKey, RigidBodyHandle, Vector)> {
    let mut nodes: Vec<(NodeKey, RigidBodyHandle, Vector)> = ctx
        .bodies_by_node
        .iter()
        .filter_map(|(&key, &handle)| {
            ctx.bodies
                .get(handle)
                .map(|b| (key, handle, b.translation()))
        })
        .collect();
    nodes.sort_by_key(|(key, _, _)| key.index());
    nodes
}

#[cfg(feature = "engine")]
pub(crate) fn convert_forces(ctx: &mut ForceContext<'_>) {
    for &handle in ctx.bodies_by_node.values() {
        if let Some(body) = ctx.bodies.get_mut(handle)
            && body.is_dynamic()
        {
            body.set_linvel(Vector::ZERO, false);
            body.set_angvel(0.0, false);
        }
    }
}

pub(crate) fn degrees(edges: &[(NodeKey, NodeKey)]) -> std::collections::HashMap<NodeKey, u32> {
    let mut degree = std::collections::HashMap::new();
    for &(a, b) in edges {
        if a == b {
            continue;
        }
        *degree.entry(a).or_insert(0) += 1;
        *degree.entry(b).or_insert(0) += 1;
    }
    degree
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Rng(u64);

impl Rng {
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub(crate) fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    pub(crate) fn signed(&mut self) -> f32 {
        self.unit() * 2.0 - 1.0
    }
}
