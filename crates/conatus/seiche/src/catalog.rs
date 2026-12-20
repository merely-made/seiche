pub mod algo;
mod build;
mod cache;
mod composition;
mod inputs;

pub use build::density_law;
pub use cache::{ChannelCache, ChannelRuns};
pub use composition::{build_force_set, build_force_set_cached};
pub use inputs::{Channels, LawInputs, MeaningGroups};
pub use seiche_model::{LAW_SEED, LawSources};

pub const SKELETON_STIFFNESS: f32 = 60.0;
pub const CHARGE_STRENGTH: f32 = 6_000.0;
pub const ORBIT_EXCLUSION_REACH: f32 = 4.0 * crate::NODE_BODY_RADIUS;
pub const ORBIT_CENTRING: f32 = 0.02;
pub const DENSITY_RESOLUTION: usize = 64;
pub const DENSITY_STOP: crate::DensityStop = crate::DensityStop::Shift(0.05);
pub const DENSITY_PATIENCE: u32 = 3;
pub const DENSITY_MAX_PASSES: u32 = 120;
pub const DENSITY_MIN_PASSES: u32 = 60;

#[cfg(test)]
#[cfg(feature = "engine")]
mod descriptor_tests;
