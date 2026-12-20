use crate::{
    NodeKey, PhysicsComposition, PhysicsDepthSource, PhysicsKindSource, PhysicsLaw,
    PhysicsMassSource, PhysicsOverlay,
};

pub const LAW_SEED: u64 = 0x5EED_CA7A_1064;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LawSources {
    pub kind: PhysicsKindSource,
    pub groups: PhysicsKindSource,
    pub mass: PhysicsMassSource,
    pub depth: PhysicsDepthSource,
    pub focus: Option<NodeKey>,
    pub seed: u64,
}

impl LawSources {
    pub fn bare() -> Self {
        Self {
            kind: PhysicsKindSource::Site,
            groups: PhysicsKindSource::Site,
            mass: PhysicsMassSource::Degree,
            depth: PhysicsDepthSource::Roots,
            focus: None,
            seed: LAW_SEED,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MeaningTable {
    pub groups: Vec<(NodeKey, u32)>,
    pub unknown: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LawInputsData {
    pub nodes: Vec<NodeKey>,
    pub edges: Vec<(NodeKey, NodeKey)>,
    pub sites: Vec<(NodeKey, String)>,
    pub clusters: Option<Vec<(NodeKey, u32)>>,
    pub meaning: Option<MeaningTable>,
    pub revision: Option<u64>,
}

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ForceSetDescriptor {
    pub law: PhysicsLaw,
    pub composition: Option<PhysicsComposition>,
    pub overlays: Vec<PhysicsOverlay>,
    pub sources: LawSources,
    pub inputs: LawInputsData,
    pub contact_cutoff: Option<f32>,
}
