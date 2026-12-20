use numen::{
    CouplingId, CouplingResponse, FieldDefinition, FieldExtent, FieldId, FieldRegistry,
    NodeSelector,
};

use crate::{FieldClock, NodeKey};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CouplingSource {
    pub field: FieldId,
    pub coupling: CouplingId,
    pub revision: Option<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CouplingTargetIdentity {
    pub member: u128,
    pub occurrence: Option<u128>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CouplingEligibility {
    Inside,
    Outside,
    NotCandidate,
    MissingBody,
    UnsupportedExtent,
    InvalidPoint,
}

impl CouplingEligibility {
    pub fn resolved(self) -> bool {
        matches!(self, Self::Inside | Self::Outside | Self::NotCandidate)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CouplingMembershipCause {
    pub field_edit: bool,
    pub query_change: bool,
    pub source_change: bool,
    pub movement: bool,
    pub reset: bool,
}

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CouplingDescriptor {
    pub response: CouplingResponse,
    pub strength: f32,
    pub targets: Vec<NodeKey>,
    pub field: FieldDefinition,
    pub registry: FieldRegistry,
    pub extent: FieldExtent,
    pub selector: Option<NodeSelector>,
    pub source: Option<CouplingSource>,
    pub target_identities: Vec<Option<CouplingTargetIdentity>>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CouplingEntryEvent {
    pub step: u64,
    pub clock: FieldClock,
    pub binding_generation: u64,
    pub coupling: usize,
    pub node: NodeKey,
    pub identity: Option<CouplingTargetIdentity>,
    pub target_index: Option<usize>,
    pub reference_point: Option<[f32; 2]>,
    pub previous: Option<CouplingEligibility>,
    pub eligibility: CouplingEligibility,
    pub cause: CouplingMembershipCause,
}
