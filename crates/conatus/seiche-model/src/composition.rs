use crate::{Currency, NodeKey, PhysicsKindSource, PhysicsLaw};

pub const UNWEIGHTED: &str = "a weight scales a law's forces, and this law writes the bodies' \
                              state instead, so a mix takes force laws only";

pub const CHARGE_BETWEEN_WEIGHT: f32 = 16.0;

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PhysicsComposition {
    Mix(Vec<(PhysicsLaw, f32)>),
    Grouped(PhysicsGrouping),
}

impl PhysicsComposition {
    pub fn laws(&self) -> Vec<PhysicsLaw> {
        match self {
            PhysicsComposition::Mix(laws) => laws.iter().map(|(law, _)| *law).collect(),
            PhysicsComposition::Grouped(g) => vec![g.outer, g.inner],
        }
    }

    pub fn refusal(&self) -> Option<CompositionRefusal> {
        self.laws()
            .into_iter()
            .find(|law| law.currency() != Currency::Force)
            .map(|law| CompositionRefusal {
                law,
                reason: UNWEIGHTED,
            })
    }
}

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum GroupSource {
    Channel(PhysicsKindSource),
    Given(Vec<(NodeKey, u32)>),
}

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PhysicsGrouping {
    pub groups: GroupSource,
    pub outer: PhysicsLaw,
    pub inner: PhysicsLaw,
    pub outer_weight: f32,
}

impl PhysicsGrouping {
    pub fn charge_between(groups: GroupSource) -> Self {
        Self {
            groups,
            outer: PhysicsLaw::Charge,
            inner: PhysicsLaw::Springs,
            outer_weight: CHARGE_BETWEEN_WEIGHT,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompositionRefusal {
    pub law: PhysicsLaw,
    pub reason: &'static str,
}

impl std::fmt::Display for CompositionRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.law.label(), self.reason)
    }
}
