use crate::Currency;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Admission {
    Compose,
    Convert,
    Refuse(&'static str),
}

impl Admission {
    pub fn and(self, other: Admission) -> Admission {
        match (self, other) {
            (Admission::Refuse(reason), _) | (_, Admission::Refuse(reason)) => {
                Admission::Refuse(reason)
            },
            (Admission::Convert, _) | (_, Admission::Convert) => Admission::Convert,
            _ => Admission::Compose,
        }
    }

    pub fn refusal(self) -> Option<&'static str> {
        match self {
            Admission::Refuse(reason) => Some(reason),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PhysicsLaw {
    Springs,
    Charge,
    Stress,
    Energy,
    Orbit,
    Kinds,
    Flock,
    Sync,
    Flow,
    Anneal,
    Still,
    Density,
}

impl PhysicsLaw {
    pub const ALL: [PhysicsLaw; 12] = [
        PhysicsLaw::Springs,
        PhysicsLaw::Charge,
        PhysicsLaw::Stress,
        PhysicsLaw::Energy,
        PhysicsLaw::Orbit,
        PhysicsLaw::Kinds,
        PhysicsLaw::Flock,
        PhysicsLaw::Sync,
        PhysicsLaw::Flow,
        PhysicsLaw::Anneal,
        PhysicsLaw::Still,
        PhysicsLaw::Density,
    ];

    pub fn id(self) -> &'static str {
        match self {
            PhysicsLaw::Springs => "spring.rapier",
            PhysicsLaw::Charge => "charge.barnes-hut",
            PhysicsLaw::Stress => "stress.kamada-kawai",
            PhysicsLaw::Energy => "energy.linlog",
            PhysicsLaw::Orbit => "orbit.gravity",
            PhysicsLaw::Kinds => "kinds.particle-life",
            PhysicsLaw::Flock => "flock.boids",
            PhysicsLaw::Sync => "sync.kuramoto",
            PhysicsLaw::Flow => "flow.magnetic",
            PhysicsLaw::Anneal => "anneal.davidson-harel",
            PhysicsLaw::Still => "still.default",
            PhysicsLaw::Density => "density.gastner-newman",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            PhysicsLaw::Springs => "Springs",
            PhysicsLaw::Charge => "Charge",
            PhysicsLaw::Stress => "Stress",
            PhysicsLaw::Energy => "Energy",
            PhysicsLaw::Orbit => "Orbit",
            PhysicsLaw::Kinds => "Kinds",
            PhysicsLaw::Flock => "Flock",
            PhysicsLaw::Sync => "Sync",
            PhysicsLaw::Flow => "Flow",
            PhysicsLaw::Anneal => "Anneal",
            PhysicsLaw::Still => "Still",
            PhysicsLaw::Density => "Density",
        }
    }

    pub fn parse(id: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|law| law.id() == id)
    }

    pub fn never_rests(self) -> bool {
        matches!(
            self,
            PhysicsLaw::Orbit | PhysicsLaw::Kinds | PhysicsLaw::Flock | PhysicsLaw::Sync
        )
    }

    pub fn graph_bound(self) -> bool {
        matches!(
            self,
            PhysicsLaw::Stress | PhysicsLaw::Orbit | PhysicsLaw::Kinds | PhysicsLaw::Density
        )
    }

    pub fn weighted(self) -> bool {
        matches!(self, PhysicsLaw::Orbit | PhysicsLaw::Density)
    }

    pub fn refuses(self, overlay: PhysicsOverlay) -> Option<&'static str> {
        self.admits(overlay).refusal()
    }
}

pub const DENSITY_ADMITS: &[PhysicsOverlay] = &[
    PhysicsOverlay::DegreeRepulsion,
    PhysicsOverlay::GravityLocus,
    PhysicsOverlay::Tide,
];

pub const DENSITY_REFUSAL: &str = "Density takes only Hub room, Centre and Tide: converted \
                                          into its flow, the other overlays keep room from \
                                          following mass.";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OverlayRefusal {
    pub law: PhysicsLaw,
    pub refused: Vec<PhysicsOverlay>,
    pub reason: &'static str,
}

impl std::fmt::Display for OverlayRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.reason)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PhysicsOverlay {
    DegreeRepulsion,
    DomainCluster,
    HubGravity,
    DepthGravity,
    GridSnap,
    GravityLocus,
    Tide,
    Skeleton,
}

impl PhysicsOverlay {
    pub const ALL: [PhysicsOverlay; 8] = [
        PhysicsOverlay::DegreeRepulsion,
        PhysicsOverlay::DomainCluster,
        PhysicsOverlay::HubGravity,
        PhysicsOverlay::DepthGravity,
        PhysicsOverlay::GridSnap,
        PhysicsOverlay::GravityLocus,
        PhysicsOverlay::Tide,
        PhysicsOverlay::Skeleton,
    ];

    pub fn id(self) -> &'static str {
        match self {
            PhysicsOverlay::DegreeRepulsion => "degree-repulsion",
            PhysicsOverlay::DomainCluster => "domain-cluster",
            PhysicsOverlay::HubGravity => "hub-gravity",
            PhysicsOverlay::DepthGravity => "depth-gravity",
            PhysicsOverlay::GridSnap => "grid-snap",
            PhysicsOverlay::GravityLocus => "gravity-locus",
            PhysicsOverlay::Tide => "tide",
            PhysicsOverlay::Skeleton => "skeleton",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            PhysicsOverlay::DegreeRepulsion => "Hub room",
            PhysicsOverlay::DomainCluster => "Group pull",
            PhysicsOverlay::HubGravity => "Hub pull",
            PhysicsOverlay::DepthGravity => "Depth",
            PhysicsOverlay::GridSnap => "Grid",
            PhysicsOverlay::GravityLocus => "Centre",
            PhysicsOverlay::Tide => "Tide",
            PhysicsOverlay::Skeleton => "Skeleton",
        }
    }

    pub fn parse(id: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|overlay| overlay.id() == id)
    }

    pub fn graph_bound(self) -> bool {
        matches!(
            self,
            PhysicsOverlay::DomainCluster | PhysicsOverlay::DepthGravity | PhysicsOverlay::Skeleton
        )
    }

    pub fn weighted(self) -> bool {
        matches!(
            self,
            PhysicsOverlay::DegreeRepulsion | PhysicsOverlay::HubGravity
        )
    }

    pub fn never_rests(self) -> bool {
        matches!(self, PhysicsOverlay::Tide)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PhysicsKindSource {
    Site,
    Cluster,
    Coloring,
    Component,
    Degree,
    Meaning,
}

impl PhysicsKindSource {
    pub const ALL: [PhysicsKindSource; 6] = [
        PhysicsKindSource::Site,
        PhysicsKindSource::Cluster,
        PhysicsKindSource::Coloring,
        PhysicsKindSource::Component,
        PhysicsKindSource::Degree,
        PhysicsKindSource::Meaning,
    ];

    pub fn id(self) -> &'static str {
        match self {
            PhysicsKindSource::Site => "site",
            PhysicsKindSource::Cluster => "cluster",
            PhysicsKindSource::Coloring => "coloring",
            PhysicsKindSource::Component => "component",
            PhysicsKindSource::Degree => "degree",
            PhysicsKindSource::Meaning => "meaning",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            PhysicsKindSource::Site => "By site",
            PhysicsKindSource::Cluster => "By cluster",
            PhysicsKindSource::Coloring => "By colouring",
            PhysicsKindSource::Component => "By island",
            PhysicsKindSource::Degree => "By degree",
            PhysicsKindSource::Meaning => "By meaning",
        }
    }

    pub fn parse(id: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|source| source.id() == id)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PhysicsMassSource {
    Degree,
    PageRank,
}

impl PhysicsMassSource {
    pub const ALL: [PhysicsMassSource; 2] =
        [PhysicsMassSource::Degree, PhysicsMassSource::PageRank];

    pub fn id(self) -> &'static str {
        match self {
            PhysicsMassSource::Degree => "degree",
            PhysicsMassSource::PageRank => "pagerank",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            PhysicsMassSource::Degree => "By degree",
            PhysicsMassSource::PageRank => "By rank",
        }
    }

    pub fn parse(id: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|source| source.id() == id)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PhysicsDepthSource {
    Roots,
    Layers,
    Focus,
}

impl PhysicsDepthSource {
    pub const ALL: [PhysicsDepthSource; 3] = [
        PhysicsDepthSource::Roots,
        PhysicsDepthSource::Layers,
        PhysicsDepthSource::Focus,
    ];

    pub fn id(self) -> &'static str {
        match self {
            PhysicsDepthSource::Roots => "roots",
            PhysicsDepthSource::Layers => "layers",
            PhysicsDepthSource::Focus => "focus",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            PhysicsDepthSource::Roots => "From roots",
            PhysicsDepthSource::Layers => "By layer",
            PhysicsDepthSource::Focus => "From focus",
        }
    }

    pub fn parse(id: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|source| source.id() == id)
    }
}

impl PhysicsLaw {
    pub fn currency(self) -> Currency {
        match self {
            PhysicsLaw::Anneal | PhysicsLaw::Still | PhysicsLaw::Density => Currency::Kinematic,
            _ => Currency::Force,
        }
    }

    pub fn admits(self, overlay: PhysicsOverlay) -> Admission {
        if self == PhysicsLaw::Density && !DENSITY_ADMITS.contains(&overlay) {
            return Admission::Refuse(DENSITY_REFUSAL);
        }
        match self.currency() {
            Currency::Kinematic => Admission::Convert,
            _ => Admission::Compose,
        }
    }
}
