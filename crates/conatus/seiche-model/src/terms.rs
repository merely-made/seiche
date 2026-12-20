#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Term {
    pub name: &'static str,
    pub topology: Topology,
    pub kernel: Kernel,
    pub state: State,
    pub currency: Currency,
    pub class: Class,
    pub metric: Option<Metric>,
    pub observable: Observable,
    pub initial: bool,
}

impl Term {
    pub const fn force(
        name: &'static str,
        topology: Topology,
        kernel: Kernel,
        class: Class,
        observable: Observable,
    ) -> Self {
        Self {
            name,
            topology,
            kernel,
            state: State::Position,
            currency: Currency::Force,
            class,
            metric: None,
            observable,
            initial: false,
        }
    }

    pub const fn once(mut self) -> Self {
        self.initial = true;
        self
    }

    pub const fn in_metric(mut self, metric: Metric) -> Self {
        self.metric = Some(metric);
        self
    }

    pub const fn moving(mut self, state: State, currency: Currency) -> Self {
        self.state = state;
        self.currency = currency;
        self
    }

    pub fn has_energy(&self) -> bool {
        matches!(self.class, Class::E | Class::Em)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Topology {
    Unary,
    Edges,
    PairList,
    AllPairs { cutoff: Option<f32> },
    Groups,
    KindMatrix { cutoff: Option<f32> },
    Medium,
}

impl Topology {
    pub fn is_internal(self) -> bool {
        !matches!(self, Topology::Unary | Topology::Medium)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kernel {
    Repulsion { exponent: f32 },
    Attraction { exponent: f32 },
    Spring,
    Harmonic,
    Plummer,
    Tent,
    Needle,
    Steering,
    PhaseCoupling,
    Drive,
    Field,
    Vortex,
    Diffusion,
    Contact,
    Damping,
    VelocityWrite,
    PositionWrite,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum State {
    Position,
    Velocity,
    Phase,
    Field,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Currency {
    Force,
    Kinematic,
    Resident,
    Integrator,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Class {
    E,
    Em,
    H,
    N,
    K,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Metric {
    Mass,
    Degree,
    Wasserstein,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(rename_all = "kebab-case")
)]
pub enum Observable {
    Overlaps,
    Spread,
    Stretch,
    Energy,
    PairLength,
    Separation,
    PhaseClusters,
    FieldAlignment,
    Residual,
    MassAreaRank,
}

pub const CONTACTS: Term = Term::force(
    "contacts",
    Topology::AllPairs {
        cutoff: Some(2.0 * crate::NODE_BODY_RADIUS),
    },
    Kernel::Contact,
    Class::K,
    Observable::Overlaps,
)
.moving(State::Velocity, Currency::Integrator);

pub const DAMPING: Term = Term::force(
    "damping",
    Topology::Unary,
    Kernel::Damping,
    Class::K,
    Observable::Energy,
)
.moving(State::Velocity, Currency::Integrator);

pub const PIN: Term = Term::force(
    "pin",
    Topology::Unary,
    Kernel::PositionWrite,
    Class::K,
    Observable::Residual,
)
.moving(State::Position, Currency::Kinematic);
