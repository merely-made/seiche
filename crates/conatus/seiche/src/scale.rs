use crate::{Kernel, NODE_BODY_DENSITY, NODE_BODY_RADIUS, Observable, Term, Topology};

pub const CONTACT: f32 = 2.0 * NODE_BODY_RADIUS;

pub const UNIT_LENGTH: f32 = 170.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Reference {
    Contact,
    Stretch { rest: f32 },
    Offset,
    HalfCell { cell: f32 },
}

pub fn family(term: &Term) -> Option<Family> {
    match (term.topology, term.kernel) {
        (Topology::Unary | Topology::Groups, Kernel::Harmonic | Kernel::Spring) => {
            Some(Family::Offset)
        },
        (Topology::Unary | Topology::Medium, _) => None,
        (_, Kernel::Repulsion { .. } | Kernel::Attraction { .. } | Kernel::Plummer) => {
            Some(Family::Contact)
        },
        (_, Kernel::Steering) if term.observable == Observable::PairLength => Some(Family::Contact),
        (_, Kernel::Spring) => Some(Family::Stretch),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    Contact,
    Stretch,
    Offset,
}

impl Reference {
    pub fn family(self) -> Family {
        match self {
            Reference::Contact => Family::Contact,
            Reference::Stretch { .. } => Family::Stretch,
            Reference::Offset | Reference::HalfCell { .. } => Family::Offset,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Scale {
    pub reference: Reference,
    pub weight: f64,
}

pub fn at_contact(strength: f32, exponent: f32) -> f64 {
    f64::from(strength) * f64::from(CONTACT).powf(f64::from(exponent))
}

pub fn strength_at_contact(weight: f64, exponent: f32) -> f32 {
    (weight / f64::from(CONTACT).powf(f64::from(exponent))) as f32
}

pub fn at_offset(strength: f32) -> f64 {
    f64::from(strength) * f64::from(UNIT_LENGTH)
}

pub fn strength_at_offset(weight: f64) -> f32 {
    (weight / f64::from(UNIT_LENGTH)) as f32
}

pub fn plummer_at_contact(softening: f32) -> f64 {
    let (c, e) = (f64::from(CONTACT), f64::from(softening));
    let r = f64::from(NODE_BODY_RADIUS);
    let body = f64::from(NODE_BODY_DENSITY) * std::f64::consts::PI * r * r;
    c / (c * c + e * e).powf(1.5) * body
}

pub fn at_stretch(stiffness: f32, rest: f32) -> f64 {
    f64::from(stiffness) * f64::from(rest)
}

pub fn stiffness_at_stretch(weight: f64, rest: f32) -> f32 {
    (weight / f64::from(rest)) as f32
}

#[cfg(all(test, feature = "engine"))]
mod tests;
