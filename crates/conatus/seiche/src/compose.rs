use crate::{Currency, Force, Term};

pub const TWO_WRITERS: &str = "this law writes the bodies' state, and so would this term: \
                               two writes do not compose";
pub const NOT_RESIDENT: &str = "this law integrates on the GPU and takes only forces with a \
                                resident kernel or the lagged upload";
pub const RESIDENT_WRITE: &str = "this law integrates on the GPU and takes no term that writes \
                                  the bodies' state on the CPU";
pub use seiche_model::composition::UNWEIGHTED;

pub fn law_currency(terms: &[Term]) -> Currency {
    let mut currency = Currency::Force;
    for term in terms
        .iter()
        .filter(|t| !t.initial && t.currency != Currency::Integrator)
    {
        match term.currency {
            Currency::Resident => return Currency::Resident,
            Currency::Kinematic => currency = Currency::Kinematic,
            Currency::Force | Currency::Integrator => {},
        }
    }
    currency
}

pub fn currency_of(forces: &[Box<dyn Force>]) -> Currency {
    let terms: Vec<Term> = forces.iter().flat_map(|force| force.terms()).collect();
    law_currency(&terms)
}

pub use seiche_model::catalog::Admission;

pub fn admit(law: Currency, term: &Term, resident: bool) -> Admission {
    if term.currency == Currency::Integrator || term.initial {
        return Admission::Compose;
    }
    match (law, term.currency) {
        (Currency::Force | Currency::Integrator, _) => Admission::Compose,
        (Currency::Kinematic, Currency::Force) => Admission::Convert,
        (Currency::Kinematic, _) => Admission::Refuse(TWO_WRITERS),
        (Currency::Resident, Currency::Force) if resident => Admission::Compose,
        (Currency::Resident, Currency::Force) => Admission::Refuse(NOT_RESIDENT),
        (Currency::Resident, Currency::Resident) => Admission::Compose,
        (Currency::Resident, _) => Admission::Refuse(RESIDENT_WRITE),
    }
}

pub fn admit_force(law: Currency, force: &dyn Force) -> Admission {
    force
        .terms()
        .iter()
        .enumerate()
        .map(|(i, term)| admit(law, term, force.resident(i)))
        .fold(Admission::Compose, Admission::and)
}

pub fn mix_refusal(laws: &[Currency]) -> Option<&'static str> {
    laws.iter()
        .any(|c| *c != Currency::Force)
        .then_some(UNWEIGHTED)
}

#[cfg(all(test, feature = "engine"))]
mod tests;
