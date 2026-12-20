pub use seiche_model::field_clock::FieldClock;

#[cfg(feature = "engine")]
use crate::{NodeKey, Simulation};
#[cfg(feature = "engine")]
use euclid::default::Point2D;

#[cfg(feature = "engine")]
impl Simulation {
    pub fn set_field_clock_paused(&mut self, paused: bool) {
        self.field_clock.paused = paused;
    }
    pub fn set_coupling_entry_handler(&mut self, handler: Option<crate::CouplingEntryHandler>) {
        self.coupling_entry_handler = handler;
        self.coupling_membership_frame = None;
    }
    pub fn set_coupling_entry_relay(&mut self, relay: bool) {
        self.coupling_entry_relay = relay;
        self.coupling_membership_frame = None;
    }
    pub fn take_coupling_entry_handler(&mut self) -> Option<crate::CouplingEntryHandler> {
        self.coupling_membership_frame = None;
        self.coupling_entry_handler.take()
    }
    pub fn take_coupling_entry_events(&mut self) -> Vec<seiche_model::CouplingEntryEvent> {
        std::mem::take(&mut self.coupling_entry_events)
    }
    pub fn coupling_binding_generation(&self) -> u64 {
        self.coupling_binding_generation
    }
    pub fn coupling_bindings(&self) -> Vec<std::sync::Arc<crate::CouplingBinding>> {
        self.coupling_forces
            .iter()
            .map(|force| std::sync::Arc::clone(&force.binding))
            .collect()
    }
    pub fn coupling_membership(&self) -> Option<&crate::CouplingMembershipFrame> {
        self.coupling_membership_frame.as_ref()
    }

    pub fn field_clock(&self) -> FieldClock {
        self.field_clock
    }

    pub fn reset_field_runtime(
        &mut self,
        positions: impl IntoIterator<Item = (NodeKey, Point2D<f32>)>,
    ) {
        self.seed_positions(positions);
        self.field_clock.elapsed = 0.0;
        self.field_clock.epoch = self
            .field_clock
            .epoch
            .checked_add(1)
            .expect("field clock epoch exhausted");
        self.coupling_membership.reset();
        self.coupling_membership_frame = None;
        self.coupling_trace = None;
    }
}

pub(crate) fn animated(field: &numen::FieldDefinition, registry: &numen::FieldRegistry) -> bool {
    use numen::{FieldDefinition, FieldId, ScalarField, VectorField};
    use std::collections::HashSet;
    fn scalar(
        f: &ScalarField,
        r: &numen::FieldRegistry,
        seen: &mut HashSet<(FieldId, bool)>,
    ) -> bool {
        use ScalarField::*;
        match f {
            Time => true,
            Gaussian { center, .. } | Disk { center, .. } => vector(center, r, seen),
            Linear { normal, .. } => vector(normal, r, seen),
            Add(a, b) | Mul(a, b) => scalar(a, r, seen) || scalar(b, r, seen),
            Scale(a, _) | Negate(a) => scalar(a, r, seen),
            Dot(a, b) => vector(a, r, seen) || vector(b, r, seen),
            Sample(id) => {
                seen.insert((*id, false))
                    && match r.get(*id) {
                        Some(FieldDefinition::Scalar(f)) => scalar(f, r, seen),
                        _ => false,
                    }
            },
            Const(_) | CoordX | CoordY => false,
        }
    }
    fn vector(
        f: &VectorField,
        r: &numen::FieldRegistry,
        seen: &mut HashSet<(FieldId, bool)>,
    ) -> bool {
        use VectorField::*;
        match f {
            Gradient(f) => scalar(f, r, seen),
            Perp(f) | ScaleConst(f, _) => vector(f, r, seen),
            Add(a, b) => vector(a, r, seen) || vector(b, r, seen),
            Scale(v, s) => vector(v, r, seen) || scalar(s, r, seen),
            Sample(id) => {
                seen.insert((*id, true))
                    && match r.get(*id) {
                        Some(FieldDefinition::Vector(f)) => vector(f, r, seen),
                        _ => false,
                    }
            },
            ConstVec { .. } | Coord => false,
        }
    }
    match field {
        FieldDefinition::Scalar(f) => scalar(f, registry, &mut HashSet::new()),
        FieldDefinition::Vector(f) => vector(f, registry, &mut HashSet::new()),
    }
}
