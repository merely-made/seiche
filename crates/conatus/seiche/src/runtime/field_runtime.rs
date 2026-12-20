use super::*;
impl Physics {
    pub fn field_clock(&self) -> crate::FieldClock {
        match self {
            #[cfg(feature = "engine")]
            Self::Inline(p) => p.sim.field_clock(),
                        Self::Actor(p) | Self::Remote(p) => p.field_clock,
        }
    }
    pub fn reset_field_runtime(&mut self, positions: Vec<(NodeKey, Point2D<f32>)>) {
        match self {
            #[cfg(feature = "engine")]
            Self::Inline(p) => {
                p.sim.reset_field_runtime(positions);
                p.pace.forget();
            },
                        Self::Actor(p) | Self::Remote(p) => {
                p.field_clock.elapsed = 0.0;
                p.field_clock.epoch = p
                    .field_clock
                    .epoch
                    .checked_add(1)
                    .expect("field clock epoch exhausted");
                p.coupling_trace = None;
                p.coupling_membership = None;
                p.link
                    .command(PhysicsCommand::ResetFieldRuntime(positions));
                p.barrier();
            },
        }
    }
    pub fn set_coupling_entry_handler(&mut self, handler: Option<crate::CouplingEntryHandler>) {
        match self {
            #[cfg(feature = "engine")]
            Self::Inline(p) => p.sim.set_coupling_entry_handler(handler),
                        Self::Actor(p) | Self::Remote(p) => {
                p.coupling_membership = None;
                let relay = handler.is_some();
                p.entry.set_handler(handler);
                p.link
                    .command(PhysicsCommand::SetCouplingEntryRelay(relay));
                p.barrier();
            },
        }
    }
    pub fn coupling_membership(&self) -> Option<&crate::CouplingMembershipFrame> {
        match self {
            #[cfg(feature = "engine")]
            Self::Inline(p) => p.sim.coupling_membership(),
                        Self::Actor(p) | Self::Remote(p) => p.coupling_membership.as_ref(),
        }
    }
}
