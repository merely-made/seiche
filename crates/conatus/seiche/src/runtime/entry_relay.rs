use std::{collections::VecDeque, sync::Arc};

use seiche_model::CouplingEntryEvent;

use crate::{
    CouplingBinding, CouplingEntryHandler, CouplingEntryOutcome, CouplingMembershipChange,
    CouplingMembershipFrame, CouplingMembershipReport, CouplingTraceSession,
};

struct Listing {
    generation: u64,
    epoch: u64,
    bindings: Vec<Arc<CouplingBinding>>,
}

pub(super) struct EntryRelay {
    handler: Option<CouplingEntryHandler>,
    listings: VecDeque<Listing>,
    generation: u64,
    session: CouplingTraceSession,
}

impl Default for EntryRelay {
    fn default() -> Self {
        Self::starting(0, Vec::new(), None)
    }
}

impl EntryRelay {
    pub(super) fn starting(
        generation: u64,
        bindings: Vec<Arc<CouplingBinding>>,
        handler: Option<CouplingEntryHandler>,
    ) -> Self {
        Self {
            handler,
            listings: VecDeque::from([Listing {
                generation,
                epoch: 0,
                bindings,
            }]),
            generation,
            session: CouplingTraceSession::new(),
        }
    }

    pub(super) fn set_handler(&mut self, handler: Option<CouplingEntryHandler>) {
        self.handler = handler;
    }

    pub(super) fn listed(&mut self, epoch: u64, bindings: Vec<Arc<CouplingBinding>>) {
        self.generation = self
            .generation
            .checked_add(1)
            .expect("coupling binding generation exhausted");
        self.listings.push_back(Listing {
            generation: self.generation,
            epoch,
            bindings,
        });
    }

    pub(super) fn acknowledged(&mut self, epoch: u64) {
        while self.listings.len() > 1 && self.listings[1].epoch <= epoch {
            self.listings.pop_front();
        }
    }

    pub(super) fn dispatch(
        &mut self,
        events: Vec<CouplingEntryEvent>,
        mut frame: Option<&mut CouplingMembershipFrame>,
    ) {
        let Some(handler) = self.handler.clone() else {
            return;
        };
        for event in events {
            let Some(binding) = self
                .listings
                .iter()
                .find(|listing| listing.generation == event.binding_generation)
                .and_then(|listing| listing.bindings.get(event.coupling))
            else {
                continue;
            };
            let session = frame
                .as_deref()
                .map_or_else(|| self.session.clone(), |frame| frame.session.clone());
            let report = CouplingMembershipReport {
                session,
                step: event.step,
                clock: event.clock,
                binding_generation: event.binding_generation,
                binding_identity_ambiguous: false,
                binding: Arc::clone(binding),
                node: event.node,
                identity: event.identity,
                target_index: event.target_index,
                reference_point: event.reference_point,
                previous: event.previous,
                eligibility: event.eligibility,
                change: CouplingMembershipChange::Entered,
                cause: event.cause,
                entry_action: CouplingEntryOutcome::Pending,
            };
            let outcome = match handler(&report) {
                Ok(()) => CouplingEntryOutcome::Completed,
                Err(reason) => CouplingEntryOutcome::Refused(reason),
            };
            if let Some(frame) = frame.as_deref_mut() {
                if let Some(row) = frame.reports.iter_mut().find(|row| {
                    row.entry_action == CouplingEntryOutcome::Pending
                        && row.step == event.step
                        && row.binding_generation == event.binding_generation
                        && row.node == event.node
                        && row.identity == event.identity
                        && row.target_index == event.target_index
                        && Arc::ptr_eq(&row.binding, binding)
                }) {
                    row.entry_action = outcome;
                }
            }
        }
    }
}
