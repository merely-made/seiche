use crate::CouplingTrace;
use std::sync::{Arc, Mutex};

type Slot = Arc<Mutex<Option<(u64, CouplingTrace)>>>;

#[derive(Default)]
pub(super) struct TraceMailbox(Slot);

pub struct CouplingTraceDelivery {
    generation: u64,
    slot: Slot,
}

impl TraceMailbox {
    pub(super) fn publish(
        &self,
        generation: u64,
        trace: Option<&CouplingTrace>,
    ) -> Option<CouplingTraceDelivery> {
        *self.0.lock().expect("trace mailbox poisoned") =
            trace.cloned().map(|trace| (generation, trace));
        trace.map(|_| CouplingTraceDelivery {
            generation,
            slot: Arc::clone(&self.0),
        })
    }
}

impl CouplingTraceDelivery {
    pub fn read(&self) -> Option<CouplingTrace> {
        self.slot
            .lock()
            .expect("trace mailbox poisoned")
            .as_ref()
            .filter(|(generation, _)| *generation == self.generation)
            .map(|(_, trace)| trace.clone())
    }

    #[cfg(test)]
    pub(super) fn fixture(generation: u64, trace: Option<&CouplingTrace>) -> Option<Self> {
        TraceMailbox::default().publish(generation, trace)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::num::NonZeroUsize;
    #[test]
    fn queued_packets_share_one_trace_and_superseded_evidence_is_unavailable() {
        let mailbox = TraceMailbox::default();
        let mut sim = crate::Simulation::new();
        sim.set_coupling_trace_limit(NonZeroUsize::new(1));
        sim.tick(0.25);
        let old = mailbox.publish(1, sim.coupling_trace()).unwrap();
        sim.tick(0.25);
        let new = mailbox.publish(2, sim.coupling_trace()).unwrap();
        assert!(Arc::ptr_eq(&old.slot, &new.slot));
        assert!(old.read().is_none());
        assert_eq!(new.read().unwrap().step, 1);
        assert!(mailbox.publish(3, None).is_none());
        assert!(new.read().is_none());
    }
}
