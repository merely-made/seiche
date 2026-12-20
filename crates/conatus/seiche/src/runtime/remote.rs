use seiche_model::{
    DataCommand,
    wire::{FromWorker, PROTOCOL_VERSION, ToWorker, WireUpdate, decode, encode},
};

use super::{PhysicsCommand, PhysicsUpdate};

pub trait Transport {
    fn send(&mut self, message: Vec<u8>);
    fn receive(&mut self) -> Option<Vec<u8>>;
}

pub(crate) struct RemoteLink {
    transport: Box<dyn Transport>,
    ready: bool,
    failed: bool,
    queued: Vec<Vec<u8>>,
    inbox: Vec<PhysicsUpdate>,
}

impl RemoteLink {
    pub(super) fn new(mut transport: Box<dyn Transport>) -> Self {
        transport.send(encode(&ToWorker::Init {
            version: PROTOCOL_VERSION,
        }));
        Self {
            transport,
            ready: false,
            failed: false,
            queued: Vec::new(),
            inbox: Vec::new(),
        }
    }

    pub(super) fn is_ready(&self) -> bool {
        self.ready && !self.failed
    }

    pub(super) fn command(&mut self, command: PhysicsCommand) {
        let data = match DataCommand::try_from(command) {
            Ok(data) => data,
            Err(refused) => {
                tracing::warn!(
                    "physics command has no wire form and was dropped by the remote backend: {}",
                    command_name(&refused)
                );
                return;
            },
        };
        if self.failed {
            return;
        }
        self.pump();
        let bytes = encode(&ToWorker::Command(data));
        if self.ready {
            self.transport.send(bytes);
        } else {
            self.queued.push(bytes);
        }
    }

    fn pump(&mut self) {
        while let Some(bytes) = self.transport.receive() {
            match decode::<FromWorker>(&bytes) {
                Ok(FromWorker::Ready { version }) if version == PROTOCOL_VERSION => {
                    self.ready = true;
                    for queued in std::mem::take(&mut self.queued) {
                        self.transport.send(queued);
                    }
                },
                Ok(FromWorker::Ready { version }) => {
                    tracing::warn!(
                        "physics worker speaks protocol {version}, this host {PROTOCOL_VERSION}"
                    );
                    self.failed = true;
                    self.queued.clear();
                },
                Ok(FromWorker::Update(update)) => {
                    if !self.failed {
                        self.inbox.push(update.into());
                    }
                },
                Err(error) => {
                    tracing::warn!("{error}");
                    self.failed = true;
                    self.queued.clear();
                },
            }
        }
    }

    pub(super) fn drain(&mut self) -> Vec<PhysicsUpdate> {
        self.pump();
        std::mem::take(&mut self.inbox)
    }
}

fn command_name(command: &PhysicsCommand) -> &'static str {
    match command {
        #[cfg(feature = "engine")]
        PhysicsCommand::SetForces(_) => "SetForces",
        PhysicsCommand::SetCouplingEntryHandler(_) => "SetCouplingEntryHandler",
        #[cfg(feature = "engine")]
        PhysicsCommand::SetLaggedRepulsion { .. } => "SetLaggedRepulsion",
        _ => "a data command",
    }
}

impl From<WireUpdate> for PhysicsUpdate {
    fn from(update: WireUpdate) -> Self {
        Self {
            field_clock: update.field_clock,
            #[cfg(feature = "actor")]
            coupling_membership: None,
            #[cfg(feature = "actor")]
            coupling_trace: None,
            coupling_entries: update.coupling_entries,
            snapshot: update.snapshot,
            settling: update.settling,
            command_epoch: update.command_epoch,
            pace: update.pace,
        }
    }
}

impl From<PhysicsUpdate> for WireUpdate {
    fn from(update: PhysicsUpdate) -> Self {
        Self {
            field_clock: update.field_clock,
            coupling_entries: update.coupling_entries,
            snapshot: update.snapshot,
            settling: update.settling,
            command_epoch: update.command_epoch,
            pace: update.pace,
        }
    }
}
