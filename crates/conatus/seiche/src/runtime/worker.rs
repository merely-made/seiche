use std::{cell::RefCell, rc::Rc, time::Duration};

use seiche_model::{
    DataCommand,
    wire::{FromWorker, PROTOCOL_VERSION, ToWorker, WireError, WireUpdate, decode, encode},
};

use super::{PhysicsCommand, Speed, actor, should_tick, speed};
use crate::{Simulation, catalog};

pub struct PhysicsWorker {
    sim: Simulation,
    state: actor::ActorState,
    cache: Rc<RefCell<catalog::ChannelCache>>,
    clock: fn() -> Duration,
    generation: u64,
    last_interval: Option<Duration>,
    changed: bool,
}

impl PhysicsWorker {
    pub fn new(clock: fn() -> Duration) -> Self {
        Self {
            sim: Simulation::new(),
            state: actor::ActorState {
                ticks_remaining: 0,
                dragging: false,
                halted: false,
                command_epoch: 0,
                pace: speed::Pace::for_actor(Speed::REAL_TIME, 0, None, clock),
                clock,
            },
            cache: catalog::ChannelCache::shared(),
            clock,
            generation: 0,
            last_interval: None,
            changed: false,
        }
    }

    pub fn channel_cache(&self) -> Rc<RefCell<catalog::ChannelCache>> {
        Rc::clone(&self.cache)
    }

    pub fn receive(&mut self, bytes: &[u8]) -> Result<Vec<Vec<u8>>, WireError> {
        match decode::<ToWorker>(bytes)? {
            ToWorker::Init { .. } => Ok(vec![encode(&FromWorker::Ready {
                version: PROTOCOL_VERSION,
            })]),
            ToWorker::Command(command) => {
                self.apply(command);
                Ok(Vec::new())
            },
        }
    }

    fn apply(&mut self, command: DataCommand) {
        self.changed = true;
        match command {
            DataCommand::SetForceSet(descriptor) => self
                .sim
                .set_forces(catalog::build_force_set_cached(&descriptor, &self.cache)),
            command => actor::apply(&mut self.sim, PhysicsCommand::from(command), &mut self.state),
        }
    }

    pub fn is_busy(&self) -> bool {
        should_tick(
            &self.sim,
            self.state.ticks_remaining,
            self.state.dragging,
            self.state.halted,
        )
    }

    pub fn interval(&mut self) -> Option<Vec<u8>> {
        let moving = self.is_busy();
        if moving {
            let now = (self.clock)();
            let wall = self.last_interval.map_or(speed::TICK_NS, |last| {
                speed::nanos(now.saturating_sub(last))
            });
            self.last_interval = Some(now);
            speed::actor_interval(
                &mut self.sim,
                &mut self.state.pace,
                &mut self.state.ticks_remaining,
                self.state.dragging,
                self.state.halted,
                wall,
            );
        } else {
            self.last_interval = None;
        }
        if !(moving || self.changed) {
            return None;
        }
        self.changed = false;
        self.generation = self.generation.wrapping_add(1);
        let settling = self.is_busy();
        let coupling_entries = self.sim.take_coupling_entry_events();
        let mut snapshot = self.sim.snapshot(self.generation);
        speed::draw(&mut self.state.pace, &mut snapshot, settling);
        Some(encode(&FromWorker::Update(WireUpdate {
            field_clock: self.sim.field_clock(),
            coupling_entries,
            snapshot,
            settling,
            command_epoch: self.state.command_epoch,
            pace: self.state.pace.stats(),
        })))
    }
}
