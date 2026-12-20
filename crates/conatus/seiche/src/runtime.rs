#[cfg(feature = "actor")]
use std::sync::mpsc::Receiver;

#[cfg(all(test, feature = "actor"))]
use armillary::Emitter;
#[cfg(feature = "actor")]
use armillary::{ActorHandle, Wake, spawn};
use euclid::default::Point2D;

use crate::{
    AffinitySpring, Basin, CouplingForce, EdgeTopology, FluidParams, LayoutSnapshot, LayoutView,
    NodeCollider, NodeKey, NodeMaterial, SceneEmitter, SceneField, SceneSpec,
};
#[cfg(feature = "engine")]
use crate::{Force, LaggedRepulsion, LaggedStats, Simulation};

pub use seiche_model::pace::TICK_DT;

mod data_command;
mod elapsed;
pub use elapsed::{ElapsedStepConfig, ElapsedStepReport, TICK_DURATION};
#[cfg(feature = "engine")]
mod actor;
mod speed;
#[cfg(feature = "actor")]
#[cfg(feature = "engine")]
use actor::{ActorState, run};
#[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
pub use speed::monotonic_clock;
pub use speed::{
    DEFAULT_BUDGET_SHARE, FALLBACK_DISPLAY_PERIOD, PaceStats, Speed, StepBudget, display_period,
};

mod entry_relay;
mod remote;
pub use remote::Transport;
#[cfg(feature = "engine")]
mod worker;
#[cfg(feature = "engine")]
pub use worker::PhysicsWorker;
#[cfg(feature = "actor")]
mod coupling_trace_delivery;
#[cfg(feature = "actor")]
mod membership_delivery;
#[cfg(feature = "actor")]
pub use membership_delivery::CouplingMembershipDelivery;
#[cfg(all(test, feature = "actor"))]
mod coupling_trace_tests;
mod field_runtime;
#[cfg(all(test, feature = "actor"))]
mod field_runtime_tests;
#[cfg(all(test, feature = "actor"))]
mod entry_relay_tests;
#[cfg(all(test, feature = "engine"))]
mod pause_tests;
#[cfg(all(test, feature = "engine"))]
mod remote_tests;
#[cfg(all(test, feature = "actor"))]
mod retirement_tests;
#[cfg(feature = "actor")]
pub use coupling_trace_delivery::CouplingTraceDelivery;

pub enum PhysicsCommand {
    SyncNodes(Vec<(NodeKey, Point2D<f32>)>),
    SyncNodesRetiring {
        nodes: Vec<(NodeKey, Point2D<f32>)>,
        retired: Vec<NodeKey>,
    },
    SyncEdges(Vec<(NodeKey, NodeKey)>),
    SyncEdgeTopology(EdgeTopology),
    Seed(Vec<(NodeKey, Point2D<f32>)>),
    ResetFieldRuntime(Vec<(NodeKey, Point2D<f32>)>),
    SetCouplingEntryHandler(Option<crate::CouplingEntryHandler>),
    SetCouplingEntryRelay(bool),
    Barrier(u64),
    Pin(NodeKey, Point2D<f32>),
    Unpin(NodeKey),
    Settle(u32),
    Halt,
    SetDragging(bool),
    SetCouplingForces(Vec<CouplingForce>),
    SetCouplingTraceLimit(Option<std::num::NonZeroUsize>),
    SetAffinityForce(Option<AffinitySpring>),
    SetAnchorForce(Option<crate::AnchorSpring>),
#[cfg(feature = "engine")]
    SetForces(Vec<Box<dyn Force>>),
    SetForceSet(seiche_model::ForceSetDescriptor),
#[cfg(feature = "engine")]
    SetLaggedRepulsion {
        solver: Option<Box<dyn LaggedRepulsion>>,
        threshold: usize,
        max_stale_steps: u32,
    },
    SetLinearDamping(f32),
    SetNodeColliders(Vec<(NodeKey, NodeCollider)>),
    SetNodeMaterials(Vec<(NodeKey, NodeMaterial)>),
    SetAxisLocks(Vec<(NodeKey, crate::Axes)>),
    AddSceneBody(NodeCollider, Point2D<f32>, (f32, f32)),
    SetNodesTangible(bool),
    LoadScene(SceneSpec),
    ClearScene,
    SetStaticObstacles(Vec<crate::StaticObstacle>),
    LoadFluid {
        params: FluidParams,
        basin: Basin,
        origin: Point2D<f32>,
        cols: usize,
        rows: usize,
        spacing: f32,
    },
    ClearFluid,
    SetSceneField(Option<SceneField>),
    AddEmitter(SceneEmitter),
    ClearEmitters,
    SetSpeed(Speed),
    SetStepBudget(Option<seiche_model::StepBudgetSpec>),
}

pub struct PhysicsUpdate {
    pub field_clock: crate::FieldClock,
    #[cfg(feature = "actor")]
    pub coupling_membership: Option<CouplingMembershipDelivery>,
    #[cfg(feature = "actor")]
    pub coupling_trace: Option<CouplingTraceDelivery>,
    pub coupling_entries: Vec<seiche_model::CouplingEntryEvent>,
    pub snapshot: LayoutSnapshot,
    pub settling: bool,
    pub command_epoch: u64,
    pub pace: PaceStats,
}

#[cfg(feature = "engine")]
pub struct InlinePhysics {
    sim: Simulation,
    ticks_remaining: u32,
    dragging: bool,
    generation: u64,
    halted: bool,
    pace: speed::Pace,
}

pub(super) enum Link {
    #[cfg(feature = "actor")]
    Thread {
        handle: ActorHandle<PhysicsCommand>,
        updates: Receiver<PhysicsUpdate>,
    },
    Remote(remote::RemoteLink),
}

impl Link {
    pub(super) fn command(&mut self, command: PhysicsCommand) {
        match self {
            #[cfg(feature = "actor")]
            Link::Thread { handle, .. } => {
                handle.command(command);
            },
            Link::Remote(link) => link.command(command),
        }
    }

    pub(super) fn drain(&mut self) -> Vec<PhysicsUpdate> {
        match self {
            #[cfg(feature = "actor")]
            Link::Thread { updates, .. } => std::iter::from_fn(|| updates.try_recv().ok()).collect(),
            Link::Remote(link) => link.drain(),
        }
    }
}

pub struct ActorPhysics {
    field_clock: crate::FieldClock,
    coupling_membership: Option<crate::CouplingMembershipFrame>,
    coupling_trace: Option<crate::CouplingTrace>,
    link: Link,
    settling: bool,
    energy: f32,
    speed: f32,
    command_epoch: u64,
    dial: Speed,
    budget: Option<StepBudget>,
    pace: PaceStats,
    entry: entry_relay::EntryRelay,
}

impl ActorPhysics {
    fn barrier(&mut self) {
        self.command_epoch = self
            .command_epoch
            .checked_add(1)
            .expect("physics epoch exhausted");
        self.link
            .command(PhysicsCommand::Barrier(self.command_epoch));
    }

    fn latest(&mut self) -> (Option<PhysicsUpdate>, Vec<seiche_model::CouplingEntryEvent>) {
        let mut latest = None;
        let mut entries = Vec::new();
        for mut update in self.link.drain() {
            entries.append(&mut update.coupling_entries);
            self.entry.acknowledged(update.command_epoch);
            if update.command_epoch >= self.command_epoch {
                latest = Some(update);
            }
        }
        (latest, entries)
    }
}

#[cfg(feature = "engine")]
fn should_tick(sim: &Simulation, ticks: u32, dragging: bool, halted: bool) -> bool {
    dragging || (!halted && (ticks > 0 || sim.wants_continuous_tick()))
}

pub enum Physics {
#[cfg(feature = "engine")]
    Inline(InlinePhysics),
    Actor(ActorPhysics),
    Remote(ActorPhysics),
}

impl Physics {
    pub fn set_linear_damping(&mut self, damping: f32) {
        match self {
            #[cfg(feature = "engine")]
            Physics::Inline(p) => p.sim.set_linear_damping(damping),
                        Physics::Actor(p) | Physics::Remote(p) => {
                p.link.command(PhysicsCommand::SetLinearDamping(damping));
            },
        }
    }

    pub fn set_node_colliders(&mut self, colliders: Vec<(NodeKey, NodeCollider)>) {
        match self {
            #[cfg(feature = "engine")]
            Physics::Inline(p) => p.sim.set_node_colliders(colliders),
                        Physics::Actor(p) | Physics::Remote(p) => {
                p.link
                    .command(PhysicsCommand::SetNodeColliders(colliders));
            },
        }
    }

    pub fn set_node_materials(&mut self, materials: Vec<(NodeKey, NodeMaterial)>) {
        match self {
            #[cfg(feature = "engine")]
            Physics::Inline(p) => p.sim.set_node_materials(materials),
                        Physics::Actor(p) | Physics::Remote(p) => {
                p.link
                    .command(PhysicsCommand::SetNodeMaterials(materials));
            },
        }
    }

    pub fn add_scene_body(
        &mut self,
        collider: NodeCollider,
        position: Point2D<f32>,
        velocity: (f32, f32),
    ) {
        match self {
            #[cfg(feature = "engine")]
            Physics::Inline(p) => {
                p.sim.add_scene_body(collider, position, velocity);
            },
                        Physics::Actor(p) | Physics::Remote(p) => {
                p.link
                    .command(PhysicsCommand::AddSceneBody(collider, position, velocity));
            },
        }
    }

    pub fn set_nodes_tangible(&mut self, tangible: bool) {
        match self {
            #[cfg(feature = "engine")]
            Physics::Inline(p) => p.sim.set_nodes_tangible(tangible),
                        Physics::Actor(p) | Physics::Remote(p) => {
                p.link.command(PhysicsCommand::SetNodesTangible(tangible));
            },
        }
    }

    pub fn load_scene(&mut self, spec: SceneSpec) {
        match self {
            #[cfg(feature = "engine")]
            Physics::Inline(p) => p.sim.load_scene(&spec),
                        Physics::Actor(p) | Physics::Remote(p) => {
                p.link.command(PhysicsCommand::LoadScene(spec));
            },
        }
    }

    pub fn set_static_obstacles(&mut self, obstacles: Vec<crate::StaticObstacle>) {
        match self {
            #[cfg(feature = "engine")]
            Physics::Inline(p) => p.sim.set_static_obstacles(obstacles),
                        Physics::Actor(p) | Physics::Remote(p) => {
                p.link
                    .command(PhysicsCommand::SetStaticObstacles(obstacles));
            },
        }
    }

    pub fn clear_scene(&mut self) {
        match self {
            #[cfg(feature = "engine")]
            Physics::Inline(p) => p.sim.clear_scene(),
                        Physics::Actor(p) | Physics::Remote(p) => {
                p.link.command(PhysicsCommand::ClearScene);
            },
        }
    }

    pub fn load_fluid(
        &mut self,
        params: FluidParams,
        basin: Basin,
        origin: Point2D<f32>,
        cols: usize,
        rows: usize,
        spacing: f32,
    ) {
        match self {
            #[cfg(feature = "engine")]
            Physics::Inline(p) => p.sim.load_fluid(params, basin, origin, cols, rows, spacing),
                        Physics::Actor(p) | Physics::Remote(p) => {
                p.link.command(PhysicsCommand::LoadFluid {
                    params,
                    basin,
                    origin,
                    cols,
                    rows,
                    spacing,
                });
            },
        }
    }

    pub fn clear_fluid(&mut self) {
        match self {
            #[cfg(feature = "engine")]
            Physics::Inline(p) => p.sim.clear_fluid(),
                        Physics::Actor(p) | Physics::Remote(p) => {
                p.link.command(PhysicsCommand::ClearFluid);
            },
        }
    }

    pub fn set_scene_field(&mut self, field: Option<SceneField>) {
        match self {
            #[cfg(feature = "engine")]
            Physics::Inline(p) => p.sim.set_scene_field(field),
                        Physics::Actor(p) | Physics::Remote(p) => {
                p.link.command(PhysicsCommand::SetSceneField(field));
            },
        }
    }

    pub fn add_emitter(&mut self, spec: SceneEmitter) {
        match self {
            #[cfg(feature = "engine")]
            Physics::Inline(p) => p.sim.add_emitter(spec),
                        Physics::Actor(p) | Physics::Remote(p) => {
                p.link.command(PhysicsCommand::AddEmitter(spec));
            },
        }
    }

    pub fn clear_emitters(&mut self) {
        match self {
            #[cfg(feature = "engine")]
            Physics::Inline(p) => p.sim.clear_emitters(),
                        Physics::Actor(p) | Physics::Remote(p) => {
                p.link.command(PhysicsCommand::ClearEmitters);
            },
        }
    }

    pub fn pin(&mut self, node: NodeKey, position: Point2D<f32>) {
        match self {
            #[cfg(feature = "engine")]
            Physics::Inline(p) => p.sim.pin(node, position),
                        Physics::Actor(p) | Physics::Remote(p) => {
                p.link.command(PhysicsCommand::Pin(node, position));
            },
        }
    }

    pub fn unpin(&mut self, node: NodeKey) {
        match self {
            #[cfg(feature = "engine")]
            Physics::Inline(p) => p.sim.unpin(node),
                        Physics::Actor(p) | Physics::Remote(p) => {
                p.link.command(PhysicsCommand::Unpin(node));
            },
        }
    }

    pub fn set_axis_locks(&mut self, locks: Vec<(NodeKey, crate::Axes)>) {
        match self {
            #[cfg(feature = "engine")]
            Physics::Inline(p) => p.sim.set_axis_locks(locks),
                        Physics::Actor(p) | Physics::Remote(p) => {
                p.link.command(PhysicsCommand::SetAxisLocks(locks));
            },
        }
    }
}

impl ActorPhysics {
    fn fold_latest(&mut self, view: &mut LayoutView) {
        let (latest, entries) = self.latest();
        if let Some(update) = latest {
            view.apply_snapshot(&update.snapshot);
            self.settling = update.settling;
            self.energy = update.snapshot.energy;
            self.speed = update.snapshot.speed;
            self.pace = update.pace;
            self.field_clock = update.field_clock;
            #[cfg(feature = "actor")]
            {
                self.coupling_membership = update
                    .coupling_membership
                    .and_then(|delivery| delivery.read());
                self.coupling_trace = update.coupling_trace.and_then(|delivery| delivery.read());
            }
        }
        if !entries.is_empty() {
            self.entry.dispatch(entries, self.coupling_membership.as_mut());
        }
    }
}

#[path = "runtime/scheduling.rs"]
mod scheduling;

#[path = "runtime/forces.rs"]
mod forces;
