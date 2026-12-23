#![doc(html_root_url = "https://docs.rs/seiche/0.0.1")]
#![cfg_attr(not(feature = "engine"), allow(dead_code, unused_imports))]

#[cfg(feature = "engine")]
use std::collections::HashMap;

#[cfg(feature = "engine")]
use euclid::default::{Box2D, Point2D};
#[cfg(feature = "engine")]
use rapier2d::prelude::*;

pub use seiche_model::NodeKey;

pub use seiche_model::edge_topology;
pub use seiche_model::{EdgeIter, EdgeRun, EdgeTopology};

pub mod runtime;
#[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
pub use runtime::monotonic_clock;
pub use runtime::{
    DEFAULT_BUDGET_SHARE, ElapsedStepConfig, ElapsedStepReport, FALLBACK_DISPLAY_PERIOD, PaceStats,
    Physics, PhysicsCommand, PhysicsUpdate, Speed, StepBudget, TICK_DT, TICK_DURATION, Transport,
    display_period,
};
#[cfg(feature = "engine")]
pub use runtime::PhysicsWorker;
pub use seiche_model::wire;
pub use seiche_model::{DataCommand, ForceSetDescriptor, LawInputsData};

pub mod instruments;
pub mod terms;
pub mod vector;
pub use seiche_model::terms::{
    Class, Currency, Kernel, Metric, Observable, State, Term, Topology,
};
pub use terms::{Declared, Layout};

pub mod compose;
pub mod grouped;
pub use seiche_model::observe;
pub mod scale;
pub mod spec;
pub mod weighted;
pub use compose::Admission;
pub use grouped::{Partition, Spread};
pub use grouped::{Grouped};
pub use spec::{DynamicsSpec, SpecCatalog, SpecError};
pub use weighted::Weighted;

#[cfg(feature = "engine")]
mod near;

pub mod forces;
pub use forces::{Boundary, EdgeSpring, NodeExclusion};

pub mod laws;
pub mod overlays;
pub mod catalog;
pub use laws::{
    Anneal, Boids, CounterDamping, Density, DensityGrid, DensityMedium, DensityStop, Gravity, Hold,
    Kuramoto, LinLogForce, MagneticSpring, ParticleLife, StressSpring, graph_distances,
};
pub use overlays::{
    DegreeRepulsion, DepthGravity, DomainCluster, GravityLocus, GridSnap, HubGravity,
};

pub mod tensor_forces;
pub use tensor_forces::{
    NodeExclusionParams, RepulsionInputError, RepulsionParams, node_exclusion_reference,
    repulsion_reference,
};
#[cfg(feature = "tensor-burn")]
pub use tensor_forces::{node_exclusion, repulsion};
#[cfg(feature = "tensor-burn-wgpu")]
pub use tensor_forces::{node_exclusion_wgpu_roundtrip, repulsion_wgpu_roundtrip};

#[cfg(feature = "engine")]
pub mod lagged;
#[cfg(feature = "engine")]
pub use lagged::{
    DEFAULT_MAX_STALE_STEPS, LaggedLane, LaggedRepulsion, LaggedStats, Repulsion, RepulsionRoute,
};

#[cfg(feature = "gpu")]
pub mod gpu;

pub mod barnes_hut;
pub use barnes_hut::{BarnesHutConfig, BarnesHutRepulsion, repulsion_forces};

pub mod coupling_force;
pub mod coupling_membership;
pub mod coupling_trace;
pub mod field_clock;
pub use coupling_force::{CouplingEffect, CouplingEvaluation, CouplingForce, CouplingInertReason};
pub use coupling_membership::{
    CouplingEligibility, CouplingEntryHandler, CouplingEntryOutcome, CouplingMembershipCause,
    CouplingMembershipChange, CouplingMembershipFrame, CouplingMembershipReport,
};
pub use coupling_trace::{
    CouplingAppliedEffect, CouplingBinding, CouplingBodyState, CouplingSource,
    CouplingTargetIdentity, CouplingTrace, CouplingTraceRecord, CouplingTraceSession,
};
pub use field_clock::FieldClock;

pub mod affinity_force;
pub use affinity_force::{
    AffinitySpring, DEFAULT_AFFINITY_REST_LENGTH, DEFAULT_AFFINITY_STIFFNESS,
};

pub mod anchor_force;
pub use anchor_force::{AnchorSpring, DEFAULT_ANCHOR_SLACK, DEFAULT_ANCHOR_STIFFNESS};

pub mod roles;
pub use roles::{Axes, Role, RoleTable};
#[cfg(feature = "engine")]
pub mod settle;
#[cfg(feature = "engine")]
pub use settle::{DynamicsRunner, SettleEnd, SettleError, SettleReport, settle};

pub use seiche_model::fluid;
pub use seiche_model::{Basin, ContactShape, Fluid, FluidContact, FluidParams};

pub use seiche_model::scenes;
pub use seiche_model::{
    ball_and_chain_scene, bridge_scene, chain_scene, cradle_scene, domino_scene, drift_scene,
    drop_bowl_scene, fountain_scene, funnel_scene, galton_scene, mixer_scene, pyramid_scene,
    whirlpool_scene,
};

#[cfg(feature = "engine")]
use seiche_model::scene_spec;
pub use seiche_model::{
    JointMotorSpec, SceneBodyId, SceneBodySpec, SceneBodyType, SceneEmitter, SceneField,
    SceneJoint, SceneJointSpec, SceneSpec,
};

#[cfg(feature = "engine")]
mod node_body;
#[cfg(feature = "engine")]
mod obstacles;
pub use seiche_model::StaticObstacle;
pub use seiche_model::{NodeCollider, NodeMaterial};

#[cfg(feature = "engine")]
mod sift;
#[cfg(feature = "engine")]
pub use sift::Kinds;

#[cfg(feature = "engine")]
mod sync;

#[cfg(feature = "engine")]
mod propose;
#[cfg(feature = "engine")]
pub use propose::Support;

#[cfg(feature = "engine")]
mod scene_sim;

#[cfg(feature = "engine")]
mod fluid_coupling;

#[cfg(feature = "engine")]
mod field;
#[cfg(feature = "engine")]
pub use field::SceneFieldTerms;

#[cfg(feature = "engine")]
mod emitter;
#[cfg(feature = "engine")]
use emitter::LiveEmitter;

#[cfg(feature = "engine")]
mod query;

pub use seiche_model::view;
pub use seiche_model::{LayoutSnapshot, LayoutView, RectSelection, SceneBodyView};

pub use seiche_model::{
    DENSITY_ADMITS, DENSITY_REFUSAL, OverlayRefusal, PhysicsDepthSource, PhysicsKindSource,
    PhysicsLaw, PhysicsMassSource, PhysicsOverlay,
};
pub use seiche_model::{
    CHARGE_BETWEEN_WEIGHT, CompositionRefusal, GroupSource, PhysicsComposition, PhysicsGrouping,
};
pub use seiche_model::{NODE_BODY_DENSITY, NODE_BODY_RADIUS};

#[cfg(feature = "engine")]
const DEFAULT_LINEAR_DAMPING: f32 = 2.5;

#[cfg(feature = "engine")]
const DEFAULT_ANGULAR_DAMPING: f32 = 4.0;

#[cfg(feature = "engine")]
const SCENE_BODY_CAP: usize = 200;

#[cfg(feature = "engine")]
const NODE_GROUP: Group = Group::GROUP_1;
#[cfg(feature = "engine")]
const SCENE_GROUP: Group = Group::GROUP_2;

#[cfg(feature = "engine")]
fn scene_groups() -> InteractionGroups {
    InteractionGroups::new(
        SCENE_GROUP,
        SCENE_GROUP | NODE_GROUP,
        InteractionTestMode::And,
    )
}

pub trait Force: Declared + Send {
    #[cfg(feature = "engine")]
    fn apply(&self, ctx: &mut ForceContext<'_>, dt: f32);

    fn wants_tick(&self) -> bool {
        false
    }
}

#[cfg(feature = "engine")]
#[derive(Clone, Copy, Debug)]
pub struct RepulsionRequest {
    pub strength: f32,
    pub cutoff: f32,
    pub min_distance: f32,
}

#[cfg(feature = "engine")]
#[derive(Clone, Debug)]
pub struct RepulsionForces {
    x: Vec<f32>,
    y: Vec<f32>,
}

#[cfg(feature = "engine")]
impl RepulsionForces {
    pub fn new(expected: usize, x: Vec<f32>, y: Vec<f32>) -> Result<Self, RepulsionSolverError> {
        if x.len() != expected || y.len() != expected {
            return Err(RepulsionSolverError::OutputLength {
                expected,
                x: x.len(),
                y: y.len(),
            });
        }
        for (index, value) in x.iter().enumerate() {
            if !value.is_finite() {
                return Err(RepulsionSolverError::NonFinite {
                    index,
                    component: RepulsionComponent::X,
                });
            }
        }
        for (index, value) in y.iter().enumerate() {
            if !value.is_finite() {
                return Err(RepulsionSolverError::NonFinite {
                    index,
                    component: RepulsionComponent::Y,
                });
            }
        }
        Ok(Self { x, y })
    }

    pub fn components(&self) -> (&[f32], &[f32]) {
        (&self.x, &self.y)
    }
}

#[cfg(feature = "engine")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RepulsionComponent {
    X,
    Y,
}

#[cfg(feature = "engine")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RepulsionSolverError {
    OutputLength {
        expected: usize,
        x: usize,
        y: usize,
    },
    NonFinite {
        index: usize,
        component: RepulsionComponent,
    },
    Backend(String),
}

#[cfg(feature = "engine")]
impl std::fmt::Display for RepulsionSolverError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::OutputLength { expected, x, y } => write!(
                formatter,
                "repulsion solver returned {x} x-forces and {y} y-forces for {expected} bodies"
            ),
            Self::NonFinite { index, component } => {
                write!(
                    formatter,
                    "repulsion solver returned non-finite {component:?} force at {index}"
                )
            },
            Self::Backend(error) => write!(formatter, "repulsion solver failed: {error}"),
        }
    }
}

#[cfg(feature = "engine")]
impl std::error::Error for RepulsionSolverError {}

#[cfg(feature = "engine")]
pub type RepulsionSolver = std::sync::Arc<
    dyn Fn(&[f32], &[f32], RepulsionRequest) -> Result<RepulsionForces, RepulsionSolverError>
        + Send
        + Sync,
>;

#[cfg(feature = "engine")]
pub const DEFAULT_GPU_REPULSION_THRESHOLD: usize = 1_000;

#[cfg(feature = "engine")]
pub struct ForceContext<'a> {
    pub bodies: &'a mut RigidBodySet,
    pub colliders: &'a ColliderSet,
    pub joints: &'a mut ImpulseJointSet,
    pub bodies_by_node: &'a HashMap<NodeKey, RigidBodyHandle>,
    pub edges: &'a [(NodeKey, NodeKey)],
    pub repulsion: Option<&'a mut Repulsion>,
    pub step: u64,
    pub field_clock: FieldClock,
}

#[cfg(feature = "engine")]
pub struct Simulation {
    pipeline: PhysicsPipeline,
    parameters: IntegrationParameters,
    gravity: Vector,
    islands: IslandManager,
    broad_phase: DefaultBroadPhase,
    narrow_phase: NarrowPhase,
    bodies: RigidBodySet,
    colliders: ColliderSet,
    impulse_joints: ImpulseJointSet,
    multibody_joints: MultibodyJointSet,
    soft_bodies: SoftBodySet,
    ccd_solver: CCDSolver,
    bodies_by_node: HashMap<NodeKey, RigidBodyHandle>,
    static_obstacles: Vec<RigidBodyHandle>,
    edges: EdgeTopology,
    forces: Vec<Box<dyn Force>>,
    coupling_forces: Vec<CouplingForce>,
    coupling_trace_session: CouplingTraceSession,
    coupling_trace_limit: Option<std::num::NonZeroUsize>,
    coupling_trace: Option<CouplingTrace>,
    coupling_binding_generation: u64,
    field_clock: FieldClock,
    coupling_membership: coupling_membership::MembershipRuntime,
    coupling_membership_frame: Option<CouplingMembershipFrame>,
    coupling_entry_handler: Option<CouplingEntryHandler>,
    coupling_entry_relay: bool,
    coupling_entry_events: Vec<seiche_model::CouplingEntryEvent>,
    affinity_force: Option<AffinitySpring>,
    anchor_force: Option<AnchorSpring>,
    repulsion: Option<Repulsion>,
    steps: u64,
    linear_damping: f32,
    scene_bodies: HashMap<SceneBodyId, (RigidBodyHandle, NodeCollider)>,
    scene_sprites: HashMap<SceneBodyId, String>,
    next_scene_id: u64,
    scene_perpetual: bool,
    fluid: Option<Fluid>,
    nodes_tangible: bool,
    sift: sift::Sift,
    node_materials: HashMap<NodeKey, NodeMaterial>,
    scene_field: Option<SceneField>,
    emitters: Vec<LiveEmitter>,
}

#[cfg(feature = "engine")]
impl Default for Simulation {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(feature = "engine")]
const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<Simulation>();
    assert_send::<LayoutSnapshot>();
};

#[cfg(all(test, feature = "engine"))]
mod tests;

#[cfg(all(test, feature = "engine"))]
mod edge_topology_tests;

#[cfg(all(test, feature = "engine"))]
mod view_tests;

#[cfg(all(test, feature = "engine"))]
mod lagged_tests;

#[cfg(all(test, feature = "engine"))]
mod scene_tests;

#[cfg(all(test, feature = "engine"))]
mod scene_catalog_tests;

#[cfg(all(test, feature = "engine"))]
mod field_runtime_tests;

#[cfg(feature = "engine")]
#[path = "simulation.rs"]
mod simulation;
