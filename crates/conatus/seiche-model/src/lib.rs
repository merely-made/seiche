pub type NodeKey = petgraph::stable_graph::NodeIndex;

pub const NODE_BODY_RADIUS: f32 = 18.0;

pub const NODE_BODY_DENSITY: f32 = 0.001;

pub mod catalog;
pub mod command;
pub mod composition;
pub mod coupling;
pub mod descriptor;
pub mod edge_topology;
pub mod field_clock;
pub mod fluid;
pub mod node_body;
pub mod observe;
pub mod pace;
pub mod roles;
pub mod scene_spec;
pub mod scenes;
pub mod terms;
pub mod view;
#[cfg(feature = "wire")]
pub mod wire;

pub use catalog::{
    Admission, DENSITY_ADMITS, DENSITY_REFUSAL, OverlayRefusal, PhysicsDepthSource,
    PhysicsKindSource, PhysicsLaw, PhysicsMassSource, PhysicsOverlay,
};
pub use command::{AffinitySpec, AnchorSpec, DataCommand};
pub use composition::{
    CHARGE_BETWEEN_WEIGHT, CompositionRefusal, GroupSource, PhysicsComposition, PhysicsGrouping,
};
pub use coupling::{
    CouplingDescriptor, CouplingEligibility, CouplingEntryEvent, CouplingMembershipCause,
    CouplingSource, CouplingTargetIdentity,
};
pub use descriptor::{
    ForceSetDescriptor, LAW_SEED, LawInputsData, LawSources, MeaningTable,
};
pub use edge_topology::{EdgeIter, EdgeRun, EdgeTopology};
pub use field_clock::FieldClock;
pub use fluid::{Basin, ContactShape, Fluid, FluidContact, FluidParams};
pub use node_body::{NodeCollider, NodeMaterial};
pub use pace::{
    DEFAULT_BUDGET_SHARE, ElapsedStepConfig, ElapsedStepReport, FALLBACK_DISPLAY_PERIOD, PaceStats,
    Speed, StepBudget, StepBudgetSpec, TICK_DT, TICK_DURATION, display_period,
};
pub use roles::{Axes, Role, RoleTable};
pub use scene_spec::{
    JointMotorSpec, SceneBodyId, SceneBodySpec, SceneBodyType, SceneEmitter, SceneField,
    SceneJoint, SceneJointSpec, SceneSpec, StaticObstacle,
};
pub use scenes::{
    ball_and_chain_scene, bridge_scene, chain_scene, cradle_scene, domino_scene, drift_scene,
    drop_bowl_scene, fountain_scene, funnel_scene, galton_scene, mixer_scene, pyramid_scene,
    whirlpool_scene,
};
pub use terms::{
    CONTACTS, Class, Currency, DAMPING, Kernel, Metric, Observable, PIN, State, Term, Topology,
};
pub use view::{LayoutSnapshot, LayoutView, RectSelection, SceneBodyView};
