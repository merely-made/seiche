use std::num::NonZeroUsize;

use euclid::default::Point2D;

use crate::{
    Axes, Basin, CouplingDescriptor, EdgeTopology, FluidParams, ForceSetDescriptor, NodeCollider, NodeKey,
    NodeMaterial, SceneEmitter, SceneField, SceneSpec, Speed, StaticObstacle, StepBudgetSpec,
};

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AnchorSpec {
    pub anchors: Vec<(NodeKey, (f32, f32))>,
    pub stiffness: f32,
    pub slack: f32,
}

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AffinitySpec {
    pub pairs: Vec<(NodeKey, NodeKey, f32)>,
    pub stiffness: f32,
    pub rest_length: f32,
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum DataCommand {
    SyncNodes(Vec<(NodeKey, Point2D<f32>)>),
    SyncNodesRetiring {
        nodes: Vec<(NodeKey, Point2D<f32>)>,
        retired: Vec<NodeKey>,
    },
    SyncEdges(Vec<(NodeKey, NodeKey)>),
    SyncEdgeTopology(EdgeTopology),
    Seed(Vec<(NodeKey, Point2D<f32>)>),
    ResetFieldRuntime(Vec<(NodeKey, Point2D<f32>)>),
    Barrier(u64),
    Pin(NodeKey, Point2D<f32>),
    Unpin(NodeKey),
    Settle(u32),
    Halt,
    SetDragging(bool),
    SetCouplingTraceLimit(Option<NonZeroUsize>),
    SetAffinityForce(Option<AffinitySpec>),
    SetAnchorForce(Option<AnchorSpec>),
    SetLinearDamping(f32),
    SetNodeColliders(Vec<(NodeKey, NodeCollider)>),
    SetNodeMaterials(Vec<(NodeKey, NodeMaterial)>),
    SetAxisLocks(Vec<(NodeKey, Axes)>),
    AddSceneBody(NodeCollider, Point2D<f32>, (f32, f32)),
    SetNodesTangible(bool),
    LoadScene(SceneSpec),
    ClearScene,
    SetStaticObstacles(Vec<StaticObstacle>),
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
    SetForceSet(ForceSetDescriptor),
    SetCouplingForces(Vec<CouplingDescriptor>),
    SetCouplingEntryRelay(bool),
    SetStepBudget(Option<StepBudgetSpec>),
}
