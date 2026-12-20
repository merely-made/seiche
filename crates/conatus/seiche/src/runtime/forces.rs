use super::*;

impl Physics {
    pub fn sync_nodes(&mut self, nodes: Vec<(NodeKey, Point2D<f32>)>) {
        match self {
            #[cfg(feature = "engine")]
            Physics::Inline(p) => p.sim.sync_nodes(nodes),
                        Physics::Actor(p) | Physics::Remote(p) => {
                p.link.command(PhysicsCommand::SyncNodes(nodes));
            },
        }
    }

    pub fn sync_nodes_retiring(
        &mut self,
        nodes: Vec<(NodeKey, Point2D<f32>)>,
        retired: Vec<NodeKey>,
    ) {
        if retired.is_empty() {
            self.sync_nodes(nodes);
            return;
        }
        match self {
            #[cfg(feature = "engine")]
            Physics::Inline(p) => p.sim.sync_nodes_retiring(nodes, retired),
                        Physics::Actor(p) | Physics::Remote(p) => {
                p.coupling_trace = None;
                p.coupling_membership = None;
                p.link
                    .command(PhysicsCommand::SyncNodesRetiring { nodes, retired });
                p.barrier();
            },
        }
    }

    pub fn sync_edges(&mut self, edges: Vec<(NodeKey, NodeKey)>) {
        self.sync_edge_topology(edges.into_iter().collect());
    }

    pub fn sync_edge_topology(&mut self, topology: EdgeTopology) {
        match self {
            #[cfg(feature = "engine")]
            Physics::Inline(p) => p.sim.sync_edge_topology(topology),
                        Physics::Actor(p) | Physics::Remote(p) => {
                p.link.command(PhysicsCommand::SyncEdgeTopology(topology));
            },
        }
    }

    pub fn seed(&mut self, positions: Vec<(NodeKey, Point2D<f32>)>) {
        match self {
            #[cfg(feature = "engine")]
            Physics::Inline(p) => {
                p.sim.seed_positions(positions);
                p.pace.forget();
            },
                        Physics::Actor(p) | Physics::Remote(p) => {
                p.link.command(PhysicsCommand::Seed(positions));
                p.barrier();
            },
        }
    }

    pub fn set_coupling_forces(&mut self, forces: Vec<CouplingForce>) {
        match self {
            #[cfg(feature = "engine")]
            Physics::Inline(p) => p.sim.set_coupling_forces(forces),
                        Physics::Actor(p) | Physics::Remote(p) => {
                p.coupling_trace = None;
                p.coupling_membership = None;
                let bindings = forces
                    .iter()
                    .map(|force| std::sync::Arc::clone(&force.binding))
                    .collect();
                p.link.command(PhysicsCommand::SetCouplingForces(forces));
                p.barrier();
                p.entry.listed(p.command_epoch, bindings);
            },
        }
    }

    pub fn set_coupling_trace_limit(&mut self, limit: Option<std::num::NonZeroUsize>) {
        match self {
            #[cfg(feature = "engine")]
            Physics::Inline(p) => p.sim.set_coupling_trace_limit(limit),
                        Physics::Actor(p) | Physics::Remote(p) => {
                p.coupling_trace = None;
                p.link
                    .command(PhysicsCommand::SetCouplingTraceLimit(limit));
                p.barrier();
            },
        }
    }

    pub fn coupling_trace(&self) -> Option<&crate::CouplingTrace> {
        match self {
            #[cfg(feature = "engine")]
            Physics::Inline(p) => p.sim.coupling_trace(),
                        Physics::Actor(p) | Physics::Remote(p) => p.coupling_trace.as_ref(),
        }
    }

    pub fn set_affinity_force(&mut self, force: Option<AffinitySpring>) {
        match self {
            #[cfg(feature = "engine")]
            Physics::Inline(p) => p.sim.set_affinity_force(force),
                        Physics::Actor(p) | Physics::Remote(p) => {
                p.link.command(PhysicsCommand::SetAffinityForce(force));
            },
        }
    }

    pub fn set_anchor_force(&mut self, force: Option<crate::AnchorSpring>) {
        match self {
            #[cfg(feature = "engine")]
            Physics::Inline(p) => p.sim.set_anchor_force(force),
                        Physics::Actor(p) | Physics::Remote(p) => {
                p.link.command(PhysicsCommand::SetAnchorForce(force));
            },
        }
    }

#[cfg(feature = "engine")]
    pub fn set_forces(&mut self, forces: Vec<Box<dyn Force>>) {
        match self {
            #[cfg(feature = "engine")]
            Physics::Inline(p) => p.sim.set_forces(forces),
                        Physics::Actor(p) | Physics::Remote(p) => {
                p.link.command(PhysicsCommand::SetForces(forces));
            },
        }
    }

    pub fn set_force_set(&mut self, descriptor: seiche_model::ForceSetDescriptor) {
        match self {
            #[cfg(feature = "engine")]
            Physics::Inline(p) => p
                .sim
                .set_forces(crate::catalog::build_force_set(&descriptor)),
                        Physics::Actor(p) | Physics::Remote(p) => {
                p.link.command(PhysicsCommand::SetForceSet(descriptor));
            },
        }
    }

    pub fn kinetic_energy(&self) -> f32 {
        match self {
            #[cfg(feature = "engine")]
            Physics::Inline(p) => p.sim.kinetic_energy(),
                        Physics::Actor(p) | Physics::Remote(p) => p.energy,
        }
    }

    pub fn force_count(&self) -> usize {
        match self {
            #[cfg(feature = "engine")]
            Physics::Inline(p) => p.sim.force_count(),
                        Physics::Actor(_) | Physics::Remote(_) => 0,
        }
    }

    pub fn anchor_count(&self) -> usize {
        match self {
            #[cfg(feature = "engine")]
            Physics::Inline(p) => p.sim.anchor_count(),
                        Physics::Actor(_) | Physics::Remote(_) => 0,
        }
    }

    pub fn affinity_pair_count(&self) -> usize {
        match self {
            #[cfg(feature = "engine")]
            Physics::Inline(p) => p.sim.affinity_pair_count(),
                        Physics::Actor(_) | Physics::Remote(_) => 0,
        }
    }

#[cfg(feature = "engine")]
    pub fn set_lagged_repulsion(
        &mut self,
        solver: Option<Box<dyn LaggedRepulsion>>,
        threshold: usize,
        max_stale_steps: u32,
    ) {
        match self {
            #[cfg(feature = "engine")]
            Physics::Inline(p) => p
                .sim
                .set_lagged_repulsion(solver, threshold, max_stale_steps),
                        Physics::Actor(p) | Physics::Remote(p) => {
                p.link.command(PhysicsCommand::SetLaggedRepulsion {
                    solver,
                    threshold,
                    max_stale_steps,
                });
            },
        }
    }

#[cfg(feature = "engine")]
    pub fn repulsion_stats(&self) -> Option<LaggedStats> {
        match self {
            #[cfg(feature = "engine")]
            Physics::Inline(p) => p.sim.repulsion_stats(),
                        Physics::Actor(_) | Physics::Remote(_) => None,
        }
    }
}
