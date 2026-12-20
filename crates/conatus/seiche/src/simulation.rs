use super::*;

impl Simulation {
    pub fn new() -> Self {
        let mut parameters = IntegrationParameters::default();
        parameters.dt = 1.0 / 60.0;
        Self {
            pipeline: PhysicsPipeline::new(),
            parameters,
            gravity: Vector::ZERO,
            islands: IslandManager::new(),
            broad_phase: DefaultBroadPhase::new(),
            narrow_phase: NarrowPhase::new(),
            bodies: RigidBodySet::new(),
            colliders: ColliderSet::new(),
            impulse_joints: ImpulseJointSet::new(),
            multibody_joints: MultibodyJointSet::new(),
            soft_bodies: SoftBodySet::new(),
            ccd_solver: CCDSolver::new(),
            bodies_by_node: HashMap::new(),
            static_obstacles: Vec::new(),
            edges: EdgeTopology::default(),
            forces: Vec::new(),
            coupling_forces: Vec::new(),
            coupling_trace_session: CouplingTraceSession::new(),
            coupling_trace_limit: None,
            coupling_trace: None,
            coupling_binding_generation: 0,
            field_clock: FieldClock::default(),
            coupling_membership: Default::default(),
            coupling_membership_frame: None,
            coupling_entry_handler: None,
            coupling_entry_relay: false,
            coupling_entry_events: Vec::new(),
            affinity_force: None,
            anchor_force: None,
            repulsion: None,
            steps: 0,
            linear_damping: DEFAULT_LINEAR_DAMPING,
            scene_bodies: HashMap::new(),
            scene_sprites: HashMap::new(),
            next_scene_id: 0,
            scene_perpetual: false,
            fluid: None,
            nodes_tangible: false,
            sift: sift::Sift::default(),
            node_materials: HashMap::new(),
            scene_field: None,
            emitters: Vec::new(),
        }
    }

    pub fn linear_damping(&self) -> f32 {
        self.linear_damping
    }

    pub fn set_linear_damping(&mut self, damping: f32) {
        self.linear_damping = damping;
        for (_, body) in self.bodies.iter_mut() {
            body.set_linear_damping(damping);
        }
    }

    pub fn add_force<F: Force + 'static>(&mut self, force: F) {
        self.forces.push(Box::new(force));
    }

    pub fn set_forces(&mut self, forces: Vec<Box<dyn Force>>) {
        self.forces = forces;
    }

    pub fn clear_forces(&mut self) {
        self.forces.clear();
    }

    pub fn force_count(&self) -> usize {
        self.forces.len()
    }

    pub fn velocity_of(&self, node: NodeKey) -> Option<Vector> {
        self.bodies_by_node
            .get(&node)
            .and_then(|&handle| self.bodies.get(handle))
            .map(|body| body.linvel())
    }

    pub fn rms_speed(&self) -> f32 {
        let (sum, n) = self
            .bodies_by_node
            .values()
            .filter_map(|&handle| self.bodies.get(handle))
            .fold((0.0_f32, 0_u32), |(sum, n), body| {
                let v = body.linvel();
                (sum + v.x * v.x + v.y * v.y, n + 1)
            });
        if n == 0 { 0.0 } else { (sum / n as f32).sqrt() }
    }

    pub fn kinetic_energy(&self) -> f32 {
        self.bodies_by_node
            .values()
            .filter_map(|&handle| self.bodies.get(handle))
            .map(|body| {
                let v = body.linvel();
                0.5 * body.mass() * (v.x * v.x + v.y * v.y)
            })
            .sum()
    }

    pub fn set_coupling_forces(&mut self, forces: Vec<CouplingForce>) {
        self.coupling_binding_generation = self
            .coupling_binding_generation
            .checked_add(1)
            .expect("coupling binding generation exhausted");
        self.coupling_membership.retain_bindings(
            forces
                .iter()
                .map(|force| std::sync::Arc::clone(&force.binding)),
        );
        self.coupling_forces = forces;
        self.coupling_membership_frame = None;
        self.coupling_trace = None;
    }

    pub fn coupling_force_count(&self) -> usize {
        self.coupling_forces.len()
    }

    pub fn set_repulsion_solver(&mut self, solver: Option<RepulsionSolver>, threshold: usize) {
        self.repulsion = solver.map(|solver| Repulsion {
            route: RepulsionRoute::Sync(solver),
            threshold: threshold.max(1),
        });
    }

    pub fn set_lagged_repulsion(
        &mut self,
        solver: Option<Box<dyn LaggedRepulsion>>,
        threshold: usize,
        max_stale_steps: u32,
    ) {
        self.repulsion = solver.map(|solver| Repulsion {
            route: RepulsionRoute::Lagged(LaggedLane::new(solver, max_stale_steps)),
            threshold: threshold.max(1),
        });
    }

    pub fn repulsion_stats(&self) -> Option<LaggedStats> {
        self.repulsion.as_ref().and_then(Repulsion::stats)
    }

    pub fn set_affinity_force(&mut self, force: Option<AffinitySpring>) {
        self.affinity_force = force;
    }

    pub fn set_anchor_force(&mut self, force: Option<AnchorSpring>) {
        self.anchor_force = force;
    }

    pub fn anchor_count(&self) -> usize {
        self.anchor_force.as_ref().map_or(0, AnchorSpring::len)
    }

    pub fn affinity_pair_count(&self) -> usize {
        self.affinity_force
            .as_ref()
            .map_or(0, AffinitySpring::pair_count)
    }

    pub fn view(&self) -> LayoutView {
        let mut view =
            LayoutView::from_parts(self.positions(), std::iter::empty(), NODE_BODY_RADIUS);
        view.set_edge_topology(self.edges.clone());
        view
    }

    pub fn snapshot(&self, generation: u64) -> LayoutSnapshot {
        LayoutSnapshot {
            positions: self.positions().collect(),
            scene: self.scene_bodies().collect(),
            fluid: self
                .fluid
                .as_ref()
                .map(|f| f.positions().collect())
                .unwrap_or_default(),
            fluid_radius: self
                .fluid
                .as_ref()
                .map(|f| f.params().particle_radius)
                .unwrap_or(0.0),
            energy: self.kinetic_energy(),
            speed: self.rms_speed(),
            generation,
        }
    }

    pub fn refresh_spatial_index(&mut self) {}

    pub fn hit_test(&self, point: Point2D<f32>) -> Option<NodeKey> {
        let r2 = NODE_BODY_RADIUS * NODE_BODY_RADIUS;
        self.positions()
            .find(|(_, p)| (*p - point).square_length() <= r2)
            .map(|(node, _)| node)
    }

    pub fn cull_aabb(&self, region: Box2D<f32>) -> Vec<NodeKey> {
        let r = NODE_BODY_RADIUS;
        self.positions()
            .filter(|(_, p)| {
                Box2D::new(
                    Point2D::new(p.x - r, p.y - r),
                    Point2D::new(p.x + r, p.y + r),
                )
                .intersects(&region)
            })
            .map(|(node, _)| node)
            .collect()
    }

    pub fn tick(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        self.coupling_trace = self.coupling_trace_limit.map(|limit| CouplingTrace {
            session: self.coupling_trace_session.clone(),
            step: self.steps,
            clock: self.field_clock,
            dt,
            binding_generation: self.coupling_binding_generation,
            records: Vec::new(),
            omitted: 0,
            limit,
        });
        self.coupling_membership_frame = Some(CouplingMembershipFrame {
            session: self.coupling_trace_session.clone(),
            step: self.steps,
            clock: self.field_clock,
            binding_generation: self.coupling_binding_generation,
            reports: Vec::new(),
        });
        self.parameters.dt = dt;

        self.step_emitters(dt);

        if !self.forces.is_empty()
            || !self.coupling_forces.is_empty()
            || self.affinity_force.is_some()
            || self.anchor_force.is_some()
            || self.scene_field.is_some()
        {
            for (_, body) in self.bodies.iter_mut() {
                body.reset_forces(false);
            }
            let edges: Vec<_> = self.edges.iter().copied().collect();
            let mut ctx = ForceContext {
                bodies: &mut self.bodies,
                colliders: &self.colliders,
                joints: &mut self.impulse_joints,
                bodies_by_node: &self.bodies_by_node,
                edges: &edges,
                repulsion: self.repulsion.as_mut(),
                step: self.steps,
                field_clock: self.field_clock,
            };
            for force in &self.forces {
                force.apply(&mut ctx, dt);
            }
            for (index, force) in self.coupling_forces.iter().enumerate() {
                let samples = force.sample_points(&ctx);
                if let Some(frame) = &mut self.coupling_membership_frame {
                    let first = frame.reports.len();
                    self.coupling_membership.observe(
                        &force.binding,
                        &samples,
                        ctx.bodies_by_node,
                        frame,
                        self.coupling_entry_handler.as_ref(),
                        self.coupling_entry_relay,
                    );
                    if self.coupling_entry_relay {
                        self.coupling_entry_events.extend(
                            frame.reports[first..]
                                .iter()
                                .filter(|report| {
                                    report.entry_action == crate::CouplingEntryOutcome::Pending
                                })
                                .map(|report| report.entry_event(index)),
                        );
                    }
                }
                if let Some(trace) = &mut self.coupling_trace {
                    force.apply_traced(&mut ctx, dt, index, trace, &samples);
                } else {
                    force.apply_samples(&mut ctx, dt, &samples);
                }
            }
            if let Some(force) = &self.affinity_force {
                force.apply(&mut ctx, dt);
            }
            if let Some(force) = &self.anchor_force {
                force.apply(&mut ctx, dt);
            }
        }

        self.apply_scene_field();

        let physics_hooks = ();
        let event_handler = ();
        self.pipeline.step(
            self.gravity,
            &self.parameters,
            &mut self.islands,
            &mut self.broad_phase,
            &mut self.narrow_phase,
            &mut self.bodies,
            &mut self.colliders,
            &mut self.impulse_joints,
            &mut self.multibody_joints,
            &mut self.soft_bodies,
            &mut self.ccd_solver,
            &physics_hooks,
            &event_handler,
        );

        if let Some(fluid) = &mut self.fluid {
            fluid.step(dt);
        }
        self.couple_fluid_to_bodies();
        self.steps += 1;
        if !self.field_clock.paused {
            self.field_clock.elapsed += f64::from(dt);
        }
        self.coupling_membership.finish_tick();
    }

    pub fn is_at_rest(&self, velocity_epsilon: f32) -> bool {
        let eps_sq = velocity_epsilon * velocity_epsilon;
        for (_, body) in self.bodies.iter() {
            let v = body.linvel();
            if v.x * v.x + v.y * v.y > eps_sq {
                return false;
            }
        }
        true
    }

    pub fn pin(&mut self, node: NodeKey, position: Point2D<f32>) {
        let Some(handle) = self.bodies_by_node.get(&node).copied() else {
            return;
        };
        let Some(body) = self.bodies.get_mut(handle) else {
            return;
        };
        body.set_body_type(RigidBodyType::KinematicPositionBased, true);
        body.set_next_kinematic_translation(Vector::new(position.x, position.y));
    }

    pub fn unpin(&mut self, node: NodeKey) {
        let Some(handle) = self.bodies_by_node.get(&node).copied() else {
            return;
        };
        let Some(body) = self.bodies.get_mut(handle) else {
            return;
        };
        body.set_body_type(RigidBodyType::Dynamic, true);
    }
}
