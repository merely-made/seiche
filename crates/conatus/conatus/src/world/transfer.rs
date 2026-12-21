use super::*;

impl BodyWorld {
    pub fn change_frame(&mut self, transform: Transform) -> Result<(), BodyError> {
        validate_transform(transform).map_err(BodyError::InvalidQuery)?;
        self.backend.change_frame(transform);
        self.query_stale.extend(self.backend.body_ids());
        self.dirty_bodies.extend(self.backend.body_ids());
        self.bump_revision();
        self.refresh_queries();
        Ok(())
    }

    pub fn transfer_group<K: Ord + Clone>(
        &mut self,
        target: &mut BodyWorld,
        bodies: &BTreeMap<K, BodyId>,
        transform: Transform,
    ) -> Result<BTreeMap<K, BodyId>, BodyError> {
        validate_transform(transform).map_err(BodyError::InvalidQuery)?;
        let group: BTreeSet<_> = bodies.values().copied().collect();
        if group.len() != bodies.len()
            || group.is_empty()
            || !self.backend.matches_gravity(&target.backend, transform)
        {
            return Err(BodyError::InvalidQuery(
                "a transfer needs distinct bodies and consistent gravity",
            ));
        }
        for &body in &group {
            self.ensure_body(body)?
        }
        let crosses = |a: BodyId, b: BodyId| group.contains(&a) != group.contains(&b);
        if self.joints().any(|(_, j)| crosses(j.a, j.b))
            || self
                .active_interactions
                .iter()
                .any(|i| crosses(i.a.body(), i.b.body()))
            || self
                .pending_events
                .iter()
                .any(|e| crosses(e.a.body(), e.b.body()))
        {
            return Err(BodyError::InvalidQuery(
                "a transfer would divide a current contact or joint",
            ));
        }
        let mut ids = BTreeMap::new();
        let mut asleep = Vec::new();
        for &body in &group {
            let mut next = target.reserve_id();
            while group.contains(&next) {
                let slot = &mut target.slots[next.slot() as usize];
                slot.generation = slot.generation.wrapping_add(1).max(1);
                next = BodyId::from_parts(next.slot(), slot.generation);
            }
            if self.state(body).unwrap().sleeping {
                asleep.push(next)
            }
            self.backend
                .copy_to(body, &mut target.backend, next, transform);
            let slot = &mut target.slots[next.slot() as usize];
            slot.occupied = true;
            slot.collider_revisions = self.slots[body.slot() as usize].collider_revisions.clone();
            for part in 0..slot.collider_revisions.len() as u32 {
                if let Some(source) = self.collider_source(ColliderId::new(body, part)) {
                    target.sources.insert(ColliderId::new(next, part), source);
                }
            }
            target.dirty_bodies.insert(next);
            target.query_stale.insert(next);
            ids.insert(body, next);
        }
        target.revision = target.revision.max(self.revision);
        target.bump_revision();
        for (_, joint) in self.joints().filter(|(_, j)| group.contains(&j.a)) {
            let mut next = joint.clone();
            next.a = ids[&joint.a];
            next.b = ids[&joint.b];
            target.spawn_joint(next)?;
        }
        let map = |id: ColliderId| ColliderId::new(ids[&id.body()], id.part());
        self.active_interactions.retain(|i| {
            if !group.contains(&i.a.body()) {
                return true;
            }
            if let Some(key) = InteractionKey::new(i.interaction, map(i.a), map(i.b)) {
                target.active_interactions.insert(key);
            }
            false
        });
        self.pending_events.retain(|e| {
            if !group.contains(&e.a.body()) {
                return true;
            }
            target.pending_events.push(InteractionEvent {
                a: map(e.a),
                b: map(e.b),
                ..*e
            });
            false
        });
        self.pending_voxel_changes.retain_mut(|change| {
            if !group.contains(&change.collider.body()) {
                return true;
            }
            change.collider = map(change.collider);
            target.pending_voxel_changes.push(change.clone());
            false
        });
        for body in group {
            self.despawn(body)?;
        }
        for body in asleep {
            target.backend.sleep(body);
        }
        target.refresh_queries();
        Ok(bodies
            .iter()
            .map(|(key, body)| (key.clone(), ids[body]))
            .collect())
    }
}
