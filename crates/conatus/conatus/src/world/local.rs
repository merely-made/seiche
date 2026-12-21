use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SourceStamp {
    pub branch: u64,
    pub source: u64,
    pub generation: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub min: [i64; 3],
    pub max: [i64; 3],
    pub start: u64,
    pub end: u64,
}

impl Span {
    pub fn contains(self, other: Self) -> bool {
        self.start <= other.start
            && other.start < other.end
            && other.end <= self.end
            && (0..3).all(|i| {
                self.min[i] <= other.min[i]
                    && other.min[i] < other.max[i]
                    && other.max[i] <= self.max[i]
            })
    }
    pub fn swept(self, travel: [i64; 3], margin: [u64; 3]) -> Option<Self> {
        if !self.contains(self) {
            return None;
        }
        let mut result = self;
        for i in 0..3 {
            result.min[i] = self.min[i]
                .checked_add(travel[i].min(0))?
                .checked_sub_unsigned(margin[i])?;
            result.max[i] = self.max[i]
                .checked_add(travel[i].max(0))?
                .checked_add_unsigned(margin[i])?;
        }
        Some(result)
    }
    pub fn touches(self, other: Self) -> bool {
        self.start < other.end
            && other.start < self.end
            && (0..3).all(|i| self.min[i] <= other.max[i] && other.min[i] <= self.max[i])
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocalFrame {
    pub origin: [i64; 3],
    pub axes: [i8; 3],
    pub clearance: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NativePoint {
    pub cell: [i64; 3],
    pub fraction: [f32; 3],
}

impl LocalFrame {
    fn valid(self) -> bool {
        let mut axes = self.axes.map(i8::unsigned_abs);
        axes.sort_unstable();
        axes == [1, 2, 3] && self.clearance.is_finite() && self.clearance > 0.0
    }
    pub fn direction(self, v: [f32; 3]) -> Result<[f32; 3], BodyError> {
        if !self.valid() || !finite3(v) {
            return Err(BodyError::InvalidQuery("invalid local frame or direction"));
        }
        Ok(self
            .axes
            .map(|axis| v[axis.unsigned_abs() as usize - 1] * f32::from(axis.signum())))
    }
    pub fn native_direction(self, v: [f32; 3]) -> Result<[f32; 3], BodyError> {
        if !self.valid() || !finite3(v) {
            return Err(BodyError::InvalidQuery("invalid local frame or direction"));
        }
        let mut out = [0.0; 3];
        for (i, axis) in self.axes.into_iter().enumerate() {
            out[axis.unsigned_abs() as usize - 1] = v[i] * f32::from(axis.signum());
        }
        Ok(out)
    }
    pub fn local(self, p: NativePoint) -> Result<[f32; 3], BodyError> {
        let mut v = [0.; 3];
        for (i, out) in v.iter_mut().enumerate() {
            let delta = p.cell[i]
                .checked_sub(self.origin[i])
                .ok_or(BodyError::InvalidQuery("frame subtraction overflow"))?;
            if !(0.0..1.0).contains(&p.fraction[i]) {
                return Err(BodyError::InvalidQuery("invalid subcell offset"));
            }
            *out = delta as f32 + p.fraction[i];
            if out.abs().next_up() - out.abs() > self.clearance
                || (*out as f64 - (delta as f64 + f64::from(p.fraction[i]))).abs()
                    > f64::from(self.clearance)
            {
                return Err(BodyError::InvalidQuery("rebase before using this position"));
            }
        }
        self.direction(v)
    }
    pub fn native(self, v: [f32; 3]) -> Result<NativePoint, BodyError> {
        let p = self.native_direction(v)?;
        let mut cell = self.origin;
        for i in 0..3 {
            if p[i].abs().next_up() - p[i].abs() > self.clearance || p[i].abs() >= i64::MAX as f32 {
                return Err(BodyError::InvalidQuery("outside local precision"));
            }
            cell[i] = cell[i]
                .checked_add(p[i].floor() as i64)
                .ok_or(BodyError::InvalidQuery("frame addition overflow"))?;
        }
        Ok(NativePoint {
            cell,
            fraction: p.map(|n| n - n.floor()),
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Coverage {
    pub frame: LocalFrame,
    pub span: Span,
    pub sources: BTreeMap<ColliderId, SourceStamp>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LocatedHit {
    pub collider: ColliderId,
    pub source: SourceStamp,
    pub interval: Span,
    pub point: NativePoint,
    pub normal: [f32; 3],
    pub velocity: [f32; 3],
    pub distance: f32,
}

pub struct Neighborhood<'a> {
    world: &'a BodyWorld,
    cover: &'a Coverage,
    needed: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fall {
    pub body: BodyId,
    pub support: ColliderId,
    pub sweep: Span,
    pub landing: Vec<[i64; 3]>,
    pub arrival: std::ops::RangeInclusive<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Consequences {
    pub stable_support: bool,
    pub scheduled_change: bool,
    pub wakes: bool,
    pub interrupts: bool,
    pub transfers: bool,
    pub other_hazard: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Detailed {
    Unknown,
    Changed,
    Contact,
    Hazard,
    Unstable,
}

impl BodyWorld {
    pub fn collider_source(&self, id: ColliderId) -> Option<SourceStamp> {
        self.sources.get(&id).copied()
    }

    pub fn edit_from(
        &mut self,
        id: ColliderId,
        previous: Option<SourceStamp>,
        source: SourceStamp,
        edits: impl IntoIterator<Item = VoxelEdit>,
    ) -> Result<VoxelEditSummary, BodyError> {
        if previous != self.collider_source(id)
            || previous.is_some_and(|p| {
                p.branch != source.branch
                    || p.source != source.source
                    || p.generation >= source.generation
            })
        {
            return Err(BodyError::InvalidQuery("stale collider source"));
        }
        let summary = self.edit_voxels(id, edits)?;
        self.sources.insert(id, source);
        Ok(summary)
    }

    pub fn neighborhood<'a>(
        &'a mut self,
        cover: &'a Coverage,
        needed: Span,
    ) -> Result<Neighborhood<'a>, BodyError> {
        if !cover.span.contains(needed) || !cover.frame.valid() || cover.sources.is_empty() {
            return Err(BodyError::InvalidQuery("incomplete spatial coverage"));
        }
        for p in [needed.min, needed.max] {
            cover.frame.local(NativePoint {
                cell: p,
                fraction: [0.; 3],
            })?;
        }
        for (id, source) in &cover.sources {
            if self.collider_source(*id) != Some(*source) {
                return Err(BodyError::InvalidQuery("stale collider source"));
            }
        }
        self.refresh_queries();
        Ok(Neighborhood {
            world: self,
            cover,
            needed,
        })
    }

    pub fn isolated_fall(
        &mut self,
        cover: &Coverage,
        fall: &Fall,
        effects: Option<Consequences>,
    ) -> Result<(), Detailed> {
        let Some(effects) = effects else {
            return Err(Detailed::Unknown);
        };
        if !effects.stable_support {
            return Err(Detailed::Unstable);
        }
        if effects.scheduled_change
            || effects.wakes
            || effects.interrupts
            || effects.transfers
            || effects.other_hazard
        {
            return Err(Detailed::Hazard);
        }
        if !cover.span.contains(fall.sweep)
            || fall.landing.is_empty()
            || fall.arrival.is_empty()
            || *fall.arrival.start() < fall.sweep.start
            || *fall.arrival.end() >= fall.sweep.end
            || !self.contains(fall.body)
            || !cover.sources.contains_key(&fall.support)
            || self
                .joints()
                .any(|(_, j)| j.a == fall.body || j.b == fall.body)
        {
            return Err(Detailed::Unknown);
        }
        let frame = cover.frame;
        let local = |cell| {
            frame
                .local(NativePoint {
                    cell,
                    fraction: [0.; 3],
                })
                .map_err(|_| Detailed::Unknown)
        };
        let a = local(fall.sweep.min)?;
        let b = local(fall.sweep.max)?;
        let center = std::array::from_fn(|i| (a[i] + b[i]) * 0.5);
        let half = std::array::from_fn(|i| (a[i] - b[i]).abs() * 0.5);
        self.neighborhood(cover, fall.sweep)
            .map_err(|_| Detailed::Changed)?;
        let filter = SpatialFilter {
            exclude_body: Some(fall.body),
            include_sensors: true,
            ..Default::default()
        };
        let hits = self
            .overlaps(
                Transform::from_translation(center),
                &ColliderShape::cuboid(half),
                filter,
            )
            .map_err(|_| Detailed::Unknown)?;
        if hits.iter().any(|id| *id != fall.support)
            || self
                .contacts(
                    Transform::from_translation(center),
                    &ColliderShape::cuboid(half),
                    0.,
                    filter,
                )
                .map_err(|_| Detailed::Unknown)?
                .iter()
                .any(|c| c.distance < 0.)
        {
            return Err(Detailed::Contact);
        }
        if self
            .state(fall.support.body())
            .is_none_or(|state| state.kind != BodyKind::Fixed)
        {
            return Err(Detailed::Unstable);
        }
        for &at in &fall.landing {
            if (0..3).any(|i| at[i] < fall.sweep.min[i] || at[i] >= fall.sweep.max[i])
                || at[1] != fall.sweep.min[1]
            {
                return Err(Detailed::Unknown);
            }
            let origin = frame
                .local(NativePoint {
                    cell: at,
                    fraction: [0.5; 3],
                })
                .map_err(|_| Detailed::Unknown)?;
            let dir = frame
                .direction([0., -1., 0.])
                .map_err(|_| Detailed::Unknown)?;
            if !self
                .raycast(origin, dir, 1., true, filter)
                .map_err(|_| Detailed::Unknown)?
                .is_some_and(|h| {
                    h.collider == fall.support && (h.distance - 0.5).abs() <= f32::EPSILON
                })
            {
                return Err(Detailed::Unstable);
            }
        }
        if !self.backend.enclosed(fall.body, a, b) {
            return Err(Detailed::Unknown);
        }
        Ok(())
    }
}

impl Neighborhood<'_> {
    pub fn raycast(
        &self,
        origin: NativePoint,
        direction: [f32; 3],
        distance: f32,
        solid: bool,
        filter: SpatialFilter,
    ) -> Result<Option<LocatedHit>, BodyError> {
        let frame = self.cover.frame;
        let from = frame.local(origin)?;
        let dir = frame.direction(direction)?;
        let len = squared_length(dir).sqrt();
        if !len.is_finite() || len <= f32::EPSILON {
            return Err(BodyError::InvalidQuery("invalid ray direction"));
        }
        let end = frame.native(std::array::from_fn(|i| from[i] + dir[i] * distance / len))?;
        if [origin, end].into_iter().any(|p| {
            (0..3).any(|i| p.cell[i] < self.needed.min[i] || p.cell[i] >= self.needed.max[i])
        }) {
            return Err(BodyError::InvalidQuery("ray leaves requested coverage"));
        }
        let Some(hit) = self.world.raycast(from, dir, distance, solid, filter)? else {
            return Ok(None);
        };
        let source = *self
            .cover
            .sources
            .get(&hit.collider)
            .ok_or(BodyError::InvalidQuery("unbound collision source"))?;
        let state = self
            .world
            .state(hit.collider.body())
            .ok_or(BodyError::UnknownCollider(hit.collider))?;
        let r: [f32; 3] = std::array::from_fn(|i| hit.point[i] - state.transform.translation[i]);
        let w = state.velocity.angular;
        let velocity = std::array::from_fn(|i| {
            state.velocity.linear[i] + w[(i + 1) % 3] * r[(i + 2) % 3]
                - w[(i + 2) % 3] * r[(i + 1) % 3]
        });
        Ok(Some(LocatedHit {
            collider: hit.collider,
            source,
            interval: self.needed,
            point: frame.native(hit.point)?,
            normal: frame.native_direction(hit.normal)?,
            velocity: frame.native_direction(velocity)?,
            distance: hit.distance,
        }))
    }
}
