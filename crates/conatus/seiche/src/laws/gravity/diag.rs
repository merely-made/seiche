use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use euclid::default::Point2D;
#[cfg(feature = "engine")]
use rapier2d::prelude::*;
#[cfg(not(feature = "engine"))]
use crate::vector::Vector;

use super::{CounterDamping, Gravity};
use crate::{Boundary, Declared, Force, ForceContext, NodeExclusion, NodeKey, Simulation, TICK_DT};

const P2_EDGES: [(usize, usize); 10] = [
    (0, 1),
    (0, 2),
    (3, 0),
    (3, 2),
    (4, 3),
    (5, 6),
    (5, 7),
    (6, 8),
    (9, 5),
    (10, 9),
];

const TOUCH: f32 = 2.0 * crate::NODE_BODY_RADIUS;

pub(super) struct Fixture {
    pub name: &'static str,
    pub keys: Vec<NodeKey>,
    pub edges: Vec<(NodeKey, NodeKey)>,
    pub masses: Vec<f32>,
}

impl Fixture {
    fn new(name: &'static str, n: usize, pairs: &[(usize, usize)]) -> Self {
        let keys: Vec<NodeKey> = (0..n).map(NodeKey::new).collect();
        let mut masses = vec![1.0; n];
        for &(a, b) in pairs {
            masses[a] += 1.0;
            masses[b] += 1.0;
        }
        Self {
            name,
            edges: pairs.iter().map(|&(a, b)| (keys[a], keys[b])).collect(),
            keys,
            masses,
        }
    }

    pub fn p2() -> Self {
        Self::new("p2", 11, &P2_EDGES)
    }

    pub fn generated() -> Self {
        let mut state = 7u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as usize
        };
        let n = 40;
        let mut pairs: Vec<(usize, usize)> = (1..n).map(|i| (i, next() % i)).collect();
        for _ in 0..n / 2 {
            let (a, b) = (next() % n, next() % n);
            if a != b {
                pairs.push((a, b));
            }
        }
        Self::new("gen-40", n, &pairs)
    }

    pub fn mass_map(&self) -> Vec<(NodeKey, f32)> {
        self.keys
            .iter()
            .copied()
            .zip(self.masses.iter().copied())
            .collect()
    }

    pub fn spiral(&self, spacing: f32) -> Vec<(NodeKey, Point2D<f32>)> {
        self.keys
            .iter()
            .enumerate()
            .map(|(i, &k)| {
                let (r, t) = (spacing * (i as f32).sqrt(), i as f32 * 2.399_963);
                (k, Point2D::new(r * t.cos(), r * t.sin()))
            })
            .collect()
    }
}

#[derive(Default)]
struct Ledger {
    push: HashMap<RigidBodyHandle, Vector>,
    written: f64,
}

pub(super) struct Metered {
    inner: Box<dyn Force>,
    ledger: Arc<Mutex<Ledger>>,
    writes_only: bool,
}

impl std::fmt::Debug for Metered {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Metered")
    }
}

impl Declared for Metered {
    fn terms(&self) -> Vec<crate::Term> {
        self.inner.terms()
    }
}

impl Force for Metered {
    #[cfg(feature = "engine")]
    fn apply(&self, ctx: &mut ForceContext<'_>, dt: f32) {
        let handles: Vec<RigidBodyHandle> = ctx.bodies_by_node.values().copied().collect();
        let before: Vec<(Vector, Vector, f32)> = handles
            .iter()
            .map(|h| {
                ctx.bodies
                    .get(*h)
                    .map_or((Vector::ZERO, Vector::ZERO, 0.0), |b| {
                        (b.user_force(), b.linvel(), b.mass())
                    })
            })
            .collect();
        self.inner.apply(ctx, dt);
        let mut ledger = self.ledger.lock().unwrap();
        ledger.push.clear();
        for (h, (f0, v0, m)) in handles.iter().zip(before) {
            let Some(body) = ctx.bodies.get_mut(*h) else {
                continue;
            };
            let v1 = body.linvel();
            ledger.written +=
                0.5 * f64::from(m) * f64::from(v1.length_squared() - v0.length_squared());
            if self.writes_only {
                body.reset_forces(false);
                body.add_force(f0, false);
            } else {
                ledger.push.insert(*h, body.user_force() - f0);
            }
        }
    }
}

#[derive(Debug)]
struct Snapshot(Arc<Mutex<HashMap<RigidBodyHandle, Vector>>>);

impl Declared for Snapshot {
    fn terms(&self) -> Vec<crate::Term> {
        Vec::new()
    }
}

impl Force for Snapshot {
    #[cfg(feature = "engine")]
    fn apply(&self, ctx: &mut ForceContext<'_>, _dt: f32) {
        let mut out = self.0.lock().unwrap();
        out.clear();
        for &h in ctx.bodies_by_node.values() {
            if let Some(b) = ctx.bodies.get(h) {
                out.insert(h, b.linvel());
            }
        }
    }
}

pub(super) struct Part {
    pub label: &'static str,
    pub force: Box<dyn Force>,
    pub writes_only: bool,
}

impl Part {
    pub fn new(label: &'static str, force: impl Force + 'static) -> Self {
        Self {
            label,
            force: Box::new(force),
            writes_only: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Counter {
    Full,
    Brake,
    Cap,
    Tangential,
    Own(f32),
    Law,
    Prograde,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Recipe {
    pub exclusion: Option<NodeExclusion>,
    pub strength: f32,
    pub softening: f32,
    pub kick: bool,
    pub gravitation: bool,
    pub counter: Counter,
    pub radial_floor: f32,
    pub centring: Option<f32>,
}

pub(super) fn catalog_parts(fixture: &Fixture, drop: Option<&str>) -> Vec<Part> {
    let mut parts = Recipe::catalog().parts(fixture);
    parts.retain(|p| Some(p.label) != drop);
    parts
}

#[derive(Debug)]
struct Brake {
    masses: HashMap<NodeKey, f32>,
    strength: f32,
    softening: f32,
}

impl Declared for Brake {
    fn terms(&self) -> Vec<crate::Term> {
        Vec::new()
    }
}

impl Force for Brake {
    #[cfg(feature = "engine")]
    fn apply(&self, ctx: &mut ForceContext<'_>, _dt: f32) {
        let nodes = super::node_positions(ctx);
        let m: Vec<f32> = nodes
            .iter()
            .map(|(k, _, _)| self.masses.get(k).copied().unwrap_or(1.0).max(0.1))
            .collect();
        let v: Vec<Vector> = nodes
            .iter()
            .map(|(_, h, _)| ctx.bodies.get(*h).map_or(Vector::ZERO, |b| b.linvel()))
            .collect();
        let total: f32 = m.iter().sum();
        let drift = v.iter().zip(&m).fold(Vector::ZERO, |a, (v, m)| a + *v * *m) / total;
        let soft2 = self.softening * self.softening;
        for i in 0..nodes.len() {
            let mut phi = 0.0;
            for j in 0..nodes.len() {
                if i != j {
                    let d2 = (nodes[j].2 - nodes[i].2).length_squared() + soft2;
                    phi += self.strength * m[j] / d2.sqrt();
                }
            }
            let bound = 0.5 * (v[i] - drift).length_squared() < phi;
            if let Some(body) = ctx.bodies.get_mut(nodes[i].1) {
                let drive = if bound { v[i] } else { drift };
                let inertial = body.mass();
                body.add_force(drive * (body.linear_damping() * inertial), true);
            }
        }
    }
}

#[derive(Debug)]
struct Tangential {
    masses: HashMap<NodeKey, f32>,
    own: Option<f32>,
    prograde: bool,
}

impl Declared for Tangential {
    fn terms(&self) -> Vec<crate::Term> {
        Vec::new()
    }
}

impl Force for Tangential {
    #[cfg(feature = "engine")]
    fn apply(&self, ctx: &mut ForceContext<'_>, _dt: f32) {
        let nodes = super::node_positions(ctx);
        let m: Vec<f32> = nodes
            .iter()
            .map(|(k, _, _)| self.masses.get(k).copied().unwrap_or(1.0).max(0.1))
            .collect();
        let v: Vec<Vector> = nodes
            .iter()
            .map(|(_, h, _)| ctx.bodies.get(*h).map_or(Vector::ZERO, |b| b.linvel()))
            .collect();
        let total: f32 = m.iter().sum();
        let weigh = |xs: &dyn Fn(usize) -> Vector| {
            (0..nodes.len()).fold(Vector::ZERO, |a, i| a + xs(i) * m[i]) / total
        };
        let centre = weigh(&|i| nodes[i].2);
        let drift = weigh(&|i| v[i]);
        for i in 0..nodes.len() {
            let r = nodes[i].2 - centre;
            let rl = r.length();
            if rl < 1e-3 {
                continue;
            }
            let t = Vector::new(-r.y, r.x) / rl;
            let u = v[i] - drift;
            let along = u.x * t.x + u.y * t.y;
            let tangential = t * if self.prograde { along.max(0.0) } else { along };
            if let Some(body) = ctx.bodies.get_mut(nodes[i].1) {
                let inertial = body.mass();
                let push = match self.own {
                    None => tangential * (body.linear_damping() * inertial),
                    Some(rate) => (tangential - v[i]) * (rate * inertial),
                };
                body.add_force(push, true);
            }
        }
    }
}

#[derive(Debug, Default)]
struct Cap {
    budget: Mutex<Option<f32>>,
}

impl Declared for Cap {
    fn terms(&self) -> Vec<crate::Term> {
        Vec::new()
    }
}

impl Force for Cap {
    #[cfg(feature = "engine")]
    fn apply(&self, ctx: &mut ForceContext<'_>, _dt: f32) {
        let handles: Vec<RigidBodyHandle> = ctx.bodies_by_node.values().copied().collect();
        let energy: f32 = handles
            .iter()
            .filter_map(|h| ctx.bodies.get(*h))
            .map(|b| 0.5 * b.mass() * b.linvel().length_squared())
            .sum();
        let budget = *self.budget.lock().unwrap().get_or_insert(energy.max(1.0));
        let share = if energy > budget {
            budget / energy
        } else {
            1.0
        };
        for h in handles {
            if let Some(body) = ctx.bodies.get_mut(h) {
                let push = body.linvel() * (body.linear_damping() * body.mass() * share);
                body.add_force(push, true);
            }
        }
    }
}

struct Shape {
    extent: f32,
    overlaps: usize,
    tangential: f32,
    coherence: f32,
    mass_radius: f32,
}

fn spearman(a: &[f32], b: &[f32]) -> f32 {
    let rank = |v: &[f32]| {
        let mut idx: Vec<usize> = (0..v.len()).collect();
        idx.sort_by(|&i, &j| v[i].total_cmp(&v[j]));
        let mut r = vec![0.0f32; v.len()];
        let mut i = 0;
        while i < idx.len() {
            let mut j = i;
            while j + 1 < idx.len() && v[idx[j + 1]] == v[idx[i]] {
                j += 1;
            }
            let mean = (i + j) as f32 / 2.0;
            for &k in &idx[i..=j] {
                r[k] = mean;
            }
            i = j + 1;
        }
        r
    };
    let (ra, rb) = (rank(a), rank(b));
    let n = a.len() as f32;
    let (ma, mb) = (ra.iter().sum::<f32>() / n, rb.iter().sum::<f32>() / n);
    let (mut c, mut va, mut vb) = (0.0, 0.0, 0.0);
    for i in 0..a.len() {
        c += (ra[i] - ma) * (rb[i] - mb);
        va += (ra[i] - ma).powi(2);
        vb += (rb[i] - mb).powi(2);
    }
    if va <= 0.0 || vb <= 0.0 {
        0.0
    } else {
        c / (va * vb).sqrt()
    }
}

fn centroid(points: &[Vector]) -> Vector {
    points.iter().fold(Vector::ZERO, |a, p| a + *p) / points.len() as f32
}

fn shape(at: &[Vector], vel: &[Vector], masses: &[f32]) -> Shape {
    let (mut lo, mut hi) = (at[0], at[0]);
    for p in at {
        lo = Vector::new(lo.x.min(p.x), lo.y.min(p.y));
        hi = Vector::new(hi.x.max(p.x), hi.y.max(p.y));
    }
    let mut overlaps = 0;
    for i in 0..at.len() {
        for j in (i + 1)..at.len() {
            overlaps += usize::from((at[i] - at[j]).length() < TOUCH);
        }
    }
    let (c, vc) = (centroid(at), centroid(vel));
    let (mut tan, mut all, mut l, mut lmax) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut radii = Vec::with_capacity(at.len());
    for (p, v) in at.iter().zip(vel) {
        let (r, u) = (*p - c, *v - vc);
        let rl = r.length();
        radii.push(rl);
        if rl < 1e-3 {
            continue;
        }
        let cross = r.x * u.y - r.y * u.x;
        tan += (cross / rl).powi(2);
        all += u.length_squared();
        l += cross;
        lmax += rl * u.length();
    }
    Shape {
        extent: (hi.x - lo.x).max(hi.y - lo.y),
        overlaps,
        tangential: if all > 0.0 { tan / all } else { 0.0 },
        coherence: if lmax > 0.0 { l / lmax } else { 0.0 },
        mass_radius: spearman(masses, &radii),
    }
}

#[derive(Default, Clone)]
struct Window {
    work: Vec<f64>,
    outward: Vec<f64>,
    written: f64,
    damping: f64,
    contacts: f64,
    ticks: u32,
}

pub(super) struct Report {
    pub extent_1s: f32,
    pub max_ratio: f32,
    pub end_ratio: f32,
    pub min_energy: f32,
    pub end_energy: f32,
    pub mean_tangential: f32,
    pub mean_coherence: f32,
    pub mean_mass_radius: f32,
    pub revolutions: f32,
    pub exclusion_check: Option<(f64, f64)>,
    pub max_overlaps: usize,
}

pub(super) const SAMPLES: [u32; 9] = [1, 2, 6, 10, 20, 30, 60, 90, 120];

const SPACINGS: [f32; 5] = [16.0, 19.0, 24.0, 32.0, 40.0];
const DAMPINGS: [f32; 2] = [2.5, 0.82];

pub(super) fn sweep(label: &str, recipe: &Recipe) {
    sweep_at(label, recipe, &DAMPINGS);
}

#[path = "diag/controls.rs"]
mod controls;

#[path = "diag/sweeps.rs"]
mod sweeps;

#[path = "diag/instrument.rs"]
mod instrument;

pub(super) use instrument::run;

pub(super) use instrument::run_quietly;

#[path = "diag/recipes.rs"]
mod recipes;

pub(super) use sweeps::sweep_at;
